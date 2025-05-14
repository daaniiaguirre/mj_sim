import functools
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import gym
import gymnasium
import jax
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tyro
import wandb
from brax import envs
from brax.io import model
from brax.training.agents.ppo import train as ppo
from flax.training import orbax_utils
from orbax import checkpoint as ocp
from skrl.agents.torch.ddpg import DDPG, DDPG_DEFAULT_CONFIG
from skrl.agents.torch.ppo import PPO, PPO_DEFAULT_CONFIG
from skrl.agents.torch.td3 import TD3, TD3_DEFAULT_CONFIG
from skrl.envs.torch import wrap_env
from skrl.memories.torch import RandomMemory
from skrl.models.torch import DeterministicMixin, GaussianMixin, Model
from skrl.resources.noises.torch import GaussianNoise, OrnsteinUhlenbeckNoise
from skrl.resources.preprocessors.torch import RunningStandardScaler
from skrl.resources.schedulers.torch import KLAdaptiveRL
from skrl.trainers.torch import SequentialTrainer
from skrl.utils import postprocessing, set_seed

# Custom imports
from learning.algos.pytorch.IBRL import IBRL
from utils.args import Args
from utils.learning import create_data_directory

# Set the seed for reproducibility
set_seed(24)


class MuJoCoEnvWrapper(gym.Env):
    """Wrapper to make MuJoCo environment compatible with skrl"""

    def __init__(self, env_name: str, render_mode: Optional[str] = None):
        self.env = gym.make(env_name, render_mode=render_mode)
        self.observation_space = self.env.observation_space
        self.action_space = self.env.action_space
        self.max_episode_steps = self.env._max_episode_steps

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs, reward, terminated or truncated, info

    def reset(self):
        return self.env.reset()[0]

    def render(self):
        return self.env.render()

    def close(self):
        return self.env.close()


# Define the same NN architectures as before
class ILActor(DeterministicMixin, Model):
    def __init__(
        self,
        observation_space,
        action_space,
        device,
        clip_actions=False,
        dropout_rate=0.0,
    ):
        Model.__init__(self, observation_space, action_space, device)
        DeterministicMixin.__init__(self, clip_actions)

        self.net = nn.Sequential(
            nn.Linear(self.num_observations, 64),
            nn.Dropout(dropout_rate),
            nn.ELU(),
            nn.Linear(64, 32),
            nn.Dropout(dropout_rate),
            nn.ELU(),
            nn.Linear(32, self.num_actions),
        )

    def compute(self, inputs, role):
        return self.net(inputs["states"]), {}


class DeterministicActor(DeterministicMixin, Model):
    def __init__(
        self,
        observation_space,
        action_space,
        device,
        clip_actions=False,
        dropout_rate=0.3,
    ):
        Model.__init__(self, observation_space, action_space, device)
        DeterministicMixin.__init__(self, clip_actions)

        self.net = nn.Sequential(
            nn.Linear(self.num_observations, 64),
            nn.Dropout(dropout_rate),
            nn.ELU(),
            nn.Linear(64, 32),
            nn.Dropout(dropout_rate),
            nn.ELU(),
            nn.Linear(32, self.num_actions),
        )

    def compute(self, inputs, role):
        return self.net(inputs["states"]), {}


class Critic(DeterministicMixin, Model):
    def __init__(
        self,
        observation_space,
        action_space,
        device,
        clip_actions=False,
        dropout_rate=0.3,
    ):
        Model.__init__(self, observation_space, action_space, device)
        DeterministicMixin.__init__(self, clip_actions)

        self.net = nn.Sequential(
            nn.Linear(self.num_observations + self.num_actions, 64),
            nn.Dropout(dropout_rate),
            nn.ELU(),
            nn.Linear(64, 32),
            nn.Dropout(dropout_rate),
            nn.ELU(),
            nn.Linear(32, 1),
        )

    def compute(self, inputs, role):
        return self.net(
            torch.cat([inputs["states"], inputs["taken_actions"]], dim=1)
        ), {}


@dataclass(frozen=True)
class DexterousManipulationArgs(Args):
    """Configuration arguments for training and environment setup."""

    env_name: str = "Reacher"  # Example MuJoCo dexterous manipulation env
    algo: Callable = ppo.train
    render: bool = False
    headless: bool = False


def main():
    args = tyro.cli(DexterousManipulationArgs)

    # Create MuJoCo environment
    env = MuJoCoEnvWrapper(args.env_name, render_mode="human" if args.render else None)
    env = wrap_env(env)
    device = env.device

    # Instantiate memory buffers
    memory = RandomMemory(
        memory_size=100000, num_envs=env.num_envs, device=device, replacement=True
    )
    expert_memory = RandomMemory(
        memory_size=5000, num_envs=env.num_envs, device=device, replacement=False
    )

    # Behavior Clone model
    models_BC = {}
    models_BC["policy"] = ILActor(
        env.observation_space, env.action_space, device, clip_actions=True
    )

    # Load expert policy (you'll need to have this pretrained)
    try:
        saved_state = torch.load("./runs/BC/checkpoints/agent_3000.pt")
        models_BC["policy"].load_state_dict(saved_state["policy"])
    except FileNotFoundError:
        print("Warning: No BC checkpoint found. Training from scratch.")

    # TD3 models
    models_td3 = {
        "policy": DeterministicActor(
            env.observation_space, env.action_space, device, clip_actions=True
        ),
        "target_policy": DeterministicActor(
            env.observation_space, env.action_space, device, clip_actions=True
        ),
        "critic_1": Critic(env.observation_space, env.action_space, device),
        "critic_2": Critic(env.observation_space, env.action_space, device),
        "target_critic_1": Critic(env.observation_space, env.action_space, device),
        "target_critic_2": Critic(env.observation_space, env.action_space, device),
    }

    # Initialize model weights
    for model in models_td3.values():
        model.init_parameters(method_name="normal_", mean=0.0, std=0.1)

    # Configure IBRL agent
    cfg_td3 = TD3_DEFAULT_CONFIG.copy()
    cfg_td3.update(
        {
            "exploration": {"noise": GaussianNoise(0, 0.1, device=device)},
            "smooth_regularization_noise": GaussianNoise(0, 0.1, device=device),
            "smooth_regularization_clip": 0.1,
            "gradient_steps": 1,
            "batch_size": 256,
            "random_timesteps": 0,
            "learning_starts": 5000,
            "experiment": {
                "write_interval": 50,
                "checkpoint_interval": 2000,
            },
        }
    )

    agent_IBRL = IBRL(
        models=models_td3,
        models_il=models_BC,
        memory=memory,
        expert_memory=expert_memory,
        cfg=cfg_td3,
        observation_space=env.observation_space,
        action_space=env.action_space,
        device=device,
    )

    # Configure and run training
    trainer = SequentialTrainer(
        cfg={"timesteps": 100000, "headless": args.headless}, env=env, agents=agent_IBRL
    )
    trainer.train()

    # Evaluation (optional)
    if hasattr(args, "eval") and args.eval:
        agent_IBRL.load("./runs/IBRL/checkpoints/agent_100000.pt")
        trainer.eval()


if __name__ == "__main__":
    main()
