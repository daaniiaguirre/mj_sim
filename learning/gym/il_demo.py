import functools
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import gym
import gymnasium
import jax

# import isaacgym
# import isaacgymenvs
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tyro
from brax import envs
from brax.envs.wrappers import gym as gym_wrapper
from brax.envs.wrappers import torch as torch_wrapper
from brax.envs.wrappers.training import AutoResetWrapper, EpisodeWrapper
from brax.io import model
from brax.training.agents.ppo import train as ppo
from flax.training import orbax_utils
from orbax import checkpoint as ocp
from skrl.agents.torch.ddpg import DDPG, DDPG_DEFAULT_CONFIG
from skrl.agents.torch.ppo import PPO, PPO_DEFAULT_CONFIG
from skrl.agents.torch.td3 import TD3, TD3_DEFAULT_CONFIG
from skrl.envs.torch import load_isaacgym_env_preview4, wrap_env
from skrl.memories.torch import RandomMemory

# Import the skrl components to build the RL system
from skrl.models.torch import DeterministicMixin, GaussianMixin, Model
from skrl.resources.noises.torch import GaussianNoise, OrnsteinUhlenbeckNoise
from skrl.resources.preprocessors.torch import RunningStandardScaler
from skrl.resources.schedulers.torch import KLAdaptiveRL
from skrl.trainers.torch import SequentialTrainer
from skrl.utils import postprocessing, set_seed

import wandb
from learning.algos.pytorch.IBRL import IBRL
from learning.envs.humanoid_running import HumanoidRunning
from utils.args import Args
from utils.learning import create_data_directory

# set the seed for reproducibility
set_seed(24)


# Define the NN architecture (stochastic and deterministic models) for the agents using mixins.
# - StochasticActor: takes as input the environment's observation/state and returns an action
# - DeterministicActor: takes as input the environment's observation/state and returns an action
# - Critic: takes the state and action as input and provides a value to guide the policy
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
            # nn.ReLU(),
            nn.ELU(),
            nn.Linear(64, 32),
            nn.Dropout(dropout_rate),
            # nn.ReLU(),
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
            # nn.ReLU(),
            nn.ELU(),
            nn.Linear(64, 32),
            nn.Dropout(dropout_rate),
            # nn.ReLU(),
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
            # nn.ReLU(),
            nn.ELU(),
            nn.Linear(64, 32),
            nn.Dropout(dropout_rate),
            # nn.ReLU(),
            nn.ELU(),
            nn.Linear(32, 1),
        )

    def compute(self, inputs, role):
        return self.net(
            torch.cat([inputs["states"], inputs["taken_actions"]], dim=1)
        ), {}


@dataclass(frozen=True)
class HumanoidRunningArgs(Args):
    """
    Configuration arguments for training and environment setup.
    """

    env_name: str = Path(__file__).stem

    algo: Callable = ppo.train
    """Algorithm to use for training."""


args = tyro.cli(HumanoidRunningArgs, description=__doc__)

# Register environment
envs.register_environment(args.env_name, HumanoidRunning)

# Create batched environment (num_envs > 1)
env = envs.create(env_name=args.env_name, batch_size=256)  # You can adjust batch_size

# Apply Brax wrappers
env = EpisodeWrapper(env, episode_length=1000, action_repeat=5)
env = AutoResetWrapper(env)

# Convert to Gym interface (this will handle the batching requirement)
env = gym_wrapper.VectorGymWrapper(env)

# Now wrap for PyTorch compatibility
env = torch_wrapper.TorchWrapper(env, device="cuda:0")

# Finally wrap for skrl compatibility
env = wrap_env(env)

device = env.device

# Instantiate a RandomMemory (without replacement) as shared experience replay memory
memory = RandomMemory(
    memory_size=100000, num_envs=env.num_envs, device=device, replacement=True
)
expert_memory = RandomMemory(
    memory_size=5000, num_envs=env.num_envs, device=device, replacement=False
)

# Behavior clone (BC) requires 1 model to learn the expert behavior, directly load
models_BC = {}
models_BC["policy"] = ILActor(
    env.observation_space, env.action_space, device, clip_actions=True
)
# Load the full saved state
saved_state = torch.load("./runs/BC/checkpoints/agent_3000.pt")

# Extract just the policy weights
policy_state = saved_state["policy"]
models_BC["policy"].load_state_dict(policy_state)

# TD3 requires 6 models, visit its documentation for more details
# https://skrl.readthedocs.io/en/latest/modules/skrl.agents.td3.html#spaces-and-models
models_td3 = {}
models_td3["policy"] = DeterministicActor(
    env.observation_space, env.action_space, device, clip_actions=True
)
models_td3["target_policy"] = DeterministicActor(
    env.observation_space, env.action_space, device, clip_actions=True
)
models_td3["critic_1"] = Critic(env.observation_space, env.action_space, device)
models_td3["critic_2"] = Critic(env.observation_space, env.action_space, device)
models_td3["target_critic_1"] = Critic(env.observation_space, env.action_space, device)
models_td3["target_critic_2"] = Critic(env.observation_space, env.action_space, device)

# Initialize the models' parameters (weights and biases) using a Gaussian distribution
for model in models_td3.values():
    model.init_parameters(method_name="normal_", mean=0.0, std=0.1)

# Configure and instantiate the agent.
# https://skrl.readthedocs.io/en/latest/modules/skrl.agents.td3.html#configuration-and-hyperparameters
cfg_td3 = TD3_DEFAULT_CONFIG.copy()
cfg_td3["exploration"]["noise"] = GaussianNoise(0, 0.1, device=device)
cfg_td3["smooth_regularization_noise"] = GaussianNoise(0, 0.1, device=device)
cfg_td3["smooth_regularization_clip"] = 0.1
cfg_td3["gradient_steps"] = 1
cfg_td3["batch_size"] = 256  # 512
cfg_td3["random_timesteps"] = 0
cfg_td3["learning_starts"] = 5000  # 30000
# logging to TensorBoard and write checkpoints each 25 and 1000 timesteps respectively
cfg_td3["experiment"]["write_interval"] = 50
cfg_td3["experiment"]["checkpoint_interval"] = 2000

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


# Configure and instantiate the RL trainer
cfg = {"timesteps": 100000, "headless": False}
trainer = SequentialTrainer(cfg=cfg, env=env, agents=agent_IBRL)

# start training
trainer.train()

# # Evaluate policy
# # load checkpoint (agent)
# # agent_IBRL.load("./runs/IBRL1/checkpoints/agent_30000.pt")
# # agent_IBRL.load("./runs/IBRLe/checkpoints/agent_100000.pt")
# agent_IBRL.load("./runs/IBRLnewbnn/checkpoints/agent_100000.pt")
# # Configure and instantiate the RL trainer
# cfg = {"timesteps": 5000, "headless": False}
# trainer = SequentialTrainer(cfg=cfg,
#                             env=env,
#                             agents=agent_IBRL,
#                             agents_scope=[])
# # evaluate the agent
# trainer.eval()
