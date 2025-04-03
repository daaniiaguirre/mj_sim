import collections
import copy
import functools
import itertools
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence

import gym
import gymnasium
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tyro
from brax import envs
from brax.envs.wrappers import gym as gym_wrapper
from brax.envs.wrappers import torch as torch_wrapper
from brax.io import metrics
from brax.training.agents.ppo import train as ppo
from gymnasium.spaces import Box
from IPython.display import clear_output
from skrl.agents.torch.ddpg import DDPG, DDPG_DEFAULT_CONFIG
from skrl.agents.torch.ppo import PPO, PPO_DEFAULT_CONFIG
from skrl.agents.torch.td3 import TD3, TD3_DEFAULT_CONFIG
from skrl.envs.torch import load_isaacgym_env_preview4, wrap_env
from skrl.envs.wrappers.torch import Wrapper
from skrl.memories.torch import RandomMemory
from skrl.memories.torch.base import Memory

# Import the skrl components to build the RL system
from skrl.models.torch import (
    DeterministicMixin,
    GaussianMixin,
    Model,
)
from skrl.resources.noises.torch import GaussianNoise, OrnsteinUhlenbeckNoise
from skrl.resources.preprocessors.torch import RunningStandardScaler
from skrl.resources.schedulers.torch import KLAdaptiveRL
from skrl.trainers.torch import ParallelTrainer, SequentialTrainer
from skrl.utils import postprocessing, set_seed
from torch import optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

# Make sure this import matches your project structure
from learning.algos.pytorch.IBRL import IBRL, IBRL_DEFAULT_CONFIG
from learning.algos.pytorch.ppo_gae import Agent
from learning.envs.humanoid_running import HumanoidRunning

# from learning.test.test import Agent
from utils.args import Args

# Configuration
N_EPISODES = 10
MAX_EPISODE_LENGTH = 1000
SEED = 42
MODEL_PATH = "runs/25-03-28_16-24-21-282077_IBRL/checkpoints/agent_2000.pt"
BC_MODEL_PATH = "runs/25-03-28_15-41-18-773527_BC/checkpoints/best_agent.pt"
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

# Set seed for reproducibility
set_seed(SEED)


class ILActor(DeterministicMixin, Model):
    def __init__(
        self,
        observation_space: gymnasium.spaces.Space,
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


def load_ibrl_model(env: Any) -> IBRL:
    """Load a trained IBRL model from disk with proper initialization"""
    # 1. Load the BC policy (IL model)
    models_BC = {}
    models_BC["policy"] = ILActor(
        env.observation_space, env.action_space, DEVICE, clip_actions=True
    )

    # Load BC policy weights
    bc_saved_state = torch.load(BC_MODEL_PATH, map_location=DEVICE)
    bc_policy_state = bc_saved_state["policy"]
    models_BC["policy"].load_state_dict(bc_policy_state)

    # 2. Initialize TD3 models
    models_td3 = {}
    models_td3["policy"] = DeterministicActor(
        env.observation_space, env.action_space, DEVICE, clip_actions=True
    )
    models_td3["target_policy"] = DeterministicActor(
        env.observation_space, env.action_space, DEVICE, clip_actions=True
    )
    models_td3["critic_1"] = Critic(env.observation_space, env.action_space, DEVICE)
    models_td3["critic_2"] = Critic(env.observation_space, env.action_space, DEVICE)
    models_td3["target_critic_1"] = Critic(
        env.observation_space, env.action_space, DEVICE
    )
    models_td3["target_critic_2"] = Critic(
        env.observation_space, env.action_space, DEVICE
    )

    # Initialize model parameters
    for model in models_td3.values():
        model.init_parameters(method_name="normal_", mean=0.0, std=0.1)

    # 3. Configure the agent (same as training)
    cfg_td3 = IBRL_DEFAULT_CONFIG.copy()
    cfg_td3["exploration"]["noise"] = GaussianNoise(0, 0.1, device=DEVICE)
    cfg_td3["smooth_regularization_noise"] = GaussianNoise(0, 0.1, device=DEVICE)
    cfg_td3["smooth_regularization_clip"] = 0.1
    cfg_td3["gradient_steps"] = 1
    cfg_td3["batch_size"] = 256
    cfg_td3["random_timesteps"] = 0
    cfg_td3["learning_starts"] = 100
    cfg_td3["experiment"]["write_interval"] = 50
    cfg_td3["experiment"]["checkpoint_interval"] = 2000

    # 4. Create the agent
    agent = IBRL(
        models=models_td3,
        models_il=models_BC,
        memory=None,  # No memory needed for evaluation
        expert_memory=None,  # No expert memory needed for evaluation
        cfg=cfg_td3,
        observation_space=env.observation_space,
        action_space=env.action_space,
        device=DEVICE,
    )

    # 5. Load the trained IBRL weights
    saved_state = torch.load(MODEL_PATH, map_location=DEVICE)

    # Load each component's state dict
    agent.policy.load_state_dict(saved_state["policy"])
    agent.target_policy.load_state_dict(saved_state["target_policy"])
    agent.critic_1.load_state_dict(saved_state["critic_1"])
    agent.critic_2.load_state_dict(saved_state["critic_2"])
    agent.target_critic_1.load_state_dict(saved_state["target_critic_1"])
    agent.target_critic_2.load_state_dict(saved_state["target_critic_2"])

    # Load optimizers if needed (though not necessary for evaluation)
    if "policy_optimizer" in saved_state:
        agent.policy_optimizer.load_state_dict(saved_state["policy_optimizer"])
    if "critic_optimizer" in saved_state:
        agent.critic_optimizer.load_state_dict(saved_state["critic_optimizer"])

    return agent


def evaluate_ibrl_agent():
    # Setup environment
    envs.register_environment("humanoid_running", HumanoidRunning)
    env = envs.create(
        "humanoid_running",
        batch_size=1,
        episode_length=1000,
        backend="mjx",
    )
    env = wrap_env(env)

    # First reset the environment to get initial state
    state, _ = env.reset()
    print(f"Initial state shape: {state.shape}")  # Debug print

    # Test stepping with zero action
    action = torch.zeros(21)  # Make sure this matches your action space dimension
    print(f"Action shape: {action.shape}")  # Debug print

    x = env.step(action)
    try:
        x = env.step(action)
        print(x)
        # next_state, reward, done, info = env.step(action)
        # print("Step successful!")
        # print(f"Next state: {next_state}")
        # print(f"Reward: {reward}")
        # print(f"Done: {done}")
        # print(f"Info: {info}")
    except Exception as e:
        print(f"Error stepping environment: {e}")
        # Additional debug info
        print(f"Action type: {type(action)}")
        print(f"Action dtype: {action.dtype if hasattr(action, 'dtype') else 'N/A'}")
        print(f"Environment action space: {env.action_space}")

    # quit()

    # Load trained IBRL agent
    ibrl_agent = load_ibrl_model(env)
    ibrl_agent.set_mode("eval")  # Set to evaluation mode

    # Data collection containers
    all_states = []
    all_actions = []
    all_next_states = []
    all_rewards = []
    all_dones = []
    all_episode_lengths = []
    all_metrics = []

    for episode in range(N_EPISODES):
        state, _ = env.reset()
        print(state)
        episode_data = {
            "states": [],
            "actions": [],
            "next_states": [],
            "rewards": [],
            "dones": [],
            "metrics": [],
        }

        for t in range(MAX_EPISODE_LENGTH):
            # Get action from IBRL agent
            with torch.no_grad():
                # Convert state to tensor properly
                print(state)
                state_tensor = torch.as_tensor(
                    state, dtype=torch.float32, device=DEVICE
                )
                if len(state_tensor.shape) == 1:
                    state_tensor = state_tensor.unsqueeze(0)  # Add batch dimension

                actions, _, _ = ibrl_agent.act(
                    state_tensor,
                    timestep=t,
                    timesteps=MAX_EPISODE_LENGTH,
                )
                actions = actions.cpu()
                # actions = actions.cpu().numpy()[0]
                # actions = np.clip(actions, env.action_space.low, env.action_space.high)

            # Step environment
            print(f"{actions=}")
            print(f"{len(actions)=}")
            x = env.step(actions)
            next_state, reward, done, info, _ = env.step(actions)
            print(f"{len(x)=}")
            # for xi in x:
            #     print(x, len(xi))

            # Store transition
            episode_data["states"].append(state)
            episode_data["actions"].append(actions)
            episode_data["next_states"].append(next_state)
            episode_data["rewards"].append(reward)
            episode_data["dones"].append(done)
            episode_data["metrics"].append(info)

            # Update state
            state = next_state

            # Check if episode terminated
            if done:
                break

        # Store episode data
        ep_length = len(episode_data["states"])
        all_episode_lengths.append(ep_length)

        all_states.extend(episode_data["states"])
        all_actions.extend(episode_data["actions"])
        all_next_states.extend(episode_data["next_states"])
        all_rewards.extend(episode_data["rewards"])
        all_dones.extend(episode_data["dones"])
        all_metrics.extend(episode_data["metrics"])

        print(type(episode_data))
        print(type(episode_data["rewards"]))

        # Check if rewards are torch tensors and handle accordingly
        if torch.is_tensor(episode_data["rewards"][0]):  # Assuming list of tensors
            # Convert each tensor to numpy individually
            rewards_np = [r.cpu().numpy() for r in episode_data["rewards"]]
            print(type(np.array(rewards_np)))
            print(f"Sum of rewards: {np.sum(rewards_np):.2f}")
        else:
            # Handle case where rewards are already numpy arrays or Python scalars
            print(type(np.array(episode_data["rewards"])))
            print(f"Sum of rewards: {np.sum(episode_data['rewards']):.2f}")

        print(
            f"Episode {episode + 1}/{N_EPISODES} - Length: {ep_length} - Reward: {np.sum([r.item() if torch.is_tensor(r) else r for r in episode_data['rewards']]):.2f}"
        )

    def tensor_to_numpy(data):
        """Convert tensor or list of tensors to numpy array"""
        if isinstance(data, torch.Tensor):
            return data.cpu().numpy()
        elif isinstance(data, (list, tuple)):
            if len(data) > 0 and torch.is_tensor(data[0]):
                return np.array([d.cpu().numpy() for d in data])
        return np.array(data)

    # Convert to numpy arrays, handling CUDA tensors properly
    dataset = {
        "states": tensor_to_numpy(all_states),
        "actions": tensor_to_numpy(all_actions),
        "next_states": tensor_to_numpy(all_next_states),
        "rewards": tensor_to_numpy(all_rewards),
        "dones": tensor_to_numpy(all_dones),
        "episode_lengths": np.array(all_episode_lengths),
        "timesteps": np.arange(len(all_states)),
    }

    # Add metrics (each metric becomes its own array)
    # if all_metrics and len(all_metrics) > 0:
    #     print(all_metrics)
    #     metric_names = all_metrics[0].keys()
    #     for name in metric_names:
    #         dataset[name] = np.array([m[name] for m in all_metrics])

    # Save dataset
    output_path = "humanoid_running_ibrl_demo.npz"
    np.savez(output_path, **dataset)
    print(f"Dataset saved to {output_path}")
    print(f"Collected {len(all_states)} transitions across {N_EPISODES} episodes")


if __name__ == "__main__":
    evaluate_ibrl_agent()
