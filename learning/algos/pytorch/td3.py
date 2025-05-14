import copy
import itertools
from typing import Tuple

import gym
import gymnasium
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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

from learning.algos.pytorch.IBRL import IBRL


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
            nn.Linear(self.num_observations, 256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.Dropout(dropout_rate),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.ELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, self.num_actions),
        )
        # self.net = nn.Sequential(
        #     nn.Linear(self.num_observations, 64),
        #     nn.Dropout(dropout_rate),
        #     # nn.ReLU(),
        #     nn.ELU(),
        #     nn.Linear(64, 32),
        #     nn.Dropout(dropout_rate),
        #     # nn.ReLU(),
        #     nn.ELU(),
        #     nn.Linear(32, self.num_actions),
        # )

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
            nn.Linear(self.num_observations + self.num_actions, 256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.Dropout(dropout_rate),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.ELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 1),
        )
        # self.net = nn.Sequential(
        #     nn.Linear(self.num_observations + self.num_actions, 64),
        #     nn.Dropout(dropout_rate),
        #     # nn.ReLU(),
        #     nn.ELU(),
        #     nn.Linear(64, 32),
        #     nn.Dropout(dropout_rate),
        #     # nn.ReLU(),
        #     nn.ELU(),
        #     nn.Linear(32, 1),
        # )

    def compute(self, inputs, role):
        return self.net(
            torch.cat([inputs["states"], inputs["taken_actions"]], dim=1)
        ), {}


def get_td3(
    env,
    env_name,
    device,
    checkpoint_interval: int = 10_000,
    save_dir: str = "learning/data/td3/",
    exp_name: str = "test",
) -> Tuple[dict, dict]:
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
    models_td3["target_critic_1"] = Critic(
        env.observation_space, env.action_space, device
    )
    models_td3["target_critic_2"] = Critic(
        env.observation_space, env.action_space, device
    )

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
    cfg_td3["experiment"]["checkpoint_interval"] = checkpoint_interval
    cfg_td3["experiment"]["wandb"] = True
    cfg_td3["experiment"]["wandb_kwargs"]["project"] = env_name
    cfg_td3["experiment"]["directory"] = save_dir
    cfg_td3["experiment"]["experiment_name"] = exp_name
    return models_td3, cfg_td3
