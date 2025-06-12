import functools
import time
from collections import defaultdict
from typing import Any, Callable, Dict, Optional, Tuple

import brax
import distrax
import flax.linen as nn
import gym
import jax
import jax.numpy as jnp
import numpy as np
import optax
import torch
import torch.nn as tnn
import torch.optim as optim
from brax import envs
from brax.envs import wrappers
from flax.training import train_state
from gym.vector import SyncVectorEnv
from torch.distributions import Normal

from sandbox.model import PPONetwork
from sandbox.train import TorchlikeTrainingLoop

# Create training loop with Brax environment
trainer = TorchlikeTrainingLoop(
    env_name="ant",  # Brax environment name
    agent_fn=lambda observation_space, action_space: PPONetwork(
        action_dim=action_space
    ),
    num_envs=2048,  # Number of parallel environments
    num_steps=20,  # Steps per rollout
    num_minibatches=32,
    num_epochs=4,
    learning_rate=3e-4,
    seed=1,
)

# Start training
trainer.train(total_timesteps=10_000_000)
