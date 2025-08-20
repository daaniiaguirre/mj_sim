import functools
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import jax
import numpy as np
import torch
import tyro
from brax import envs
from brax.envs import Env, PipelineEnv, State, wrappers
from brax.envs.wrappers.training import VmapWrapper
from brax.io import model
from brax.training.agents.ppo import train as ppo
from flax.training import orbax_utils
from matplotlib import pyplot as plt
from ml_collections import ConfigDict
from mujoco_playground import registry, wrapper
from orbax import checkpoint as ocp

import wandb
from learning.algos.pytorch.ibrl import IBRL, IBRL_DEFAULT_CONFIG
from learning.algos.pytorch.td3 import TD3
from learning.algos.utils.replay_buffer import ReplayBuffer
from learning.envs.ur10e_mjx import UR10e
from learning.gym.playground2 import Trainer
from learning.trainers.bc_trainer import BC
from learning.trainers.mjx import TrainerMJX
from utils.cfg import Cfg, TD3Cfg
from utils.learning import create_data_directory


@dataclass
class UR10eArgs(Cfg):
    """
    Configuration arguments for training and environment setup.
    """

    env_name: str = "ur10e"
    # env_name: str = Path(__file__).stem

    """Algorithm to use for training."""

    num_evals: int = 100

    num_envs: int = 500

    batch_size: int = 50
    num_minibatches: int = 10


cfg = tyro.cli(UR10eArgs, description=__doc__)


def evaluation_callback(num_steps: int, metrics: dict):
    """
    A user-defined callback function for reporting/plotting metrics
    """
    times.append(datetime.now())
    wandb.log(metrics)


def config_override(cfg: TD3Cfg):
    cfg.seed = 0
    # cfg.num_timesteps = 2_000_000
    # cfg.num_evals = 20
    cfg.reward_scaling = 1
    cfg.episode_length = 1000
    cfg.normalize_observations = True
    cfg.discounting = 0.97
    cfg.learning_rate = 3e-4
    # cfg.adam_eps = 1e-5
    # cfg.num_envs = 128
    # cfg.num_eval_envs = 128
    # cfg.batch_size = 64
    cfg.grad_updates_per_step = 50
    cfg.alpha = 2.5
    cfg.max_replay_size = 1_000_000
    # cfg.min_replay_size = 8192
    # cfg.policy_hidden_layer_sizes = [256, 256]
    cfg.num_envs = 2048 // 100
    # cfg.num_eval_envs = 100
    # cfg.episode_length = 1000
    # cfg.device = "cuda"
    cfg.num_timesteps = 30_000_000 // 3
    # cfg.unroll_length = 10
    cfg.unroll_length = 5
    cfg.batch_size = 1024 // 2
    # # cfg.num_minibatches = 16
    cfg.num_minibatches = 64 // 2
    cfg.num_update_epochs = 4
    # cfg.num_update_epochs = 4
    # cfg.reward_scaling = 0.1
    # cfg.entropy_cost = 1e-2
    cfg.max_replay_size = 10_000
    # cfg.discounting = 0.97
    # cfg.learning_rate = 3e-4
    cfg.polyak = cfg.tau
    cfg.actor_learning_rate = cfg.actor_lr
    cfg.critic_learning_rate = cfg.critic_lr
    return cfg


torch.cuda.empty_cache()
env_name = "ur10e"
env = UR10e()
# env_name = "CartpoleBalance"
# env = registry.load(env_name)


# env = wrapper.wrap_for_brax_training(env=env)


# env_name = "CartpoleBalance"
# env = registry.load(env_name)
# env: MjxEnv = wrapper.wrap_for_brax_training(env=env)


td3_cfg = TD3Cfg(env_name)
# env = VmapWrapper(env=env, batch_size=td3_cfg.num_envs)

times = [datetime.now()]
td3_cfg = config_override(td3_cfg)

# agent = TD3(obs_dim=env.observation_size, action_dim=env.action_size, cfg=td3_cfg)

rl_agent = TD3(obs_dim=env.observation_size, action_dim=env.action_size, cfg=td3_cfg)

il_agent = BC(obs_dim=env.observation_size, action_dim=env.action_size).load(
    "bc_policy.pth"
)

ibrl_cfg = IBRL_DEFAULT_CONFIG

expert_memory = ReplayBuffer(capacity=ibrl_cfg.max_replay_size)
expert_action = np.load("processed_data/actions.npy")
expert_observation = np.load("processed_data/observations.npy")
expert_next_observation = np.load("processed_data/next_observations.npy")
expert_rewards = np.load("processed_data/rewards.npy")
expert_dones = np.load("processed_data/dones.npy")


expert_memory.add_batch(
    {
        "observation": torch.from_numpy(expert_observation),
        "next_observation": torch.from_numpy(expert_next_observation),
        "action": torch.from_numpy(expert_action),
        "reward": torch.from_numpy(expert_rewards),
        "done": torch.from_numpy(expert_dones),
    }
)

agent = IBRL(
    obs_dim=env.observation_size,
    action_dim=env.action_size,
    rl_agent=rl_agent,
    il_agent=il_agent,
    expert_memory=expert_memory,
    cfg=ibrl_cfg,
)


metrics_history = {"eval/episode_reward": [], "total_steps": []}


def progress_fn(total_steps, metrics):
    print(env_name)
    metrics_history["eval/episode_reward"].append(metrics["eval/episode_reward"])
    metrics_history["total_steps"].append(total_steps)
    # print(metrics_history["eval/episode_reward"])
    plt.plot(
        metrics_history["total_steps"],
        metrics_history["eval/episode_reward"],
    )
    plt.savefig("tmp/ur10e_mjx.png")
    plt.cla()
    print(f"Step {total_steps}: μ Reward={metrics['eval/episode_reward']:.2f}")
    # print(f"Step {total_steps}: Reward={metrics['eval/episode_reward'][-1]:.2f}")
    agent.save_checkpoint("processed_datasets/", total_steps, metrics)


print(" ------------- started training -------------- ")
trainer = TrainerMJX(
    env=env,
    agent=agent,
    cfg=td3_cfg,
    # env_cfg=None,
    progress_fn=progress_fn,
)


trainer.train()

agent.save("tmp", filename="td3_checkpoint_ur10e_mjx.pth")

# Close wandb session
# session.finish()
