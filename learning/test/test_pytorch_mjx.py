import collections
import functools
import math
import os
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence

import gym
import jax
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import tyro
from brax import envs
from brax.envs.wrappers import gym as gym_wrapper
from brax.envs.wrappers import torch as torch_wrapper
from brax.envs.wrappers.training import AutoResetWrapper, EpisodeWrapper
from brax.io import metrics, model
from brax.training.agents.ppo import train as ppo
from flax.training import orbax_utils
from IPython.display import clear_output
from orbax import checkpoint as ocp
from torch import nn, optim

import wandb
from learning.algos.pytorch.ppo_gae import PPOGAEAgent
from learning.envs.humanoid_running import HumanoidRunning
from utils.args import Args
from utils.learning import (
    StepData,
    create_data_directory,
    get_mlp_architecture_from_params,
)


def sd_map(f: Callable[..., torch.Tensor], *sds) -> StepData:
    """Map a function over each field in StepData."""
    items = {}
    keys = sds[0]._asdict().keys()
    for k in keys:
        items[k] = f(*[sd._asdict()[k] for sd in sds])
    return StepData(**items)


def eval_unroll(agent: nn.Module, env, length: int):
    """Return number of episodes and average reward for a single unroll."""
    observation = env.reset()
    episodes = torch.zeros((), device=agent.device)
    episode_reward = torch.zeros((), device=agent.device)
    for _ in range(length):
        _, action = agent.get_logits_action(observation)
        observation, reward, done, _ = env.step(agent.dist_postprocess(action))
        # observation, reward, done, _ = env.step(Agent.dist_postprocess(action))
        episodes += torch.sum(done)
        episode_reward += torch.sum(reward)
    return episodes, episode_reward / episodes


def train_unroll(
    agent: nn.Module, env, observation, num_unrolls: int, unroll_length: int
) -> tuple:
    """Return step data over multple unrolls."""
    sd = StepData([], [], [], [], [], [])
    for _ in range(num_unrolls):
        one_unroll = StepData([observation], [], [], [], [], [])
        for _ in range(unroll_length):
            logits, action = agent.get_logits_action(observation)
            observation, reward, done, info = env.step(agent.dist_postprocess(action))
            # observation, reward, done, info = env.step(Agent.dist_postprocess(action))
            one_unroll.observation.append(observation)
            one_unroll.logits.append(logits)
            one_unroll.action.append(action)
            one_unroll.reward.append(reward)
            one_unroll.done.append(done)
            one_unroll.truncation.append(info["truncation"])
        one_unroll = sd_map(torch.stack, one_unroll)
        sd = sd_map(lambda x, y: x + [y], sd, one_unroll)
    td = sd_map(torch.stack, sd)
    return observation, td


@dataclass(frozen=True)
class HumanoidRunningPytorchArgs(Args):
    """
    Configuration arguments for training and environment setup.
    """

    env_name: str = "humanoid_running_pytorch"

    algo: Callable = ppo.train
    """Algorithm to use for training."""

    eval_frequency: int = Args.num_timesteps / Args.num_evals


args = tyro.cli(HumanoidRunningPytorchArgs, description=__doc__)

os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.8"  # Limit JAX memory usage
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
# session = wandb.init(
#     # set the wandb project where this run will be logged
#     project=args.env_name,
#     # track hyperparameters and run metadata
#     config=args,
# )

# # save path init
# session_path = create_data_directory(
#     environment_name=args.env_name, session_name=session.name
# )
backends = ["generalized", "positional", "spring", "mjx"]

# register enfironment
envs.register_environment(args.env_name, HumanoidRunning)
env: HumanoidRunning = envs.get_environment(args.env_name)

# print("a_size = ", env.action_size)
# print("o_size = ", env.observation_size)

# exit()


def train(
    # agent: nn.Module = None,
    env_name: str = "humanoid_running_pytorch",
    backend: str = "mjx",
    device: str = "cuda",
    progress_fn: Optional[Callable[[int, Dict[str, Any]], None]] = None,
):
    """Trains a policy via PPO."""
    # Register environment
    envs.register_environment(args.env_name, HumanoidRunning)

    # Create batched environment (num_envs > 1)
    env = envs.create(
        env_name=args.env_name, batch_size=args.batch_size
    )  # You can adjust batch_size

    # Apply Brax wrappers
    env = EpisodeWrapper(env, episode_length=args.episode_length, action_repeat=5)
    env = AutoResetWrapper(env)

    # Convert to Gym interface (this will handle the batching requirement)
    env = gym_wrapper.VectorGymWrapper(env, backend=device)

    # Now wrap for PyTorch compatibility
    env = torch_wrapper.TorchWrapper(env, device=device)

    # env warmup
    env.reset()
    # action = torch.zeros(env.action_space.shape).to(device)
    # Create actions with correct shape (batch_size, action_dim)
    t = (args.num_envs, *env.action_space.shape)
    print(t)
    # Right after creating the environment
    print(f"Action space shape: {env.action_space.shape}")
    print(f"Number of envs: {args.num_envs if hasattr(args, 'num_envs') else 1}")
    # Replace your current action creation with:

    action_shape = env.action_space.shape
    if len(action_shape) == 1:  # Standard case
        action = torch.zeros((args.batch_size, action_shape[0]), device=device)
    else:  # Handle unusual action spaces
        action = torch.zeros((args.batch_size,) + action_shape, device=device)
    # exit()
    action = torch.zeros(action_shape, device=device)
    # action = torch.zeros((args.num_envs, *env.action_space.shape), device=device)
    # action = torch.zeros(env.action_space.shape, device=device)
    # action = torch.zeros((args.num_envs, env.action_space.shape), device=device)

    # Step through environment
    obs, reward, done, info = env.step(action)
    # env.step(action)

    policy_layer_dims = get_mlp_architecture_from_params(
        "learning/docs/humanoid_running"
    )

    # create the agent
    policy_layers = [
        *policy_layer_dims
        # env.observation_space.shape[-1],
        # 64,
        # 64,
        # env.action_space.shape[-1] * 2,
    ]

    value_layers = [env.observation_space.shape[-1], 64, 64, 1]
    agent = PPOGAEAgent(
        policy_layers,
        value_layers,
        args.entropy_cost,
        args.discounting,
        args.reward_scaling,
        device,
    )
    # agent = Agent(
    #     policy_layers, value_layers, entropy_cost, discounting, reward_scaling, device
    # )
    agent = torch.jit.script(agent.to(device))
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate)

    sps = 0
    total_steps = 0
    total_loss = 0
    for eval_i in range(args.eval_frequency + 1):
        if progress_fn:
            t = time.time()
            with torch.no_grad():
                episode_count, episode_reward = eval_unroll(
                    agent, env, args.episode_length
                )
            duration = time.time() - t
            # TODO: only count stats from completed episodes
            episode_avg_length = args.num_envs * args.episode_length / episode_count
            eval_sps = args.num_envs * args.episode_length / duration
            progress = {
                "eval/episode_reward": episode_reward,
                "eval/completed_episodes": episode_count,
                "eval/avg_episode_length": episode_avg_length,
                "speed/sps": sps,
                "speed/eval_sps": eval_sps,
                "losses/total_loss": total_loss,
            }
            progress_fn(total_steps, progress)

        if eval_i == args.eval_frequency:
            break

        observation = env.reset()
        num_steps = args.batch_size * args.num_minibatches * args.unroll_length
        num_epochs = args.num_timesteps // (num_steps * args.eval_frequency)
        num_unrolls = args.batch_size * args.num_minibatches // env.num_envs
        total_loss = 0
        t = time.time()
        for _ in range(num_epochs):
            observation, td = train_unroll(
                agent, env, observation, num_unrolls, args.unroll_length
            )

            # make unroll first
            def unroll_first(data):
                data = data.swapaxes(0, 1)
                return data.reshape([data.shape[0], -1] + list(data.shape[3:]))

            td = sd_map(unroll_first, td)

            # update normalization statistics
            agent.update_normalization(td.observation)

            for _ in range(args.num_update_epochs):
                # shuffle and batch the data
                with torch.no_grad():
                    permutation = torch.randperm(td.observation.shape[1], device=device)

                    def shuffle_batch(data):
                        data = data[:, permutation]
                        data = data.reshape(
                            [data.shape[0], args.num_minibatches, -1]
                            + list(data.shape[2:])
                        )
                        return data.swapaxes(0, 1)

                    epoch_td = sd_map(shuffle_batch, td)

                for minibatch_i in range(args.num_minibatches):
                    td_minibatch = sd_map(lambda d: d[minibatch_i], epoch_td)
                    loss = agent.loss(td_minibatch._asdict())
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    total_loss += loss

        duration = time.time() - t
        total_steps += num_epochs * num_steps
        total_loss = total_loss / (
            num_epochs * args.num_update_epochs * args.num_minibatches
        )
        sps = num_epochs * num_steps / duration


# temporary fix to cuda memory OOM
# os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
# Configure JAX memory management


xdata = []
ydata = []
eval_sps = []
train_sps = []
times = [datetime.now()]


def progress(num_steps, metrics):
    times.append(datetime.now())
    xdata.append(num_steps)
    ydata.append(metrics["eval/episode_reward"].cpu())
    eval_sps.append(metrics["speed/eval_sps"])
    train_sps.append(metrics["speed/sps"])
    clear_output(wait=True)
    plt.xlim([0, 30_000_000])
    plt.ylim([0, 6000])
    plt.xlabel("# environment steps")
    plt.ylabel("reward per episode")
    plt.plot(xdata, ydata)
    print(xdata, ydata)
    plt.savefig(f"learning/test/results/mjx/plot_{num_steps}.png")


train(progress_fn=progress)

print(f"time to jit: {times[1] - times[0]}")
print(f"time to train: {times[-1] - times[1]}")
print(f"eval steps/sec: {np.mean(eval_sps)}")
print(f"train steps/sec: {np.mean(train_sps)}")


train_sps = []


# def progress(_, metrics):
#     if "training/sps" in metrics:
#         train_sps.append(metrics["training/sps"])


# ppo.train(
#     environment=envs.create(env_name="ant", backend="spring"),
#     num_timesteps=30_000_000,
#     num_evals=10,
#     reward_scaling=0.1,
#     episode_length=1000,
#     normalize_observations=True,
#     action_repeat=1,
#     unroll_length=5,
#     num_minibatches=32,
#     num_updates_per_batch=4,
#     discounting=0.97,
#     learning_rate=3e-4,
#     entropy_cost=1e-2,
#     num_envs=2048,
#     batch_size=1024,
#     progress_fn=progress,
# )

# print(f"train steps/sec: {np.mean(train_sps[1:])}")
