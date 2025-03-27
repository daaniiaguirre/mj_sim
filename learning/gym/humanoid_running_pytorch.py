import collections
import functools
import math
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence

import gym
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import tyro
from brax import envs
from brax.envs.wrappers import gym as gym_wrapper
from brax.envs.wrappers import torch as torch_wrapper
from brax.io import metrics
from brax.training.agents.ppo import train as ppo
from IPython.display import clear_output
from torch import nn, optim

import wandb
from learning.algos.pytorch.ppo_gae import Agent
from learning.envs.humanoid_running import HumanoidRunning
from utils.args import Args, resolve_param
from utils.learning import create_data_directory

StepData = collections.namedtuple(
    "StepData", ("observation", "logits", "action", "reward", "done", "truncation")
)

os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.8"  # Limit JAX memory usage
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


@dataclass(frozen=True)
class HumanoidRunningPytorchArgs(Args):
    """
    Configuration arguments for training and environment setup.
    """

    env_name: str = "humanoid_running_pytorch"

    algo: Callable = ppo.train
    """Algorithm to use for training."""

    num_evals: int = 20

    batch_size: int = 128

    num_envs: int = 100

    num_minibatches: int = 32

    eval_frequency: int = Args.num_timesteps // num_evals


args = tyro.cli(HumanoidRunningPytorchArgs, description=__doc__)

session = wandb.init(
    # set the wandb project where this run will be logged
    project=args.env_name,
    # track hyperparameters and run metadata
    config=args,
)

# save path init
session_path = create_data_directory(
    environment_name=args.env_name, session_name=session.name
)


def sd_map(f: Callable[..., torch.Tensor], *sds) -> StepData:
    """Map a function over each field in StepData."""
    items = {}
    keys = sds[0]._asdict().keys()
    for k in keys:
        items[k] = f(*[sd._asdict()[k] for sd in sds])
    return StepData(**items)


def eval_unroll(agent, env, length):
    """Return number of episodes and average reward for a single unroll."""
    observation = env.reset()
    episodes = torch.zeros((), device=agent.device)
    episode_reward = torch.zeros((), device=agent.device)
    for _ in range(length):
        _, action = agent.get_logits_action(observation)
        observation, reward, done, _ = env.step(Agent.dist_postprocess(action))
        episodes += torch.sum(done)
        episode_reward += torch.sum(reward)
    return episodes, episode_reward / episodes


def train_unroll(agent, env, observation, num_unrolls, unroll_length):
    """Return step data over multple unrolls."""
    sd = StepData([], [], [], [], [], [])
    for _ in range(num_unrolls):
        one_unroll = StepData([observation], [], [], [], [], [])
        for _ in range(unroll_length):
            logits, action = agent.get_logits_action(observation)
            observation, reward, done, info = env.step(Agent.dist_postprocess(action))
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


backend = "spring"
backend = "mjx"

assert args.batch_size % args.num_minibatches == 0, (
    "Batch size must be divisible by num_minibatches"
)
assert args.num_envs <= args.batch_size, "Number of envs cannot exceed batch size"


def train(
    # env_name: str = "humanoid_running",
    # num_envs: int = args.num_envs,
    # episode_length: int = args.episode_length,
    # device: str = "cuda",
    # num_timesteps: int = args.num_timesteps,
    # eval_frequency: int = args.eval_frequency,
    # unroll_length: int = args.unroll_length,
    # batch_size: int = args.batch_size,
    # num_minibatches: int = args.num_minibatches,
    # num_update_epochs: int = 4,
    # reward_scaling: float = args.reward_scaling,
    # entropy_cost: float = args.entropy_cost,
    # discounting: float = args.discounting,
    # learning_rate: float = args.learning_rate,
    # checkpoint_frequency: int = 1,
    # progress_fn: Optional[Callable[[int, Dict[str, Any]], None]] = None,
    num_envs: int = 2048 // 2,
    episode_length: int = 1000,
    device: str = "cuda",
    num_timesteps: int = 30_000_000,
    eval_frequency: int = 10,
    unroll_length: int = 5,
    batch_size: int = 1024 // 4,
    num_minibatches: int = 32,
    num_update_epochs: int = 4,
    reward_scaling: float = 0.1,
    entropy_cost: float = 1e-2,
    discounting: float = 0.97,
    learning_rate: float = 3e-4,
    progress_fn: Optional[Callable[[int, Dict[str, Any]], None]] = None,
    checkpoint_dir: str = "checkpoints",
    checkpoint_frequency: int = 1,  # Save every N evaluations
):
    """Trains a policy via PPO."""
    # Create checkpoint directory
    checkpoint_dir = (
        Path("/home/vims/git/mj_sim/learning/data")
        / args.env_name
        / session.name
        / "checkpoints"
    )
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Track best performance
    best_reward = -float("inf")
    best_checkpoint_path = os.path.join(checkpoint_dir, "best_model.pt")

    envs.register_environment(args.env_name, HumanoidRunning)
    env: HumanoidRunning = envs.get_environment(args.env_name)
    env = envs.create(
        args.env_name,
        batch_size=num_envs,
        episode_length=episode_length,
        backend=backend,
    )
    env = gym_wrapper.VectorGymWrapper(env)
    # automatically convert between jax ndarrays and torch tensors:
    env = torch_wrapper.TorchWrapper(env, device=device)

    # env warmup
    env.reset()
    action = torch.zeros(env.action_space.shape).to(device)
    env.step(action)

    # create the agent
    policy_layers = [
        env.observation_space.shape[-1],
        64,
        64,
        env.action_space.shape[-1] * 2,
    ]
    value_layers = [env.observation_space.shape[-1], 64, 64, 1]
    agent = Agent(
        policy_layers, value_layers, entropy_cost, discounting, reward_scaling, device
    ).to(device=device)
    # agent = torch.jit.script(agent.to(device))
    optimizer = optim.Adam(agent.parameters(), lr=learning_rate)

    sps = 0
    total_steps = 0
    total_loss = 0
    for eval_i in range(eval_frequency + 1):
        if progress_fn:
            t = time.time()
            with torch.no_grad():
                episode_count, episode_reward = eval_unroll(agent, env, episode_length)
            duration = time.time() - t

            # Save checkpoint periodically
            if checkpoint_frequency > 0 and eval_i % checkpoint_frequency == 0:
                print("look at me saving :D....")
                checkpoint_path = os.path.join(
                    checkpoint_dir, f"checkpoint_{total_steps}.pt"
                )
                agent.save(checkpoint_path)
                wandb.save(checkpoint_path)  # Upload to wandb

            # Save best model
            if episode_reward > best_reward:
                best_reward = episode_reward
                agent.save(best_checkpoint_path)
                wandb.save(best_checkpoint_path)

            # TODO: only count stats from completed episodes
            episode_avg_length = env.num_envs * episode_length / episode_count
            eval_sps = env.num_envs * episode_length / duration
            progress = {
                "eval/episode_reward": episode_reward,
                "eval/completed_episodes": episode_count,
                "eval/avg_episode_length": episode_avg_length,
                "speed/eval_sps": eval_sps,
                "speed/sps": sps,
                "losses/total_loss": total_loss,
            }
            progress_fn(total_steps, progress)

        if eval_i == eval_frequency:
            break

        observation = env.reset()
        num_steps = batch_size * num_minibatches * unroll_length
        num_epochs = num_timesteps // (num_steps * eval_frequency)
        num_unrolls = batch_size * num_minibatches // args.num_envs
        total_loss = 0
        t = time.time()
        for _ in range(num_epochs):
            observation, td = train_unroll(
                agent, env, observation, num_unrolls, unroll_length
            )

            # make unroll first
            def unroll_first(data):
                data = data.swapaxes(0, 1)
                return data.reshape([data.shape[0], -1] + list(data.shape[3:]))

            td = sd_map(unroll_first, td)

            # update normalization statistics
            agent.update_normalization(td.observation)

            for _ in range(num_update_epochs):
                # shuffle and batch the data
                with torch.no_grad():
                    permutation = torch.randperm(td.observation.shape[1], device=device)

                    def shuffle_batch(data):
                        data = data[:, permutation]
                        data = data.reshape(
                            [data.shape[0], num_minibatches, -1] + list(data.shape[2:])
                        )
                        return data.swapaxes(0, 1)

                    epoch_td = sd_map(shuffle_batch, td)

                for minibatch_i in range(num_minibatches):
                    td_minibatch = sd_map(lambda d: d[minibatch_i], epoch_td)
                    loss = agent.loss(td_minibatch._asdict())
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    total_loss += loss

        duration = time.time() - t
        total_steps += num_epochs * num_steps
        total_loss = total_loss / (num_epochs * num_update_epochs * num_minibatches)
        sps = num_epochs * num_steps / duration


# temporary fix to cuda memory OOM
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"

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
    wandb.log(metrics)
    # train_sps.append(metrics["speed/sps"])
    clear_output(wait=True)
    plt.xlim([0, 30_000_000])
    plt.ylim([0, 6000])
    plt.xlabel("# environment steps")
    plt.ylabel("reward per episode")
    plt.plot(xdata, ydata)
    plt.savefig(f"learning/tmp/plot_{num_steps}.png")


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
