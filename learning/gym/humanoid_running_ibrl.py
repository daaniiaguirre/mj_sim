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
from skrl.models.torch import DeterministicMixin, GaussianMixin, Model
from skrl.resources.noises.torch import GaussianNoise, OrnsteinUhlenbeckNoise
from skrl.resources.preprocessors.torch import RunningStandardScaler
from skrl.resources.schedulers.torch import KLAdaptiveRL
from skrl.trainers.torch import ParallelTrainer, SequentialTrainer
from skrl.utils import postprocessing, set_seed
from torch import optim
from tqdm import tqdm

from learning.algos.pytorch.IBRL import IBRL
from learning.algos.pytorch.ppo_gae import Agent
from learning.envs.humanoid_running import HumanoidRunning

# from learning.test.test import Agent
from utils.args import Args

# set the seed for reproducibility
set_seed(24)


# Define the NN architecture (stochastic and deterministic models) for the agents using mixins.
# - StochasticActor: takes as input the environment's observation/state and returns an action
# - DeterministicActor: takes as input the environment's observation/state and returns an action
# - Critic: takes the state and action as input and provides a value to guide the policy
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


def random_memory(
    observation_space, action_space, size: int = 1000, devise: str = "cuda"
):
    memory = RandomMemory(
        memory_size=size,
        device=device,
        replacement=False,
    )
    memory.create_tensor(name="states", size=observation_space, dtype=torch.float32)
    memory.create_tensor(
        name="next_states", size=observation_space, dtype=torch.float32
    )
    memory.create_tensor(name="actions", size=action_space, dtype=torch.float32)
    memory.create_tensor(name="rewards", size=1, dtype=torch.float32)
    memory.create_tensor(name="terminated", size=1, dtype=torch.bool)
    return memory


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

    env_name: str = "humanoid_running_pytorch_ibrl"

    num_evals: int = 20

    batch_size: int = 128

    num_envs: int = 50

    num_minibatches: int = 32

    eval_frequency: int = Args.num_timesteps // num_evals

    memory_size: int = 100_000
    expert_memory_size: int = 5_000

    expert_data_path: str = "humanoid_running_single_sim_dataset.npz"  # Path to expert data  # Path to expert data


args = tyro.cli(HumanoidRunningPytorchArgs, description=__doc__)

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

backend = "mjx"
device = "cuda"

assert args.batch_size % args.num_minibatches == 0, (
    "Batch size must be divisible by num_minibatches"
)
assert args.num_envs <= args.batch_size, "Number of envs cannot exceed batch size"

print("[INFO]: env setup")

envs.register_environment(args.env_name, HumanoidRunning)
env: HumanoidRunning = envs.get_environment(args.env_name)
env = envs.create(
    args.env_name,
    batch_size=args.num_envs,
    episode_length=args.episode_length,
    backend=backend,
)
env = wrap_env(env)
# env = gym_wrapper.VectorGymWrapper(env)
# automatically convert between jax ndarrays and torch tensors:
# env: gym.Env = Wrapper(env)

# env: gym.Env = Wrapper(env, device=device)
# env: gym.Env = torch_wrapper.TorchWrapper(env, device=device)

# env.observation_space = gymnasium.spaces.Box(
#     low=env.observation_space.low,
#     high=env.observation_space.high,
#     shape=env.observation_space.shape,
#     dtype=np.float64,  # Explicitly set dtype
# )
# env.action_space = gymnasium.spaces.Box(
#     low=env.action_space.low,
#     high=env.action_space.high,
#     shape=env.action_space.shape,
#     dtype=np.float64,  # Explicitly set dtype
# )


print(f"Loading expert data from {args.expert_data_path}")
# Load data into memory
expert_data = np.load(args.expert_data_path)

print(expert_data)
# exit()

n_transitions = -1

n_expert_transitions = len(expert_data["states"][:n_transitions])

# Create memory buffer
expert_memory = random_memory(
    env.observation_space, env.action_space, n_expert_transitions
)
# expert_memory = RandomMemory(
#     memory_size=n_expert_transitions,
#     device=device,
#     replacement=False,
# )


for i in tqdm(range(n_expert_transitions)):
    expert_memory.add_samples(
        states=torch.tensor(
            expert_data["states"][i], dtype=torch.float32, device=device
        ),
        actions=torch.tensor(
            expert_data["actions"][i], dtype=torch.float32, device=device
        ),
        rewards=torch.tensor(
            expert_data["rewards"][i], dtype=torch.float32, device=device
        ),
        next_states=torch.tensor(
            expert_data["next_states"][i], dtype=torch.float32, device=device
        ),
        terminated=torch.tensor(
            # expert_data["dones"][i],
            # device=device,
            expert_data["dones"][i],
            # dtype=torch.int64,
            device=device,
        ),
    )


# fill expert from file:
# Instantiate a RandomMemory (without replacement) as shared experience replay memory


memory = RandomMemory(
    memory_size=100000, num_envs=env.num_envs, device=device, replacement=True
)


# Behavior clone (BC) requires 1 model to learn the expert behavior, directly load
models_BC = {}
# models_BC["policy"] = ILActor(
#     env.observation_space, env.action_space, device, clip_actions=True
# )

# loaded_agent = Agent.load(
#     "test.pt",
#     device=device,
# )


# 2. Create a wrapper to use just the policy
class PolicyWrapper(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy
        # self.device =

    def forward(self, x):
        return self.policy(x)


models_BC = {}
models_BC["policy"] = ILActor(
    env.observation_space, env.action_space, device, clip_actions=True
)
# Load the full saved state
saved_state = torch.load("runs/25-03-28_15-41-18-773527_BC/checkpoints/best_agent.pt")
# saved_state = torch.load("runs/25-03-28_13-10-23-805999_BC/checkpoints/agent_4000.pt")
# Extract just the policy weights

policy_state = saved_state["policy"]

models_BC["policy"].load_state_dict(policy_state)

# print(models_BC["policy"].net)

# for param in models_BC["policy"].named_parameters():
#     print(param)

# print(models_BC["policy"].named_parameters())
# sys.exit()
# 3. Wrap the policy and script it
# models_BC["policy"] = loaded_agent
# models_BC["policy"] = torch.jit.script(PolicyWrapper(loaded_agent.policy))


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
cfg_td3["learning_starts"] = 100  # 30000
# cfg_td3["learning_starts"] = 5000  # 30000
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
cfg = {"timesteps": 1_000_000, "headless": True}
# cfg = {"timesteps": 100000, "headless": True}

# trainer = ParallelTrainer(cfg=cfg, env=env, agents=agent_IBRL)
trainer = SequentialTrainer(cfg=cfg, env=env, agents=agent_IBRL)

print("training...")
# start training
trainer.train()
sys.exit()

# def train(
#     env_name: str = "humanoid_running",
#     # num_envs: int = args.num_envs,
#     # episode_length: int = args.episode_length,
#     # device: str = "cuda",
#     # num_timesteps: int = args.num_timesteps,
#     # eval_frequency: int = args.eval_frequency,
#     # unroll_length: int = args.unroll_length,
#     # batch_size: int = args.batch_size,
#     # num_minibatches: int = args.num_minibatches,
#     # num_update_epochs: int = 4,
#     # reward_scaling: float = args.reward_scaling,
#     # entropy_cost: float = args.entropy_cost,
#     # discounting: float = args.discounting,
#     # learning_rate: float = args.learning_rate,
#     num_envs: int = 2048 // 2,
#     episode_length: int = 1000,
#     device: str = "cuda",
#     num_timesteps: int = 30_000_000,
#     eval_frequency: int = 10,
#     unroll_length: int = 5,
#     batch_size: int = 1024 // 4,
#     num_minibatches: int = 32,
#     num_update_epochs: int = 4,
#     reward_scaling: float = 0.1,
#     entropy_cost: float = 1e-2,
#     discounting: float = 0.97,
#     learning_rate: float = 3e-4,
#     progress_fn: Optional[Callable[[int, Dict[str, Any]], None]] = None,
# ):
#     """Trains a policy via PPO."""
#     envs.register_environment(args.env_name, HumanoidRunning)
#     env: HumanoidRunning = envs.get_environment(args.env_name)
#     env = envs.create(
#         args.env_name,
#         batch_size=num_envs,
#         episode_length=episode_length,
#         backend=backend,
#     )

#     env = gym_wrapper.VectorGymWrapper(env)

#     # automatically convert between jax ndarrays and torch tensors:
#     env = torch_wrapper.TorchWrapper(env, device=device)

#     # env warmup
#     env.reset()
#     action = torch.zeros(env.action_space.shape).to(device)
#     env.step(action)

#     # create the agent
#     policy_layers = [
#         env.observation_space.shape[-1],
#         64,
#         64,
#         env.action_space.shape[-1] * 2,
#     ]
#     value_layers = [env.observation_space.shape[-1], 64, 64, 1]
#     agent = Agent(
#         policy_layers, value_layers, entropy_cost, discounting, reward_scaling, device
#     )
#     agent = torch.jit.script(agent.to(device))
#     optimizer = optim.Adam(agent.parameters(), lr=learning_rate)

#     sps = 0
#     total_steps = 0
#     total_loss = 0
#     for eval_i in range(eval_frequency + 1):
#         if progress_fn:
#             t = time.time()
#             with torch.no_grad():
#                 episode_count, episode_reward = eval_unroll(agent, env, episode_length)
#             duration = time.time() - t
#             # TODO: only count stats from completed episodes
#             episode_avg_length = env.num_envs * episode_length / episode_count
#             eval_sps = env.num_envs * episode_length / duration
#             progress = {
#                 "eval/episode_reward": episode_reward,
#                 "eval/completed_episodes": episode_count,
#                 "eval/avg_episode_length": episode_avg_length,
#                 "speed/eval_sps": eval_sps,
#                 "speed/sps": sps,
#                 "losses/total_loss": total_loss,
#             }
#             progress_fn(total_steps, progress)

#         if eval_i == eval_frequency:
#             break

#         observation = env.reset()
#         num_steps = batch_size * num_minibatches * unroll_length
#         num_epochs = num_timesteps // (num_steps * eval_frequency)
#         num_unrolls = batch_size * num_minibatches // args.num_envs
#         total_loss = 0
#         t = time.time()
#         for _ in range(num_epochs):
#             observation, td = train_unroll(
#                 agent, env, observation, num_unrolls, unroll_length
#             )

#             # make unroll first
#             def unroll_first(data):
#                 data = data.swapaxes(0, 1)
#                 return data.reshape([data.shape[0], -1] + list(data.shape[3:]))

#             td = sd_map(unroll_first, td)

#             # update normalization statistics
#             agent.update_normalization(td.observation)

#             for _ in range(num_update_epochs):
#                 # shuffle and batch the data
#                 with torch.no_grad():
#                     permutation = torch.randperm(td.observation.shape[1], device=device)

#                     def shuffle_batch(data):
#                         data = data[:, permutation]
#                         data = data.reshape(
#                             [data.shape[0], num_minibatches, -1] + list(data.shape[2:])
#                         )
#                         return data.swapaxes(0, 1)

#                     epoch_td = sd_map(shuffle_batch, td)

#                 for minibatch_i in range(num_minibatches):
#                     td_minibatch = sd_map(lambda d: d[minibatch_i], epoch_td)
#                     loss = agent.loss(td_minibatch._asdict())
#                     optimizer.zero_grad()
#                     loss.backward()
#                     optimizer.step()
#                     total_loss += loss

#         duration = time.time() - t
#         total_steps += num_epochs * num_steps
#         total_loss = total_loss / (num_epochs * num_update_epochs * num_minibatches)
#         sps = num_epochs * num_steps / duration


# # temporary fix to cuda memory OOM
# os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"

# xdata = []
# ydata = []
# eval_sps = []
# train_sps = []
# times = [datetime.now()]


# def progress(num_steps, metrics):
#     times.append(datetime.now())
#     xdata.append(num_steps)
#     ydata.append(metrics["eval/episode_reward"].cpu())
#     eval_sps.append(metrics["speed/eval_sps"])
#     wandb.log(metrics)
#     # train_sps.append(metrics["speed/sps"])
#     clear_output(wait=True)
#     plt.xlim([0, 30_000_000])
#     plt.ylim([0, 6000])
#     plt.xlabel("# environment steps")
#     plt.ylabel("reward per episode")
#     plt.plot(xdata, ydata)
#     plt.savefig(f"learning/test/results/{backend}/plot_{num_steps}.png")


# train(progress_fn=progress)

# print(f"time to jit: {times[1] - times[0]}")
# print(f"time to train: {times[-1] - times[1]}")
# print(f"eval steps/sec: {np.mean(eval_sps)}")
# print(f"train steps/sec: {np.mean(train_sps)}")


# train_sps = []


# # def progress(_, metrics):
# #     if "training/sps" in metrics:
# #         train_sps.append(metrics["training/sps"])


# # ppo.train(
# #     environment=envs.create(env_name="ant", backend="spring"),
# #     num_timesteps=30_000_000,
# #     num_evals=10,
# #     reward_scaling=0.1,
# #     episode_length=1000,
# #     normalize_observations=True,
# #     action_repeat=1,
# #     unroll_length=5,
# #     num_minibatches=32,
# #     num_updates_per_batch=4,
# #     discounting=0.97,
# #     learning_rate=3e-4,
# #     entropy_cost=1e-2,
# #     num_envs=2048,
# #     batch_size=1024,
# #     progress_fn=progress,
# # )

# # print(f"train steps/sec: {np.mean(train_sps[1:])}")
