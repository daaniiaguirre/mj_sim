import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import tyro
from brax import envs
from skrl.agents.torch import td3
from skrl.envs.torch import load_isaacgym_env_preview4, wrap_env
from skrl.memories.torch import RandomMemory
from skrl.models.torch import DeterministicMixin, GaussianMixin, Model
from skrl.resources.noises.torch import GaussianNoise, OrnsteinUhlenbeckNoise
from skrl.trainers.torch import ParallelTrainer, SequentialTrainer
from skrl.trainers.torch.parallel import PARALLEL_TRAINER_DEFAULT_CONFIG
from skrl.utils import postprocessing, set_seed
from tqdm import tqdm

# from learning.algos.pytorch.BC import BC, BC_DEFAULT_CONFIG
from learning.algos.pytorch.bc import BC, BC_DEFAULT_CONFIG, BCmodel

# from learning.envs.humanoid_running import HumanoidRunning
from learning.algos.pytorch.skrl_td3 import get_td3
from utils.cfg import Cfg
from utils.learning import generate_demo_video, generate_demo_video_skrl


@dataclass(frozen=True)
class HalfCheetahArgs(Cfg):
    env_name: str = "halfcheetah"
    num_evals: int = 20
    batch_size: int = 128
    num_envs: int = 100
    # num_minibatches: int = 32
    # eval_frequency: int = 10
    # eval_frequency: int = Args.num_timesteps // num_evals
    # memory_size: int = 10_000
    memory_size: int = 1_00_000
    # num_timesteps: int = 300
    backend: str = "mjx"
    eval_frequency: int = 10_000
    num_timesteps: int = 1_000_000


cfg_train: dict = PARALLEL_TRAINER_DEFAULT_CONFIG.copy()

args = tyro.cli(HalfCheetahArgs, description=__doc__)

# set the seed for reproducibility
set_seed(args.seed)

# Load and wrap the environment
# envs.register_environment(args.env_name, InvertedPendulum)
# env: InvertedPendulum = envs.get_environment(args.env_name)
env = envs.create(
    args.env_name,
    batch_size=args.num_envs,
    episode_length=args.episode_length,
    backend=args.backend,
)


env = wrap_env(env)

device = env.device


models_td3, cfg_td3 = get_td3(
    env=env, device=device, env_name=args.env_name, checkpoint_interval=100_000
)

# Configure and instantiate the RL trainer
cfg_train["headless"] = True
cfg_train["timesteps"] = args.num_timesteps
cfg_train["wand"] = True
cfg_train["write_interval"] = args.eval_frequency
cfg_train["checkpoint_interval"] = args.eval_frequency

# Instantiate a RandomMemory (without replacement) as shared experience replay memory
memory = RandomMemory(
    memory_size=args.memory_size, num_envs=env.num_envs, device=device, replacement=True
)

agent = td3.TD3(
    models=models_td3,
    cfg=cfg_td3,
    device=device,
    observation_space=env.observation_space,
    action_space=env.action_space,
    memory=memory,
)

trainer = ParallelTrainer(cfg=cfg_train, env=env, agents=agent)
# trainer = ParallelTrainer(cfg=cfg_train, env=env, agents=agent_BC)
# trainer = SequentialTrainer(cfg=cfg, env=env, agents=agent_BC)

print("training bc...")
# Start training
trainer.train()

generate_demo_video_skrl(
    args.env_name,
)
