import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import tyro
from brax import envs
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
from learning.envs.inverted_pendulum import InvertedPendulum

# from learning.envs.humanoid_running import HumanoidRunning
from utils.args import Args


@dataclass(frozen=True)
class InvertedPendulumArgs(Args):
    env_name: str = Path(__file__).stem.__str__()
    num_evals: int = 20
    batch_size: int = 128
    # num_envs: int = 50
    num_minibatches: int = 32
    eval_frequency: int = 10
    # eval_frequency: int = Args.num_timesteps // num_evals
    memory_size: int = 10_000
    # memory_size: int = 100_000
    expert_data_path: str = "tmp/pendulum_single_sim_dataset.npz"  # Path to expert data  # Path to expert data
    num_timesteps: int = 300
    backend: str = "mjx"


cfg_BC: dict = BC_DEFAULT_CONFIG.copy()
cfg_train: dict = PARALLEL_TRAINER_DEFAULT_CONFIG.copy()

args = tyro.cli(InvertedPendulumArgs, description=__doc__)

# set the seed for reproducibility
set_seed(args.seed)

# Load and wrap the environment
envs.register_environment(args.env_name, InvertedPendulum)
env: InvertedPendulum = envs.get_environment(args.env_name)
env = envs.create(
    args.env_name,
    batch_size=args.num_envs,
    episode_length=args.episode_length,
    backend=args.backend,
)


env = wrap_env(env)

device = env.device

# BC configuration
cfg_BC["gradient_steps"] = 1
cfg_BC["batch_size"] = args.batch_size
cfg_BC["exploration"]["noise"] = GaussianNoise(0, 0.0001, device=device)
cfg_BC["smooth_regularization_clip"] = 0.1
cfg_BC["experiment"]["write_interval"] = 50
cfg_BC["experiment"]["wandb"] = True
cfg_BC["experiment"]["wandb_kwargs"]["project"] = args.env_name

# In your training script, modify the BC config:
cfg_BC["validation_interval"] = 10  # Validate every 10 updates
cfg_BC["validation_ratio"] = 0.2  # 20% of data for validation

# Instantiate the BC model
models_BC = {}


models_BC["policy"] = BCmodel(
    env.observation_space, env.action_space, device, clip_actions=True
)

# Initialize model parameters
for model in models_BC.values():
    model.init_parameters(method_name="normal_", mean=0.0, std=0.1)


# Initialize BC agent with no memory
agent_BC = BC(
    models=models_BC,
    memory=None,  # Initialize with no memory
    cfg=cfg_BC,
    observation_space=env.observation_space,
    action_space=env.action_space,
    device=device,
)

agent_BC.load_memory_from_file(args.expert_data_path)

# Configure and instantiate the RL trainer
cfg_train["headless"] = True
cfg_train["timesteps"] = args.num_timesteps
cfg_train["wand"] = True
cfg_train["write_interval"] = args.eval_frequency
cfg_train["checkpoint_interval"] = args.eval_frequency


trainer = ParallelTrainer(cfg=cfg_train, env=env, agents=agent_BC)
# trainer = ParallelTrainer(cfg=cfg_train, env=env, agents=agent_BC)
# trainer = SequentialTrainer(cfg=cfg, env=env, agents=agent_BC)

print("training bc...")
# Start training
trainer.train()
