import os
import signal
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import tyro
from brax import envs
from skrl.agents.torch import Agent, td3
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
from utils.learning import (
    generate_demo_video,
    generate_demo_video_skrl,
    save_frames_as_video,
)


def signal_handler(sig, frame):
    print("\nTraining interrupted by user (Ctrl+C). Proceeding to demo generation...")
    sys.exit(0)  # Exit gracefully (the rest will continue)


# Register the signal handler for Ctrl+C
signal.signal(signal.SIGINT, signal_handler)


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
    save_dir: str = "learning/data/td3/"
    exp_name: str = "test"


cfg_train: dict = PARALLEL_TRAINER_DEFAULT_CONFIG.copy()

args = tyro.cli(HalfCheetahArgs, description=__doc__)

# set the seed for reproducibility
set_seed(args.seed)

# Load and wrap the environment
# envs.register_environment(args.env_name, InvertedPendulum)
# env: InvertedPendulum = envs.get_environment(args.env_name)
env_brax = envs.create(
    args.env_name,
    batch_size=args.num_envs,
    episode_length=args.episode_length,
    backend=args.backend,
)


env = wrap_env(env_brax)

device = env.device


models_td3, cfg_td3 = get_td3(
    env=env,
    device=device,
    env_name=args.env_name,
    checkpoint_interval=100_000,
    save_dir=args.save_dir,
    exp_name=args.exp_name,
)

# camera in cheetah "track" name

# Configure and instantiate the RL trainer
cfg_train["headless"] = True
cfg_train["timesteps"] = args.num_timesteps
cfg_train["wandb"] = True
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

try:
    print("Training TD3...")
    trainer.train()  # This may be interrupted by Ctrl+C
except KeyboardInterrupt:
    print("\nTraining interrupted by user (Ctrl+C). Proceeding to demo generation...")


print("loading in model...")
param_path = args.save_dir + args.exp_name + "/checkpoints/best_agent.pt"

# Ensure models are on CPU for inference
models_td3, cfg_td3 = get_td3(
    env=env,
    device="cpu",
    env_name=args.env_name,
    checkpoint_interval=100_000,
    save_dir=args.save_dir,
    exp_name=args.exp_name,
)

agent = td3.TD3(
    models=models_td3,
    cfg=cfg_td3,
    device="cpu",
    observation_space=env.observation_space,
    action_space=env.action_space,
    memory=memory,
)

# Load the latest checkpoint (even if training was interrupted)
if os.path.exists(param_path):
    agent.load(param_path)
else:
    print(f"Warning: Checkpoint not found at {param_path}. Using untrained model.")

cfg_train["wandb"] = False
agent.init(cfg_train)

# Create a single-environment instance for rendering
env_brax = envs.create(
    args.env_name,
    batch_size=1,
    episode_length=args.episode_length,
    backend=args.backend,
)

print("Generating demo video...")
frames = generate_demo_video_skrl(env=env_brax, agent=agent)
print(f"Done. Frame shape: {frames.shape}")

# Save the video
save_frames_as_video(frames=frames, output_path="learning/data/td3/test/test.mp4")
print("Video saved successfully.")
