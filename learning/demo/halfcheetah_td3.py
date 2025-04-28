import os
from dataclasses import dataclass
from pathlib import Path

import gym
import torch
import tyro
from brax import envs
from brax.envs.half_cheetah import Halfcheetah
from brax.io import model
from flax.training import orbax_utils

from learning.algos.flax.td3 import networks as td3_networks
from learning.algos.flax.td3.networks import make_td3_networks
from utils.args import Args
from utils.learning import generate_demo_video, save_frames_as_video

_MJ_SIM = Path(__file__).parent.parent.parent

_MODEL = (
    _MJ_SIM / "learning" / "data" / "halfcheetah_td3" / "different-dawn-11" / "model"
)


@dataclass(frozen=True)
class HalfCheetahArgs(Args):
    """
    Configuration arguments for training and environment setup.
    """

    env_name: str = Path(__file__).stem


args = tyro.cli(HalfCheetahArgs, description=__doc__)

# Define the environment and paths
envs.register_environment(args.env_name, Halfcheetah)
env: Halfcheetah = envs.get_environment(env_name=args.env_name, backend="mjx")

policy_path = os.path.join(
    os.path.dirname(__file__), "best_policy.pth"
)  # Adjust path if needed
video_path = os.path.join(os.path.dirname(__file__), "halfcheetah_td3_demo.mp4")

td3_network = make_td3_networks(
    observation_size=env.observation_size,
    action_size=env.action_size,
)

make_policy = td3_networks.make_inference_fn(td3_network)

params = model.load_params(_MODEL)

exploration_noise = 0.2
noise_clip = 0.5

policy = make_policy(
    params=params, exploration_noise=exploration_noise, noise_clip=noise_clip
)

frames = generate_demo_video(policy=policy, env_name=args.env_name)

save_frames_as_video(frames, _MODEL.parent / "vid.mp4")

print(f"Demo video saved at: {video_path}")
