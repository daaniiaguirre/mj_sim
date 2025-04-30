import functools
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import jax
import tyro
from brax import envs
from brax.envs.ant import Ant

# from brax.envs.half_cheetah import Halfcheetah
from brax.io import model
from flax.training import orbax_utils
from orbax import checkpoint as ocp

import wandb
from learning.algos.flax.bc import train_backup_2 as bc
from learning.algos.flax.td3 import networks as td3_networks
from learning.algos.flax.td3 import train as td3
from learning.algos.flax.td3.networks import make_td3_networks

# from learning.envs.humanoid_running import HumanoidRunning
from utils.args import Args
from utils.learning import (
    create_data_directory,
    generate_demo_video,
    save_frames_as_video,
)


@dataclass(frozen=True)
class AntArgs(Args):
    """
    Configuration arguments for training and environment setup.
    """

    env_name: str = Path(__file__).stem

    algo: Callable = bc.train
    # algo: Callable = td3.train
    """Algorithm to use for training."""

    num_evals: int = 10

    num_envs: int = 100

    max_replay_size: int = 1_000_000

    demo_length: int = 100 * Args.batch_size


args = tyro.cli(AntArgs, description=__doc__)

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

# register enfironment
envs.register_environment(args.env_name, Ant)
env: Ant = envs.get_environment(args.env_name, backend=args.backend)

# define the jit reset/step functions
jit_reset = jax.jit(env.reset)
jit_step = jax.jit(env.step)

check_point_eval_env: Ant = envs.get_environment(args.env_name)


def policy_params_fn(current_step: int, make_inference_fn: Callable, params: tuple):
    """
    A user-defined callback function that can be used for saving
    policy checkpoints
    """
    # running_stats, policy_net, value_net = params[0], params[1].policy, params[1].value
    running_stats, policy_params = params[0], params[1]

    # create the policy network
    policy = make_inference_fn(
        (running_stats, policy_params),
        exploration_noise=0.0,
        noise_clip=0.0,
    )

    # env: HumanoidRunning = envs.get_environment(args.env_name)

    frames = generate_demo_video(
        policy=policy, env_name=args.env_name, camera_name="track"
    )

    step_number = str(current_step).zfill(len(str(args.num_timesteps)))

    wandb.log({f"{session.name} demo: step {step_number}": wandb.Video(frames, fps=60)})
    # save checkpoints
    orbax_checkpointer = ocp.PyTreeCheckpointer()
    save_args = orbax_utils.save_args_from_target(params)
    path = session_path / "checkpoints" / f"{current_step}"
    orbax_checkpointer.save(path, params, force=True, save_args=save_args)


def evaluation_callback(num_steps: int, metrics: dict):
    """
    A user-defined callback function for reporting/plotting metrics
    """
    times.append(datetime.now())
    wandb.log(metrics)


_TEACHER_MODEL_PATH = (
    Path(__file__).parent.parent / "data/ant_flax_td3/light-wood-7/model"
)

td3_network = make_td3_networks(
    observation_size=env.observation_size,
    action_size=env.action_size,
)

make_policy = td3_networks.make_inference_fn(td3_network)

params = model.load_params(_TEACHER_MODEL_PATH)

exploration_noise = 0.0
noise_clip = 0.0

policy = make_policy(
    params=params, exploration_noise=exploration_noise, noise_clip=noise_clip
)
# define training function
train_fn = functools.partial(
    args.algo,
    demo_length=args.demo_length,
    teacher_inference_fn=policy,
    # num_envs=args.num_envs,
    # num_eval_envs=args.num_envs,
    # num_timesteps=args.num_timesteps,
    # num_evals=args.num_evals,
    # reward_scaling=args.reward_scaling,
    # episode_length=args.episode_length,
    # normalize_observations=args.normalize_observations,
    # action_repeat=args.action_repeat,
    # # unroll_length=args.unroll_length,
    # # num_minibatches=args.num_minibatches,
    # # num_updates_per_batch=args.num_updates_per_batch,
    # discounting=args.discounting,
    # learning_rate=args.learning_rate,
    # # entropy_cost=args.entropy_cost,
    # num_envs=args.num_envs,
    # batch_size=args.batch_size,
    # seed=args.seed,
    # eval_env=check_point_eval_env,
    # max_replay_size=args.max_replay_size,
    # # policy_params_fn=checkpoint_callback,
    # # td3 args
    # # policy_params_fn=checkpoint_callback,
)

times = [datetime.now()]


# train the algorithm
make_inference_fn, params, metrics = train_fn(
    env=env,
    progress_fn=evaluation_callback,
    # policy_params_fn=policy_params_fn,
)

# add the training time and JIT time to metrics
metrics["time to jit"] = times[1].second - times[0].second
metrics["time to train"] = times[-1].second - times[1].second

# upload all metrics along with times
wandb.log(metrics)

# save model
model.save_params(session_path / "model", params)

exploration_noise = 0
noise_clip = 0

policy = make_inference_fn(
    params=params, exploration_noise=exploration_noise, noise_clip=noise_clip
)

frames = generate_demo_video(policy=policy, env_name=args.env_name, camera_name="track")

save_frames_as_video(frames, session_path / "vid.mp4")

print(f"Demo video saved at: {session_path / 'vid.mp4'}")
