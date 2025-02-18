import functools
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import jax
import tyro
from brax import envs
from brax.io import model
from brax.training.agents.ppo import train as ppo
from flax.training import orbax_utils
from orbax import checkpoint as ocp

import wandb
from learning.envs.in_hand_cylinder_turning import InHandCylinderTurning
from utils.args import Args, resolve_param
from utils.learning import create_data_directory


@dataclass(frozen=True)
class InHandCylinderTurningArgs(Args):
    """
    Configuration arguments for training and environment setup.
    """

    env_name: str = Path(__file__).stem

    algo: Callable = ppo.train
    """Algorithm to use for training."""

    num_envs: int = 2000

    batch_size: int = 200

    # num_timesteps: int = 1_000_000
    num_timesteps: int = 20_000_000
    """Total number of timesteps to train the agent."""

    num_evals: int = 500
    # num_evals: int = 5000
    """Number of evaluations to perform during training."""

    reward_scaling: float = 0.1
    """Scaling factor for rewards."""

    episode_length: int = 100
    # episode_length: int = 1000
    """Maximum length of an episode in steps."""

    normalize_observations: bool = True
    """Whether to normalize observations during training."""

    action_repeat: int = 1
    """Number of times each action is repeated."""

    unroll_length: int = 10
    """Length of unrolled sequences during training."""

    num_minibatches: int = resolve_param(batch_size=batch_size, num_envs=num_envs)
    """Number of minibatches for policy updates."""

    num_updates_per_batch: int = 8
    """Number of updates per batch of data."""

    discounting: float = 0.97
    """Discount factor for future rewards."""

    learning_rate: float = 3e-4
    """Learning rate for the optimizer."""

    entropy_cost: float = 1e-3
    """Coefficient for the entropy regularization term."""

    seed: int = 0
    """Random seed for reproducibility."""


args = tyro.cli(InHandCylinderTurningArgs, description=__doc__)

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
envs.register_environment(args.env_name, InHandCylinderTurning)
env: InHandCylinderTurning = envs.get_environment(args.env_name)
rng = jax.random.PRNGKey(0)

# define the jit reset/step functions
jit_reset = jax.jit(env.reset)
jit_step = jax.jit(env.step)

check_point_eval_env: InHandCylinderTurning = envs.get_environment(args.env_name)


def checkpoint_callback(current_step, make_inference_fn, params):
    """
    A user-defined callback function that can be used for saving
    policy checkpoints
    """
    running_stats, policy_net, value_net = params[0], params[1].policy, params[1].value

    # env: HumanoidRunning = envs.get_environment(args.env_name)

    cp_frames = env.get_demo_video(
        make_inference_fn=make_inference_fn,
        params=(running_stats, policy_net),
        eval_env=check_point_eval_env,
    )

    # change the current step i.e. 100 to 00...000100 such
    # that when we have the data it is properly sorted
    step_number = str(current_step).zfill(len(str(args.num_timesteps)))

    wandb.log(
        {f"{session.name} demo: step {step_number}": wandb.Video(cp_frames, fps=60)}
    )
    # save checkpoints
    orbax_checkpointer = ocp.PyTreeCheckpointer()
    save_args = orbax_utils.save_args_from_target(params)
    path = session_path / "checkpoints" / f"{step_number}"
    orbax_checkpointer.save(path, params, force=True, save_args=save_args)


def evaluation_callback(num_steps, metrics: dict):
    """
    A user-defined callback function for reporting/plotting metrics
    """
    times.append(datetime.now())
    wandb.log(metrics)
    pass


# define training function
train_fn = functools.partial(
    args.algo,
    num_timesteps=args.num_timesteps,
    num_evals=args.num_evals,
    reward_scaling=args.reward_scaling,
    episode_length=args.episode_length,
    normalize_observations=args.normalize_observations,
    action_repeat=args.action_repeat,
    unroll_length=args.unroll_length,
    num_minibatches=args.num_minibatches,
    num_updates_per_batch=args.num_updates_per_batch,
    discounting=args.discounting,
    learning_rate=args.learning_rate,
    entropy_cost=args.entropy_cost,
    num_envs=args.num_envs,
    batch_size=args.batch_size,
    seed=args.seed,
    policy_params_fn=checkpoint_callback,
)

times = [datetime.now()]


# train the algorithm
make_inference_fn, params, metrics = train_fn(
    environment=env, progress_fn=evaluation_callback
)

# add the training time and JIT time to metrics
metrics["time to jit"] = times[1].second - times[0].second
metrics["time to train"] = times[-1].second - times[1].second

# upload all metrics along with times
wandb.log(metrics)

# save model
model.save_params(session_path / "model", params)

# generate a short video demonstrating the capabilities of the policy
demo_video_frames = env.get_demo_video(
    make_inference_fn=make_inference_fn, params=params, eval_env=check_point_eval_env
)

# send demo video to wandb
wandb.log({f"{session.name} demo": wandb.Video(demo_video_frames, fps=60)})
