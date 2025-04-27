import functools
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import jax
import tyro
from brax import envs
from brax.io import model
from flax.training import orbax_utils
from orbax import checkpoint as ocp

import wandb
from learning.algos.flax._td3 import train as td3
from learning.envs.humanoid_running import HumanoidRunning
from utils.args import Args
from utils.learning import create_data_directory

# os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
# os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
# os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"]=".XX"


@dataclass(frozen=True)
class HumanoidRunningArgs(Args):
    """
    Configuration arguments for training and environment setup.
    """

    env_name: str = Path(__file__).stem

    algo: Callable = td3.train
    """Algorithm to use for training."""

    # TD3-specific parameters
    min_replay_size: int = 1_000
    max_replay_size: int = 1_000_000
    policy_delay: int = 2
    noise_clip: float = 0.1
    policy_noise: float = 0.2
    tau: float = 0.005
    discounting: float = 0.99
    grad_updates_per_step: float = 1.0
    num_evals: int = 20
    num_envs: int = 4000
    batch_size: int = 256


args = tyro.cli(HumanoidRunningArgs, description=__doc__)

session = wandb.init(
    project=args.env_name,
    config=args,
)

# save path init
session_path = create_data_directory(
    environment_name=args.env_name, session_name=session.name
)

# register environment
envs.register_environment(args.env_name, HumanoidRunning)
env: HumanoidRunning = envs.get_environment(args.env_name)

# define the jit reset/step functions
jit_reset = jax.jit(env.reset)
jit_step = jax.jit(env.step)

check_point_eval_env: HumanoidRunning = envs.get_environment(args.env_name)


def checkpoint_callback(current_step: int, make_inference_fn: Callable, params: tuple):
    """
    A user-defined callback function that can be used for saving
    policy checkpoints
    """
    running_stats, policy_params = params[0], params[1]

    orbax_checkpointer = ocp.PyTreeCheckpointer()
    save_args = orbax_utils.save_args_from_target(params)
    # path = session_path / "checkpoints" / f"{current_step}"
    # orbax_checkpointer.save(path, params, force=True, save_args=save_args)


def evaluation_callback(num_steps: int, metrics: dict):
    """
    A user-defined callback function for reporting/plotting metrics
    """
    times.append(datetime.now())
    wandb.log(metrics)


# define training function with TD3-specific parameters
train_fn = functools.partial(
    args.algo,
    num_timesteps=args.num_timesteps,
    num_evals=args.num_evals,
    reward_scaling=args.reward_scaling,
    episode_length=args.episode_length,
    normalize_observations=args.normalize_observations,
    action_repeat=args.action_repeat,
    discounting=args.discounting,
    learning_rate=args.learning_rate,
    num_envs=args.num_envs,
    batch_size=args.batch_size,
    seed=args.seed,
    policy_params_fn=checkpoint_callback,
    # TD3-specific args
    min_replay_size=args.min_replay_size,
    max_replay_size=args.max_replay_size,
    policy_delay=args.policy_delay,
    noise_clip=args.noise_clip,
    policy_noise=args.policy_noise,
    tau=args.tau,
    grad_updates_per_step=args.grad_updates_per_step,
)

times = [datetime.now()]

# train the algorithm
make_inference_fn, params, metrics = train_fn(
    environment=env,
    progress_fn=evaluation_callback,
    deterministic_eval=True,  # TD3 typically uses deterministic eval
)

# add the training time and JIT time to metrics
metrics["time to jit"] = (times[1] - times[0]).total_seconds()
metrics["time to train"] = (times[-1] - times[1]).total_seconds()

# upload all metrics along with times
wandb.log(metrics)

# save model - note TD3 only needs policy params
model.save_params(session_path / "model", params)

# Close wandb session
session.finish()
