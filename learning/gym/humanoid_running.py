import functools
import pickle
from dataclasses import dataclass
from datetime import datetime
from typing import Callable

import tyro
from brax import envs
from brax.training.agents.ppo import train as ppo

import wandb
from learning.envs import Humanoid
from utils.args import Args, mk_data_dir


@dataclass(frozen=True)
class HumanoidArgs(Args):
    """
    Configuration arguments for training and environment setup.
    """

    algo: Callable = ppo.train
    """Algorithm to use for training."""

    env_name: str = "humanoid"
    """Name of the environment to train on."""

    reward_scaling: float = 0.1
    """Scaling factor for rewards."""


args = tyro.cli(HumanoidArgs, description=__doc__)

session = wandb.init(
    # set the wandb project where this run will be logged
    project=args.env_name,
    # track hyperparameters and run metadata
    config=args,
)

# save path init
session_path = mk_data_dir(env_name=args.env_name, session_name=session.name)

# register enfironment
envs.register_environment(args.env_name, Humanoid)

# instantiate the environment
env = envs.get_environment(args.env_name)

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
)


times = [datetime.now()]


# progress logger
def progress(num_steps, metrics: dict):
    times.append(datetime.now())
    wandb.log(metrics)


# train the algorithm
make_inference_fn, params, metrics = train_fn(environment=env, progress_fn=progress)

metrics["time to jit"] = times[1].second - times[0].second
metrics["time to train"] = times[-1].second - times[1].second
wandb.log(metrics)

# save model
with open(session_path / "model.pickle", "wb") as f:
    pickle.dump(params, f)

print(params.shape, type(params))

# from brax.training.acme import running_statistics
# from brax.training.agents.ppo import networks as ppo_networks

# network_factory = ppo_networks.make_ppo_networks
# if args.normalize_observations:
#     normalize = running_statistics.normalize
# ppo_network = network_factory(
#     env.obs.shape[-1], env.action_size, preprocess_observations_fn=normalize
# )
# make_policy = ppo_networks.make_inference_fn(ppo_network)

# # save inference function
# with open(session_path / "inference_fn.pickle", "wb") as f:
#     pickle.dump(make_inference_fn, f)
