import functools
from datetime import datetime

import jax
from brax import envs
from brax.training.agents.ppo import train as ppo
from jax import numpy as jp

import wandb
from learning.envs import Humanoid

wandb.init(
    # set the wandb project where this run will be logged
    project="humanoid",
    # track hyperparameters and run metadata
    config={
        "learning_rate": 0.02,
        "epochs": 10,
    },
)

envs.register_environment("humanoid", Humanoid)
# instantiate the environment
env_name = "humanoid"
env = envs.get_environment(env_name)

# define the jit reset/step functions
jit_reset = jax.jit(env.reset)
jit_step = jax.jit(env.step)
# initialize the state
state = jit_reset(jax.random.PRNGKey(0))
rollout = [state.pipeline_state]

# grab a trajectory
for i in range(10):
    ctrl = -0.1 * jp.ones(env.sys.nu)
    state = jit_step(state, ctrl)
    rollout.append(state.pipeline_state)

num_timesteps = 20_000_000

train_fn = functools.partial(
    ppo.train,
    num_timesteps=num_timesteps,
    num_evals=5,
    reward_scaling=0.1,
    episode_length=1000,
    normalize_observations=True,
    action_repeat=1,
    unroll_length=10,
    num_minibatches=24,
    num_updates_per_batch=8,
    discounting=0.97,
    learning_rate=3e-4,
    entropy_cost=1e-3,
    num_envs=3072,
    batch_size=512,
    seed=0,
)


x_data = []
y_data = []
ydataerr = []
times = [datetime.now()]

max_y, min_y = 13000, 0


def progress(num_steps, metrics: dict):
    wandb.log(metrics)
    times.append(datetime.now())


make_inference_fn, params, metrics = train_fn(environment=env, progress_fn=progress)

print(f"{type(make_inference_fn)=}")
print(f"{type(params)=}")
print(f"{type(metrics)=}")

print(f"time to jit: {times[1] - times[0]}")
print(f"time to train: {times[-1] - times[1]}")

jit_inference_fn = jax.jit(make_inference_fn(params, deterministic=True))
rng = jax.random.PRNGKey(0)
act_rng, rng = jax.random.split(rng)
jit_reset = jax.jit(env.reset)
jit_step = jax.jit(env.step)
state = jit_reset(rng)

ctrl, _ = jit_inference_fn(state.obs, act_rng)

print(f"{ctrl=}")
