import collections
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Union

import brax
import brax.envs as envs
import jax
import jax.numpy as jp
import matplotlib.pyplot as plt
import mujoco
import mujoco as mj
import mujoco.viewer
import numpy as np
import torch
import tqdm
from brax.envs.wrappers.training import VmapWrapper
from ml_collections.config_dict.config_dict import ConfigDict
from mujoco import mjx
from mujoco_playground import registry, wrapper
from mujoco_playground._src.dm_control_suite.cartpole import Balance
from mujoco_playground._src.mjx_env import MjxEnv
from mujoco_playground._src.mjx_env import MjxEnv as Env

from learning.algos.pytorch.td3 import TD3
from utils.cfg import Cfg, TD3Cfg
from utils.learning import Agent

env_name = "inverted_pendulum"

cfg = TD3Cfg(env_name)

env = envs.create(
    cfg.env_name,
    batch_size=cfg.num_envs,
    episode_length=cfg.episode_length,
    backend=cfg.backend,
)

jstep = jax.jit(env.step)

agent = TD3(obs_dim=env.observation_size, action_dim=env.action_size, cfg=cfg)

agent.load("tmp")


def _jax_to_torch(tensor):
    """Convert JAX array to PyTorch tensor."""
    import torch.utils.dlpack as tpack

    return tpack.from_dlpack(tensor)


def _torch_to_jax(tensor):
    """Convert PyTorch tensor to JAX array."""
    from jax.dlpack import from_dlpack

    return from_dlpack(tensor)


def mjx_run(env: MjxEnv):
    m = env.mj_model
    d = mj.MjData(m)
    rng = jax.random.PRNGKey(42)
    state = env.reset(rng)

    with mujoco.viewer.launch_passive(model=m, data=d) as viewer:
        step_start = time.time()
        from utils.helpers import timer

        act_rng, rng = jax.random.split(rng)
        while viewer.is_running():
            with timer():
                a_out = agent.get_action(_jax_to_torch(state.obs), deterministic=True)
            with timer():
                state = jstep(state, action=_torch_to_jax(a_out["action"]))

            with timer():
                d.ctrl = a_out["action"].cpu().numpy()

            # env.step()

            # step simulation one time step
            mj.mj_step(m, d)

            viewer.sync()

            # Rudimentary time keeping, will drift relative to wall clock.
            time_until_next_step = m.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)


mjx_run(env)
