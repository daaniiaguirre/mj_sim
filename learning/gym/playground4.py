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

env_name = "CartpoleBalance"

cfg = TD3Cfg(env_name)

env = registry.load(env_name)

agent = TD3(obs_dim=env.observation_size, action_dim=env.action_size, cfg=cfg)

agent.load("tmp")


def mjx_run(env: MjxEnv):
    m = env.mj_model
    d = mj.MjData(m)
    rng = jax.random.PRNGKey(42)
    state = env.reset(rng)

    with mujoco.viewer.launch_passive(model=m, data=d) as viewer:
        while viewer.is_running():
            step_start = time.time()
            act_rng, rng = jax.random.split(rng)
            ctrl, _ = agent.get_action()
            env.step(state.obs, act_rng)

            # env.step()

            # step simulation one time step
            mj.mj_step(m, d)

            viewer.sync()

            # Rudimentary time keeping, will drift relative to wall clock.
            time_until_next_step = m.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)


mjx_run(env)
