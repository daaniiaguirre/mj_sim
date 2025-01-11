from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import jax
import mujoco as mj
import tyro
from brax.base import System
from brax.envs.base import PipelineEnv, State
from brax.io import mjcf
from brax.training.agents.ppo import train as ppo
from dm_control import mjcf as dm_mjcf
from jax import numpy as jp

from utils.args import Args


class TestEnv(PipelineEnv):
    """A pure physics simulation of a falling box using Brax."""

    def __init__(self, **kwargs):
        # Define a simple MJCF model with a falling box
        self.sys = self.init()
        # the number of times to step the physics pipeline for each environment step
        physics_steps_per_control_step = 5
        kwargs["n_frames"] = kwargs.get("n_frames", physics_steps_per_control_step)
        kwargs["backend"] = "mjx"

        super().__init__(self.sys, **kwargs)

    def init(self) -> System:
        # root
        _MJ_SIM = Path(__file__).parent.parent.parent

        # scene path
        _XML_SCENE = Path(_MJ_SIM / "scenes/empty.xml")
        scene = dm_mjcf.from_path(_XML_SCENE)

        # get global solref
        scene.option.o_solref = [0.00000001, 4]

        # prop
        cube = scene.worldbody.add("body", name="cube", pos="0.3 0 1.1")
        cube.add("geom", name="cube", type="box", size="0.02 0.02 0.02")
        cube.add("joint", name="cube", type="free")

        m = mj.MjModel.from_xml_string(scene.to_xml_string(), scene.get_assets())
        return mjcf.load_model(m)

    def reset(self, rng):
        # print(rng.shape, rng.ndim)
        if rng.shape[0] == 2:  # If batch dimension exists
            return jax.vmap(self._reset)(rng)  # Vectorized reset
        return self._reset(rng)  # Single environment reset

    def _reset(self, rng):
        """Single environment reset logic."""
        qpos = self.sys.qpos0
        qvel = jp.zeros(self.sys.nv)

        data = self.pipeline_init(qpos, qvel)

        return State(data, None, None, False, None)

    def step(self, state: State, action: jp.ndarray) -> State:
        """Advances the simulation by one step."""

        action = jp.zeros(self.sys.nv)

        data0 = state.pipeline_state
        print(action)
        data = self.pipeline_step(data0, action)
        return state.replace(
            pipeline_state=data,
            obs=jp.array([0]),
            reward=jp.array([0]),
            done=jp.array([0]),
        )


@dataclass(frozen=True)
class TestArgs(Args):
    """
    Configuration arguments for training and environment setup.
    """

    env_name: str = Path(__file__).stem

    algo: Callable = ppo.train
    """Algorithm to use for training."""


args = tyro.cli(TestArgs, description=__doc__)


env = TestEnv()

# define the jit reset/step functions
jit_reset = jax.jit(env.reset)
jit_step = jax.jit(env.step)


timesteps = 100  # Number of steps

_MJ_SIM = Path(__file__).parent.parent.parent

file_path = _MJ_SIM / "data" / "tmp" / ",cube.csv"

# Number of parallel simulations
n = 10
timesteps = 100

# Create random keys for n parallel simulations
key = jax.random.PRNGKey(0)
keys = jax.random.split(key, n)

# Vectorized reset for multiple simulations
qp = jax.vmap(env.reset)(keys)


# Define a vectorized step function
@jax.jit
def step_fn(qp, action):
    return jax.vmap(env.step(qp, action))


a = jp.zeros(env.action_size)

# Run the simulation and log box positions
for step in range(timesteps):
    qp = step_fn(qp, a)
    box_positions = qp.pos  # Extract box positions

    # Print position of the first environment
    print(f"Step {step}: {box_positions[0]}")
