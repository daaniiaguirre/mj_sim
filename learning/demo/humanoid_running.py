import pickle
import time
from pathlib import Path

import jax
import mujoco as mj
import mujoco.viewer
from brax import envs
from brax.io import model
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks
from etils import epath
from jax import numpy as jp

from learning.envs.humanoid import Humanoid
from utils.args import get_dimensions_from_params

with open("learning/docs/model-2.pickle", "rb") as f:
    params: tuple = pickle.load(f)

o_dim, a_dim = get_dimensions_from_params(params)

network_factory = ppo_networks.make_ppo_networks
normalize = running_statistics.normalize

ppo_network = network_factory(
    observation_size=o_dim, action_size=a_dim, preprocess_observations_fn=normalize
)
make_policy = ppo_networks.make_inference_fn(ppo_network)

inference_fn = make_policy(params)
jit_inference_fn = jax.jit(inference_fn)

# initialize the state
rng = jax.random.PRNGKey(0)

# register enfironment
envs.register_environment("humanoid", Humanoid)
eval_env = envs.get_environment("humanoid")
jit_reset = jax.jit(eval_env.reset)
jit_step = jax.jit(eval_env.step)
rng = jax.random.PRNGKey(0)
state = jit_reset(rng)
session_path = Path("learning/data/humanoid/fresh-wind-45")
params = model.load_params(str(session_path / "model"))
inference_fn = make_policy(params)
jit_inference_fn = inference_fn
# jit_inference_fn = jax.jit(inference_fn)

rng = jax.random.PRNGKey(0)
o = jp.zeros(o_dim)
act_rng, rng = jax.random.split(rng)

path = (
    epath.Path(epath.resource_path("mujoco"))
    / ("mjx/test_data/humanoid")
    / "humanoid.xml"
)

m = mj.MjModel.from_xml_path(path.as_posix())
d = mj.MjData(m)
m.opt.solver = mujoco.mjtSolver.mjSOL_CG
m.opt.iterations = 6
m.opt.ls_iterations = 6


def get_obs(data: mj.MjData) -> jp.ndarray:
    """Observes humanoid body position, velocities, and angles."""
    position = data.qpos
    if True:
        position = position[2:]

    # external_contact_forces are excluded
    return jp.concatenate(
        [
            position,
            data.qvel,
            data.cinert[1:].ravel(),
            data.cvel[1:].ravel(),
            data.qfrc_actuator,
        ]
    )


with mj.viewer.launch_passive(
    model=m,
    data=d,
    show_left_ui=False,
    show_right_ui=False,
) as viewer:
    while viewer.is_running():
        step_start = time.time()

        o = get_obs(d)

        ctrl, _ = jit_inference_fn(o, act_rng)

        d.ctrl = ctrl

        mj.mj_step(m, d)

        viewer.sync()

        # Rudimentary time keeping, will drift relative to wall clock.
        time_until_next_step = m.opt.timestep - (time.time() - step_start)
        if time_until_next_step > 0:
            time.sleep(time_until_next_step)
