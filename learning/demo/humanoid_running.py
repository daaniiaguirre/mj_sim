import pickle

import jax
import mujoco as mj
import mujoco.viewer
from brax.training import types
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks
from etils import epath
from jax import numpy as jp

from utils.args import get_dimensions_from_params

with open(
    "/home/vims/git/mj_sim/learning/data/humanoid/wandering-dew-20/model.pickle",
    "rb",
) as f:
    params: tuple = pickle.load(f)

o_dim, a_dim = get_dimensions_from_params(params)

print(o_dim, a_dim)

network_factory = ppo_networks.make_ppo_networks
if True:
    normalize = running_statistics.normalize

ppo_network = network_factory(
    observation_size=o_dim, action_size=a_dim, preprocess_observations_fn=normalize
)
make_policy = ppo_networks.make_inference_fn(ppo_network)

jit_policy: types.Policy = make_policy(params, deterministic=True)

rng = jax.random.PRNGKey(0)
o = jp.zeros(o_dim)
act_rng, rng = jax.random.split(rng)

ctrl, _ = jit_policy(o, act_rng)

print("my_ctrl = ", ctrl)


path = (
    epath.Path(epath.resource_path("mujoco"))
    / ("mjx/test_data/humanoid")
    / "humanoid.xml"
)

m = mj.MjModel.from_xml_path(path.as_posix())
d = mj.MjData(m)

with mj.viewer.launch_passive(
    model=m,
    data=d,
    show_left_ui=False,
    show_right_ui=False,
) as viewer:
    pass
#     while viewer.is_running():
#         step_start = time.time()

#         while not key_queue.empty():
#             self.keyboard_callback(key_queue.get())

#         # if a task is done delete the
#         for t in threads:
#             if not t.is_alive():
#                 del threads[i], sim_syncs[i]

#         # wait for all sim synchs to acquire their lock i.e.
#         # all threads have successfully completed their last step
#         for i, ss in enumerate(sim_syncs):
#             ss.can_step.acquire()

#         # step simulation one time step
#         mj.mj_step(self.model, self.data)

#         # we now wait for all the threads to reach the point
#         # where they have all stepped and released their
#         # "did_step" lock
#         for ss in sim_syncs:
#             ss.did_step.release()

#         viewer.sync()

#         # Rudimentary time keeping, will drift relative to wall clock.
#         if limit_cycle_time:
#             time_until_next_step = self.model.opt.timestep - (time.time() - step_start)
#             if time_until_next_step > 0:
#                 time.sleep(time_until_next_step)
