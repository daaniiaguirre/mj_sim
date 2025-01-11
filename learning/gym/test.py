from pathlib import Path

import jax
import mujoco as mj
from brax.base import System
from brax.envs.base import PipelineEnv, State
from brax.io import mjcf
from dm_control import mjcf as dm_mjcf
from jax import numpy as jp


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
        """Single environment reset logic."""

        @jax.vmap
        def _reset(rng):  # Remove 'self' from _reset
            qpos = self.sys.qpos0
            qvel = jp.zeros(self.sys.nv)

            data = self.pipeline_init(qpos, qvel)

            return State(data, None, None, False, None)

        return _reset(rng)  # Correctly call _reset with rng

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


env = TestEnv()


n = 2

# Create random keys for n parallel simulations
key = jax.random.PRNGKey(0)
keys = jax.random.split(key, n)

print(keys.shape)

state = env.reset(keys)
print(jax.tree.map(lambda x: x.shape, state))
env.reset(keys)

n_steps = 10

# Reset environment
state = env.reset(keys)

# Step through 10 time steps
for _ in range(n_steps):
    state = env.step(state)  # No action needed since your step uses jp.zeros


# # define the jit reset/step functions
# jit_reset = jax.jit(env.reset)
# jit_step = jax.jit(env.step)


# timesteps = 100  # Number of steps

# _MJ_SIM = Path(__file__).parent.parent.parent

# file_path = _MJ_SIM / "data" / "tmp" / "cube.csv"

# # Number of parallel simulations
# n = 10
# timesteps = 100

# # Create random keys for n parallel simulations
# key = jax.random.PRNGKey(0)
# keys = jax.random.split(key, n)

# # Vectorized reset for multiple simulations
# # qp = jax.vmap(env.reset)(keys)


# # Define a vectorized step function
# @jax.jit
# def step_fn(qp):
#     return jax.vmap(env.step(qp))


# a = jp.zeros(env.action_size)

# # Run the simulation and log box positions
# for step in range(timesteps):
#     qp = step_fn(qp)
#     box_positions = qp.pos  # Extract box positions

#     # Print position of the first environment
#     print(f"Step {step}: {box_positions[0]}")

# State(
#     pipeline_state=State(
#         ne=0,
#         nf=0,
#         nl=0,
#         nefc=12,
#         ncon=4,
#         solver_niter=(2,),
#         time=(2,),
#         qpos=(2, 7),
#         qvel=(2, 6),
#         act=(2, 0),
#         qacc_warmstart=(2, 6),
#         ctrl=(2, 0),
#         qfrc_applied=(2, 6),
#         xfrc_applied=(2, 2, 6),
#         eq_active=(2, 0),
#         mocap_pos=(2, 0, 3),
#         mocap_quat=(2, 0, 4),
#         qacc=(2, 6),
#         act_dot=(2, 0),
#         userdata=(2, 0),
#         sensordata=(2, 0),
#         xpos=(2, 2, 3),
#         xquat=(2, 2, 4),
#         xmat=(2, 2, 3, 3),
#         xipos=(2, 2, 3),
#         ximat=(2, 2, 3, 3),
#         xanchor=(2, 1, 3),
#         xaxis=(2, 1, 3),
#         geom_xpos=(2, 2, 3),
#         geom_xmat=(2, 2, 3, 3),
#         site_xpos=(2, 0, 3),
#         site_xmat=(2, 0, 3, 3),
#         cam_xpos=(2, 0, 3),
#         cam_xmat=(2, 0, 3, 3),
#         light_xpos=(2, 0),
#         light_xdir=(2, 0),
#         subtree_com=(2, 2, 3),
#         cdof=(2, 6, 6),
#         cinert=(2, 2, 10),
#         flexvert_xpos=(2, 0),
#         flexelem_aabb=(2, 0, 6),
#         flexedge_J_rownnz=(2, 0),
#         flexedge_J_rowadr=(2, 0),
#         flexedge_J_colind=(2, 0),
#         flexedge_J=(2, 0),
#         flexedge_length=(2, 0),
#         ten_wrapadr=(2, 0),
#         ten_wrapnum=(2, 0),
#         ten_J_rownnz=(2, 0),
#         ten_J_rowadr=(2, 0),
#         ten_J_colind=(2, 0),
#         ten_J=(2, 0, 6),
#         ten_length=(2, 0),
#         wrap_obj=(2, 0, 2),
#         wrap_xpos=(2, 0, 6),
#         actuator_length=(2, 0),
#         moment_rownnz=(2, 0),
#         moment_rowadr=(2, 0),
#         moment_colind=(2, 0),
#         actuator_moment=(2, 0, 6),
#         crb=(2, 2, 10),
#         qM=(2, 6, 6),
#         qLD=(2, 6, 6),
#         qLDiagInv=(2, 0),
#         qLDiagSqrtInv=(2, 6),
#         bvh_aabb_dyn=(2, 0),
#         bvh_active=(2, 0),
#         flexedge_velocity=(2, 0),
#         ten_velocity=(2, 0),
#         actuator_velocity=(2, 0),
#         cvel=(2, 2, 6),
#         cdof_dot=(2, 6, 6),
#         qfrc_bias=(2, 6),
#         qfrc_spring=(2, 0),
#         qfrc_damper=(2, 0),
#         qfrc_gravcomp=(2, 6),
#         qfrc_fluid=(2, 6),
#         qfrc_passive=(2, 6),
#         subtree_linvel=(2, 2, 3),
#         subtree_angmom=(2, 2, 3),
#         qH=(2, 0),
#         qHDiagInv=(2, 0),
#         D_rownnz=(2, 0),
#         D_rowadr=(2, 0),
#         D_colind=(2, 0),
#         B_rownnz=(2, 0),
#         B_rowadr=(2, 0),
#         B_colind=(2, 0),
#         qDeriv=(2, 0),
#         qLU=(2, 0),
#         qfrc_actuator=(2, 6),
#         actuator_force=(2, 0),
#         qfrc_smooth=(2, 6),
#         qacc_smooth=(2, 6),
#         qfrc_constraint=(2, 6),
#         qfrc_inverse=(2, 6),
#         cacc=(2, 2, 6),
#         cfrc_int=(2, 2, 6),
#         cfrc_ext=(2, 2, 6),
#         contact=Contact(
#             dist=(2, 4),
#             pos=(2, 4, 3),
#             frame=(2, 4, 3, 3),
#             includemargin=(2, 4),
#             friction=(2, 4, 5),
#             solref=(2, 4, 2),
#             solreffriction=(2, 4, 2),
#             solimp=(2, 4, 5),
#             dim=array([3, 3, 3, 3], dtype=int32),
#             geom1=(2, 4),
#             geom2=(2, 4),
#             geom=(2, 4, 2),
#             efc_address=array([0, 3, 6, 9]),
#             link_idx=((2, 4), (2, 4)),
#             elasticity=(2, 4),
#         ),
#         efc_type=(2, 12),
#         efc_J=(2, 12, 6),
#         efc_pos=(2, 12),
#         efc_margin=(2, 12),
#         efc_frictionloss=(2, 12),
#         efc_D=(2, 12),
#         efc_aref=(2, 12),
#         efc_force=(2, 12),
#         _qM_sparse=(2, 0),
#         _qLD_sparse=(2, 0),
#         _qLDiagInv_sparse=(2, 0),
#         q=(2, 7),
#         qd=(2, 6),
#         x=Transform(pos=(2, 1, 3), rot=(2, 1, 4)),
#         xd=Motion(ang=(2, 1, 3), vel=(2, 1, 3)),
#     ),
#     obs=None,
#     reward=None,
#     done=(2,),
#     metrics=None,
#     info={},
# )
