from typing import Callable, List, Sequence

import dm_control.mjcf as dm_mjcf
import jax
import jaxlie as jaxl
import mujoco as mj
import mujoco.mjx as mjx
import numpy as np
from brax import base
from brax.base import System
from brax.envs.base import PipelineEnv, State
from brax.io import mjcf
from etils.epath import Path
from jax import numpy as jp

import utils.jax as umjx
from utils.mj import ObjType, RobotInfo


class InHandManipulation(PipelineEnv):
    # https://github.com/google-deepmind/mujoco/tree/main/mjx/mujoco/mjx/test_data/shadow_hand
    def __init__(
        self,
        **kwargs,
    ):
        # self.sys = self.init_debug()
        self.sys = self.init()

        self.mj_model = self.sys.mj_model

        physics_steps_per_control_step = 5
        kwargs["n_frames"] = kwargs.get("n_frames", physics_steps_per_control_step)
        kwargs["backend"] = "mjx"

        super().__init__(self.sys, **kwargs)

        self._reset_noise_scale = 1e-2

        self.t_w_goal_cube = self.mj_model.geom("cube").pos
        self.q_w_goal_cube = self.mj_model.geom("cube").quat

        self.T_w_init_cube = umjx.make_tf(
            ori=self.q_w_goal_cube, pos=self.t_w_goal_cube
        )
        self._cube_id = self.mj_model.geom("cube").id
        self._cube_body = self.mj_model.body("cube").id
        self._cube_qposadr = self.mj_model.jnt_qposadr[
            self.mj_model.body("cube").jntadr[0]
        ]

        self._sh_info = RobotInfo(self.mj_model, "right_shadow_hand")

        self._time_out = 10
        self._drop_radius = 0.3

        self._init_state_name = "unnamed_model/s0"

        self._init_q = self.mj_model.key(self._init_state_name).qpos
        # print(f"{self._init_q[self._cube_qposadr]=}")
        # print(f"{self._init_q[self._cube_qposadr+1]=}")
        # print(f"{self._init_q[self._cube_qposadr+2]=}")
        self._cube_quat_qpos_indxs = np.array(
            [self._cube_qposadr + 3, self._cube_qposadr + 7]
        )
        # print(f"{self._cube_quat_qpos_indxs=}")

        self._init_ctrl_shadow_hand = self.mj_model.keyframe(self._init_state_name).ctrl

        self._init_q_shadow_hand = jp.array(
            self._init_q[self._sh_info.joint_indxs]
        ).flatten()
        self._init_q_cube = jp.array(
            self._init_q[self._cube_qposadr : self._cube_qposadr + 7], dtype=jp.float32
        )
        self._hand_qpos_indxs = np.array(self._sh_info.joint_indxs).flatten()

        # print(f"{self._init_q=}")
        # print(f"{self._init_ctrl_shadow_hand=}")
        # print(f"{self._init_q_shadow_hand=}")
        # print(f"{self._init_q_cube=}")

        # print("setup successful...")

        self._tip_names = self._sh_info.site_names
        self._palm_name = [bn for bn in self._sh_info.body_names if "palm" in bn][0]

    def init(self) -> System:
        # root
        _MJ_SIM = Path(__file__).parent.parent.parent

        # scene path
        _XML_SCENE = Path(_MJ_SIM / "scenes/empty.xml")
        scene = dm_mjcf.from_path(_XML_SCENE)

        self.keyframe_path = Path(
            _MJ_SIM / "keyframes" / ("mjx_" + Path(__file__).stem + ".xml")
        )
        key_frames = dm_mjcf.from_path(self.keyframe_path)

        scene.attach(key_frames)

        scene.worldbody.add(
            "camera",
            name="cam",
            mode="targetbody",
            target="right_shadow_hand/rh_palm",
            pos="0.5 0.5 1.5",
        )

        # prop
        cube = scene.worldbody.add("body", name="cube", pos="0.33 0 1.1")

        cube.add(
            "geom",
            name="cube",
            type="box",
            size="0.025 0.025 0.025",
            mass="0.1",
            condim="6",
        )
        cube.add("joint", name="cube", type="free")

        # shadow hand path
        _XML_SHADOW_HAND = Path(_MJ_SIM / "assets/mjx_shadow_hand/right_hand.xml")
        shadow_hand = dm_mjcf.from_path(_XML_SHADOW_HAND)

        for body in shadow_hand.find_all("body"):
            if "distal" in body.name:
                # print(body.name)
                body.add("site", name=f"{body.name}_tip", pos="0 0 0.026")

        mocap_body = scene.worldbody.add(
            "body",
            name="mocap",
            pos="0 0 1",
            mocap="true",
        )
        mocap_geom = mocap_body.add(
            "geom", type="box", size="0.01 0.01 0.01", contype="0", conaffinity="0"
        )
        mocap_site = mocap_body.add("site")
        mocap_site.attach(shadow_hand)

        m = mj.MjModel.from_xml_string(scene.to_xml_string(), scene.get_assets())
        return mjcf.load_model(m)

    def random_quaternion(self, rng):
        """Generates a random unit quaternion using normal distribution."""
        quat = jax.random.normal(rng, (4,))
        return quat / jp.linalg.norm(quat)

    def reset(self, rng: jp.ndarray) -> State:
        rng_cube, rng_qpos_hand, rng_ctrl_hand = jax.random.split(rng, 3)
        low, high = -self._reset_noise_scale, self._reset_noise_scale

        # q_pos_noise = jax.random.uniform(
        #     rng_qpos_hand,
        #     (self._sh_info.n_joints,),
        #     minval=jp.ones(self._sh_info.n_joints) * low,
        #     maxval=jp.ones(self._sh_info.n_joints) * high,
        # )

        # q_pos_hand = self._init_q_shadow_hand + q_pos_noise
        # print(f"{q_pos_hand.shape=}")
        # print(f"{q_pos_noise.shape=}")
        # print(f"{self._init_q_shadow_hand.shape=}")

        ## get new random init permutate states ########
        random_hand_qpos = (
            jax.random.uniform(
                rng_qpos_hand,
                (self._sh_info.n_joints,),
                minval=jp.ones(self._sh_info.n_joints) * low,
                maxval=jp.ones(self._sh_info.n_joints) * high,
            )
            + self._init_q_shadow_hand
        )
        # print(f"{random_hand_qpos.shape=}")
        random_hand_ctrl = (
            jax.random.uniform(
                rng_ctrl_hand,
                (self._sh_info.n_actuators,),
                minval=jp.ones(self._sh_info.n_actuators) * low,
                maxval=jp.ones(self._sh_info.n_actuators) * high,
            )
            + self._init_ctrl_shadow_hand
        )
        # print(f"{random_hand_ctrl.shape=}")
        random_cube_quat = self.random_quaternion(rng_cube)
        # print(f"{random_cube_quat.shape=}")
        # print(f"{type(random_hand_qpos)=}")
        # print(f"{type(random_hand_ctrl)=}")
        # print(f"{type(random_cube_quat)=}")
        # print("created successfully random states")
        # print("replacing...")
        # print(f"{self._cube_quat_qpos_indxs.shape=}")

        ## replace old qpos and ctrl with new and random values
        # create copy
        init_q = jp.array(self._init_q)

        # print("created copy...", init_q.shape)

        # print("debug...")
        # print(f"{self._hand_qpos_indxs[0]=}")
        # print(f"{self._hand_qpos_indxs[-1]=}")

        # replace random hand qpos
        init_q.at[self._hand_qpos_indxs[0] : self._hand_qpos_indxs[-1] + 1].set(
            random_hand_qpos
        )

        # print("replaced with random_hand_qpos...", random_hand_qpos)
        # replace random cube qpos
        init_q.at[self._cube_quat_qpos_indxs[0] : self._cube_quat_qpos_indxs[-1]].set(
            random_cube_quat
        )
        # print("replaced with random_cube_quat...", random_cube_quat)

        # create pipeline state from random state and 0 velocity
        pipeline_state = self.pipeline_init(init_q, jp.zeros(self.sys.nv))

        # change pipeline state to also have random ctrl
        pipeline_state = pipeline_state.replace(ctrl=random_hand_ctrl)

        obs = self._get_obs(pipeline_state)
        # quit()
        reward, done, zero = jp.zeros(3)
        metrics = {
            "T_error": zero,
        }
        # print("can reset...")

        return State(pipeline_state, obs, reward, done, metrics)

    def _get_current_cube_pose(self, data: mjx.Data) -> jaxl.SE3:
        t_w_current_cube = data.geom_xpos[self._cube_id]
        R_w_current_cube = data.geom_xmat[self._cube_id]
        T_w_current_cube = umjx.make_tf(pos=t_w_current_cube, ori=R_w_current_cube)
        return T_w_current_cube

    def _get_obs(self, data: mjx.Data) -> jp.ndarray:
        """
        observation space:
        Delta pose between goal and current pose of cube (2,) (position l2 norm error and angle from axis-angle)
        Pose of each finger tip in palm frame
         - ff tip (7,)
         - mf tip (7,)
         - rf tip (7,)
         - lf tip (7,)
         - th tip (7,)

        total observation space:
         - 1 x (5 * 7 + 2) = (37,)
        """

        # get d pose of cube
        T_w_current_cube = self._get_current_cube_pose(data)
        dT = umjx.pose_error(T_w_current_cube, self.T_w_init_cube)

        # get tip poses in world frame
        tip_poses = [
            umjx.get_pose(self.mj_model, data, tip_name, ObjType.SITE)
            for tip_name in self._tip_names
        ]

        # transform all poses into palm frame
        T_w_palm = umjx.get_pose(self.mj_model, data, self._palm_name, ObjType.GEOM)
        tip_poses = [T_w_palm.inverse() @ T for T in tip_poses]
        flattened_tip_poses = [tip_pose.parameters() for tip_pose in tip_poses]

        o = jp.concatenate([dT, *flattened_tip_poses])
        # create array of all poses concatenated

        return o

    def _get_reward(self, state, data0, data, action) -> float:
        T_w_current_cube = self._get_current_cube_pose(data)
        dT = umjx.pose_error(T_w_current_cube, self.T_w_init_cube)

        position_error = jp.linalg.norm(dT[:3])
        orientation_error = jp.linalg.norm(dT[3:])

        action_penalty = jp.linalg.norm(action) * 0.01  # Encourage efficient actions

        tip_forces = [
            jp.linalg.norm(umjx.get_force(self.mj_model, data, tip_name, ObjType.SITE))
            for tip_name in self._tip_names
        ]
        grasp_reward = jp.mean(jp.array(tip_forces)) * 0.1  # Encourage firm grasping

        reward = -(position_error + orientation_error + action_penalty) + grasp_reward

        return reward

    def _done(self, state, data0, data) -> bool:
        T_w_current_cube = self._get_current_cube_pose(data)
        dT = umjx.pose_error(T_w_current_cube, self.T_w_init_cube)

        position_error = jp.linalg.norm(dT[:3])  # Distance from target
        orientation_error = jp.linalg.norm(dT[3:])  # Rotation error

        # Termination conditions
        if position_error > 0.2:  # Cube is too far away
            return True
        if orientation_error > 1.5:  # Cube is not aligned properly
            return True
        if self.steps >= self.max_steps:  # Time limit reached
            return True

        return False

    def step(self, state: State, action: jp.ndarray) -> State:
        """
        Runs one timestep of the environment's dynamics.

        Args:
            state (State): Current state of the environment.
            action (jp.ndarray): Action to be applied.

        Returns:
            State: Updated state after applying the action.
        """
        data0 = state.pipeline_state
        data = self.pipeline_step(data0, action)

        obs = self._get_obs(data)

        reward = self._get_reward(state, data0, data, action)

        done = self._get_done(data)

        return state.replace(pipeline_state=data, obs=obs, reward=reward, done=done)

    def _get_reward(self, state, data0, data, action) -> float:
        T_w_current_cube = self._get_current_cube_pose(data)
        dT = umjx.pose_error(T_w_current_cube, self.T_w_init_cube)
        return -dT.sum()

    def _has_timed_out(self, data: mjx.Data) -> bool:
        return (data.time - self._time_out) > 0.0

    def _get_done(self, data: mjx.Data) -> jp.ndarray:
        # time_out = jp.where(self._has_timed_out(data), 1.0, 0.0)
        drop = jp.where(self._get_obs(data).sum() > self._drop_radius, 1.0, 0.0)

        return drop
        # return time_out + drop

    def render(
        self,
        trajectory: List[base.State],
        camera: str | None = None,
        width: int = 320,
        height: int = 240,
    ) -> Sequence[jp.ndarray]:
        camera = camera or "cam"
        return super().render(trajectory, camera=camera, width=width, height=height)

    def get_demo_video(
        self,
        make_inference_fn: Callable,
        params: tuple,
        n_steps: int = 500,
        render_every: int = 2,
    ) -> np.ndarray:
        jit_reset = jax.jit(self.reset)
        jit_step = jax.jit(self.step)
        inference_fn = make_inference_fn(params)
        jit_inference_fn = jax.jit(inference_fn)

        # initialize the state
        rng = jax.random.PRNGKey(0)
        state = jit_reset(rng)
        rollout = [state.pipeline_state]

        for i in range(n_steps):
            act_rng, rng = jax.random.split(rng)
            ctrl, _ = jit_inference_fn(state.obs, act_rng)
            state = jit_step(state, ctrl)
            rollout.append(state.pipeline_state)

        # convert to numpy array
        frames = np.array(self.render(rollout[::render_every]))

        # proper dimensions of frames
        frames = np.transpose(np.array(frames), axes=(0, 3, 1, 2))

        return frames
