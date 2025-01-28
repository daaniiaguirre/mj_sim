from typing import Callable, List, Sequence

import jax
import jaxlie as jaxl
import mujoco as mj
import mujoco.mjx as mjx
import numpy as np
from brax import base
from brax.base import System
from brax.envs.base import PipelineEnv, State
from brax.io import mjcf
from dm_control import mjcf as dm_mjcf
from etils.epath import Path
from jax import numpy as jp

import utils.jax as ux
from utils.mj import ObjType, RobotInfo


class InHandCylinderTurning(PipelineEnv):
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

        self.t_w_goal_prop = self.mj_model.geom("prop").pos
        self.q_w_goal_prop = self.mj_model.geom("prop").quat

        self.T_w_init_prop = ux.make_tf(ori=self.q_w_goal_prop, pos=self.t_w_goal_prop)
        self._prop_id = self.mj_model.geom("prop").id
        self._prop_body = self.mj_model.body("prop").id
        self._prop_qposadr = self.mj_model.jnt_qposadr[
            self.mj_model.body("prop").jntadr[0]
        ]

        self._sh_info = RobotInfo(self.mj_model, "right_shadow_hand")

        self._time_out = 10
        self._drop_radius = 0.3
        self._grasp_reward_scaling = 0.1

        self._init_state_name = "unnamed_model/s0"

        self._init_q = self.mj_model.key(self._init_state_name).qpos

        self._prop_quat_qpos_indxs = np.array(
            [self._prop_qposadr + 3, self._prop_qposadr + 7]
        )
        self._prop_quat_qpos_indxs = jp.array(self._prop_quat_qpos_indxs)

        self._init_ctrl_shadow_hand = self.mj_model.keyframe(self._init_state_name).ctrl

        self._init_q_shadow_hand = jp.array(
            self._init_q[self._sh_info.joint_indxs]
        ).flatten()

        self._init_q_prop = jp.array(
            self._init_q[self._prop_qposadr : self._prop_qposadr + 7], dtype=jp.float32
        )

        self._hand_qpos_indxs = jp.array(self._sh_info.joint_indxs).flatten()

        self._tip_names = self._sh_info.site_names
        self._palm_name = [bn for bn in self._sh_info.body_names if "palm" in bn][0]
        self._tip_geom_names = [gn for gn in self._sh_info.geom_names if "distal" in gn]

        print(f"{self._tip_geom_names=}")

    def init(self) -> System:
        # root
        _MJ_SIM = Path(__file__).parent.parent.parent

        # scene path
        _XML_SCENE = Path(_MJ_SIM / "scenes/empty.xml")
        scene = dm_mjcf.from_path(_XML_SCENE)

        # get global solref
        # scene.option.o_solref = [0.001, 4]

        self.keyframe_path = _MJ_SIM / "keyframes" / "mjx_in_hand_cylinder_turning.xml"

        key_frames = dm_mjcf.from_path(self.keyframe_path)

        scene.attach(key_frames)

        # prop
        prop = scene.worldbody.add("body", name="prop", pos="0.33 0 1.11")
        # prop = scene.worldbody.add("body", name="prop", pos="0.3 0 1.3", mocap="true")
        prop.add(
            "geom",
            name="prop",
            type="capsule",
            size="0.025 0.05",
            mass="0.1",
            condim="4",
        )
        prop.add(
            "geom",
            name="prop_dir",
            type="capsule",
            size="0.001 0.08",
            pos="0 0 0.05",
            euler="0 1.57 0",
            rgba="1 0 0 1",
            mass="0",
        )
        prop.add("joint", name="prop", type="hinge", frictionloss="0.01")
        # prop.add("joint", name="prop", type="free")

        # shadow hand path
        _XML_SHADOW_HAND = Path(
            _MJ_SIM / "assets/mjx_shadow_hand/right_hand_tips_only.xml"
        )
        # _XML_SHADOW_HAND = Path(_MJ_SIM / "assets/mjx_shadow_hand/right_hand.xml")
        shadow_hand = dm_mjcf.from_path(_XML_SHADOW_HAND)

        shadow_hand_base = shadow_hand.find("body", "rh_forearm")
        shadow_hand_base.pos = [0, 0, 1]

        print(shadow_hand.to_xml_string())

        scene.worldbody.add(
            "camera",
            name="cam",
            mode="targetbody",
            target="right_shadow_hand/rh_palm",
            pos="0.5 0.5 1.5",
        )

        # mocap_body = scene.worldbody.add(
        #     "body",
        #     name="mocap",
        #     pos="0 0 1",
        #     mocap="true",
        # )
        # mocap_geom = mocap_body.add(
        #     "geom", type="box", size="0.01 0.01 0.01", contype="0", conaffinity="0"
        # )
        # mocap_site = mocap_body.add("site")
        # mocap_site.attach(shadow_hand)

        scene.contact.add("pair", geom1="prop", geom2="right_shadow_hand/rh_ffdistal")
        scene.contact.add("pair", geom1="prop", geom2="right_shadow_hand/rh_mfdistal")
        scene.contact.add("pair", geom1="prop", geom2="right_shadow_hand/rh_rfdistal")
        scene.contact.add("pair", geom1="prop", geom2="right_shadow_hand/rh_lfdistal")
        scene.contact.add("pair", geom1="prop", geom2="right_shadow_hand/rh_thdistal")

        m = mj.MjModel.from_xml_string(scene.to_xml_string(), scene.get_assets())
        return mjcf.load_model(m)

    def reset(self, rng: jp.ndarray) -> State:
        rng_prop, rng_qpos_hand, rng_ctrl_hand = jax.random.split(rng, 3)
        low, high = -self._reset_noise_scale, self._reset_noise_scale

        # get new random init permutate states ########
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
        # random_prop_quat = self.random_quaternion(rng_prop)
        init_cylinder_q = jp.array([0])

        # Create a copy of the initial q array
        init_q = jp.concatenate([init_cylinder_q, random_hand_qpos])

        print("[Brax]: initializing pipeline...")
        # create pipeline state from random state and 0 velocity
        pipeline_state = self.pipeline_init(init_q, jp.zeros(self.sys.nv))
        print("[Brax]: initializing pipeline...done")

        # change pipeline state to also have random ctrl
        pipeline_state = pipeline_state.replace(ctrl=random_hand_ctrl)

        obs = self._get_obs(pipeline_state)

        reward, done, zero = jp.zeros(3)
        metrics = {
            "reward_action_penalty": zero,
            "reward_angle": zero,
        }

        return State(pipeline_state, obs, reward, done, metrics)

    def _get_current_cylinder_q(self, data: mjx.Data) -> jaxl.SE3:
        return data.qpos[0]

    def _get_obs(self, data: mjx.Data) -> jp.ndarray:
        """
        observation space:
        Delta pose between goal and current pose of prop (2,) (position l2 norm error and angle from axis-angle)
        Pose of each finger tip in palm frame
         - ff tip (7,)
         - mf tip (7,)
         - rf tip (7,)
         - lf tip (7,)
         - th tip (7,)

        total observation space:
         - 1 x (5 * 7 + 2) = (37,)
        """

        # get d pose of prop
        prop_q = jp.array([data.qpos[0]])

        # get tip poses in world frame
        tip_poses = [
            ux.get_pose(self.mj_model, data, tip_name, ObjType.SITE)
            for tip_name in self._tip_names
        ]

        # transform all poses into palm frame
        T_w_palm = ux.get_pose(self.mj_model, data, self._palm_name, ObjType.GEOM)
        tip_poses = [T_w_palm.inverse() @ T for T in tip_poses]
        flattened_tip_poses = [tip_pose.parameters() for tip_pose in tip_poses]

        o = jp.concatenate([prop_q, *flattened_tip_poses])
        # create array of all poses concatenated

        return o

    def _get_reward(
        self, state: State, data0: State, data: State, action: jp.ndarray
    ) -> float:
        action_penalty = jp.linalg.norm(action) * 0.01  # Encourage efficient actions

        d_angle = data.qpos[0] - data0.qpos[0]

        reward = d_angle - action_penalty - data.time
        state.metrics.update(
            reward_action_penalty=action_penalty,
            reward_angle=d_angle,
        )

        return reward

    def _get_done(self, state, data0, data) -> bool:
        return 0.0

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
        print("... pre action")
        data = self.pipeline_step(data0, action)
        print("... post action")

        obs = self._get_obs(data)
        print(f"{type(obs)=}")

        reward = self._get_reward(state, data0, data, action)
        print(f"{type(reward)=}")

        done = self._get_done(state, data0, data)
        print(f"{type(done)=}")

        state.replace(pipeline_state=data, obs=obs, reward=reward, done=done)

        return state.replace(pipeline_state=data, obs=obs, reward=reward, done=done)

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
        eval_env: "InHandCylinderTurning",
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

            # print(state.obs, state.obs.shape)

            ctrl, _ = jit_inference_fn(state.obs, act_rng)
            state = jit_step(state, ctrl)
            rollout.append(state.pipeline_state)

        # convert to numpy array
        frames = np.array(eval_env.render(rollout[::render_every]))

        # proper dimensions of frames
        frames = np.transpose(np.array(frames), axes=(0, 3, 1, 2))

        return frames
