from pathlib import Path
from typing import Callable, List, Sequence

import flax
import jax
import mujoco
import mujoco as mj
import mujoco.mjx as mjx
import numpy as np
from brax import base
from brax.envs.base import PipelineEnv, State
from brax.io import mjcf
from etils import epath
from jax import numpy as jp


class InspirePickUp(PipelineEnv):
    def __init__(
        self,
        **kwargs,
    ):
        """
        InspirePickUp is a simulation environment for a humanoid robot running task.

        Attributes:
            _forward_reward_weight (float): Weight for the forward reward.
            _ctrl_cost_weight (float): Weight for the control cost penalty.
            _healthy_reward (float): Reward given when the humanoid is in a healthy state.
            _terminate_when_unhealthy (bool): Whether to terminate the episode when unhealthy.
            _healthy_z_range (tuple[float, float]): Range of z-axis values considered healthy.
            _reset_noise_scale (float): Magnitude of random noise added during reset.
            _exclude_current_positions_from_observation (bool): Whether to exclude current positions
                                                                from observations.
        """
        forward_reward_weight = 1.25
        ctrl_cost_weight = 0.1
        healthy_reward = 5.0
        terminate_when_unhealthy = True
        healthy_z_range = (1.0, 2.0)
        reset_noise_scale = 1e-2
        exclude_current_positions_from_observation = True

        path = epath.Path(epath.resource_path("mujoco")) / ("mjx/test_data/humanoid")
        self.mj_model = mujoco.MjModel.from_xml_path((path / "humanoid.xml").as_posix())
        self.mj_model.opt.solver = mujoco.mjtSolver.mjSOL_CG
        self.mj_model.opt.iterations = 6
        self.mj_model.opt.ls_iterations = 6

        sys = mjcf.load_model(self.mj_model)

        # the number of times to step the physics pipeline for each environment step
        physics_steps_per_control_step = 5
        kwargs["n_frames"] = kwargs.get("n_frames", physics_steps_per_control_step)
        kwargs["backend"] = "mjx"

        super().__init__(sys, **kwargs)

        self._forward_reward_weight = forward_reward_weight
        self._ctrl_cost_weight = ctrl_cost_weight
        self._healthy_reward = healthy_reward
        self._terminate_when_unhealthy = terminate_when_unhealthy
        self._healthy_z_range = healthy_z_range
        self._reset_noise_scale = reset_noise_scale
        self._exclude_current_positions_from_observation = (
            exclude_current_positions_from_observation
        )

        # Calculate observation size manually
        self._observation_size = self._calculate_observation_size()

        # Get action ranges from MJCF model
        ctrl_range = self.sys.mj_model.actuator_ctrlrange

    def init(self):
        # root
        _MJ_SIM = Path(__file__).parent.parent
        # scene path
        _XML_SCENE = Path(_MJ_SIM / "scenes/empty.xml")
        scene = mjcf.from_path(_XML_SCENE)

        _XML_RH56DFTP_2R = (
            _MJ_SIM
            / "assets/4ne1_g-10000_primitiv-kinematic_rev.C/RH56DFTP/RH56DFTP_2R_new.xml"
        )
        # _XML_RH56DFTP_2R = _MJ_SIM / "assets/shadow_hand/left_hand.xml"
        rh56dftp_2r = mjcf.from_path(_XML_RH56DFTP_2R)

        # base = rh56dftp_2r.worldbody.find("body", "rh_forearm")
        # base = rh56dftp_2r.worldbody.find("body", "lh_forearm")
        base = rh56dftp_2r.worldbody.find("body", "RH56DFTP_2R")

        base.gravcomp = "1"

        base.add("joint", name="x", type="slide", axis="1 0 0", range="-1 1")
        base.add("joint", name="y", type="slide", axis="0 1 0", range="-1 1")
        base.add("joint", name="z", type="slide", axis="0 0 1", range="-1 1")

        base.add("joint", name="roll", type="hinge", axis="1 0 0", range="-3.14 3.14")
        base.add("joint", name="pitch", type="hinge", axis="0 1 0", range="-3.14 3.14")
        base.add("joint", name="yaw", type="hinge", axis="0 0 1", range="-3.14 3.14")

        # site names

        # bns = [f"{fn}_tip" for fn in self.fingers_abb]
        finger_tip_body_names = [
            "right_thumb_4",
            "right_index_2",
            "right_middle_2",
            "right_ring_2",
            "right_little_2",
        ]
        # bns = [f"lh_{fn}distal" for fn in self.fingers_abb]
        for fn, bn in zip(self.fingers, finger_tip_body_names):
            distal_body = rh56dftp_2r.worldbody.find("body", bn)
            distal_body.add("site", name=fn, pos="0 0 0.025")

        actuators = rh56dftp_2r.actuator.all_children()

        a_x = rh56dftp_2r.actuator.add(
            "position", name="x", joint="x", kp="1000", kv="100"
        )
        a_y = rh56dftp_2r.actuator.add(
            "position", name="y", joint="y", kp="1000", kv="100"
        )
        a_z = rh56dftp_2r.actuator.add(
            "position", name="z", joint="z", kp="1000", kv="100"
        )

        a_roll = rh56dftp_2r.actuator.add(
            "position",
            name="roll",
            joint="roll",
            kp="1000",
            kv="100",
            ctrlrange="-3.14 3.14",
        )
        a_pitch = rh56dftp_2r.actuator.add(
            "position",
            name="pitch",
            joint="pitch",
            kp="1000",
            kv="100",
            ctrlrange="-3.14 3.14",
        )
        a_yaw = rh56dftp_2r.actuator.add(
            "position",
            name="yaw",
            joint="yaw",
            kp="1000",
            kv="100",
            ctrlrange="-3.14 3.14",
        )
        actuators.append(a_x)
        actuators.append(a_y)
        actuators.append(a_z)
        actuators.append(a_roll)
        actuators.append(a_pitch)
        actuators.append(a_yaw)

        base.pos = [0, 0, 0.5]

        hand = scene.attach(rh56dftp_2r)
        # hand.add("freejoint")
        # hand

        # load in obj
        han_eco_mod_6 = mjcf.from_file(_MJ_SIM / "assets/HARTING/han_eco_mod_6.xml")

        han_eco_mod_6 = scene.attach(han_eco_mod_6)

        han_eco_mod_6.add("freejoint")

        scene.worldbody.add("body", name="wrist", mocap="true").add(
            "geom", name="wrist", size="0.01", contype="0", conaffinity="0"
        )
        scene.worldbody.add("body", name="thumb_target", mocap="true").add(
            "geom", name="thumb_target", size="0.01", contype="0", conaffinity="0"
        )
        scene.worldbody.add("body", name="first_target", mocap="true").add(
            "geom", name="first_target", size="0.01", contype="0", conaffinity="0"
        )
        scene.worldbody.add("body", name="middle_target", mocap="true").add(
            "geom", name="middle_target", size="0.01", contype="0", conaffinity="0"
        )
        scene.worldbody.add("body", name="ring_target", mocap="true").add(
            "geom", name="ring_target", size="0.01", contype="0", conaffinity="0"
        )
        scene.worldbody.add("body", name="little_target", mocap="true").add(
            "geom", name="little_target", size="0.01", contype="0", conaffinity="0"
        )

        m = mj.MjModel.from_xml_string(scene.to_xml_string(), scene.get_assets())
        d = mj.MjData(m)

        # step once to compute the poses of objects
        mj.mj_step(m, d)

        return m, d

    @property
    def observation_size(self) -> int:
        """Safe observation size access that doesn't trigger pipeline init."""
        return self._observation_size

    # @property
    # def action_size(self) -> int:
    #     """Safe action size access."""
    #     return self._action_size

    def reset(self, rng: jp.ndarray) -> State:
        """
        Resets the environment to an initial state.

        Args:
            rng (jp.ndarray): Random key for initializing the environment.

        Returns:
            State: Initial environment state.
        """
        rng, rng1, rng2 = jax.random.split(rng, 3)

        low, hi = -self._reset_noise_scale, self._reset_noise_scale
        qpos = self.sys.qpos0 + jax.random.uniform(
            rng1, (self.sys.nq,), minval=low, maxval=hi
        )
        qvel = jax.random.uniform(rng2, (self.sys.nv,), minval=low, maxval=hi)

        data = self.pipeline_init(qpos, qvel)

        obs = self._get_obs(data, jp.zeros(self.sys.nu))

        reward, done, zero = jp.zeros(3)
        metrics = {
            "forward_reward": zero,
            "reward_linvel": zero,
            "reward_quadctrl": zero,
            "reward_alive": zero,
            "x_position": zero,
            "y_position": zero,
            "distance_from_origin": zero,
            "x_velocity": zero,
            "y_velocity": zero,
        }
        return State(data, obs, reward, done, metrics)

    def step(self, state: State, action: jp.ndarray) -> State:
        """
        Runs one timestep of the environment's dynamics.

        Args:
            state (State): Current state of the environment.
            action (jp.ndarray): Action to be applied.

        Returns:
            State: Updated state after applying the action.
        """
        data0: mj.MjData = state.pipeline_state
        data: mj.MjData = self.pipeline_step(data0, action)

        dff_ctrl = action[0]
        dth_radial_ctrl = action[1]
        dth_clamp_ctrl = action[2]
        R_col_1 = action[3:6]
        R_col_2 = action[6:9]
        dt = action[9:]

        done = 0  # get pose of object

        # get

        min_z, max_z = self._healthy_z_range
        is_healthy = jp.where(data.q[2] < min_z, 0.0, 1.0)
        is_healthy = jp.where(data.q[2] > max_z, 0.0, is_healthy)

        obs = self._get_obs(data, action)

        reward = self.reward(state, data0, data, action)

        done = 1.0 - is_healthy if self._terminate_when_unhealthy else 0.0

        return state.replace(pipeline_state=data, obs=obs, reward=reward, done=done)

    def reward(
        self, state: State, data0: State, data: State, action: jp.ndarray
    ) -> float:
        """
        Computes the reward for the current state transition.

        Args:
            state (State): Current state.
            data0 (State): Previous state data.
            data (State): Current state data.
            action (jp.ndarray): Action applied.

        Returns:
            float: Computed reward.
        """
        com_before = data0.subtree_com[1]
        com_after = data.subtree_com[1]
        velocity = (com_after - com_before) / self.dt
        forward_reward = self._forward_reward_weight * velocity[0]

        min_z, max_z = self._healthy_z_range
        is_healthy = jp.where(data.q[2] < min_z, 0.0, 1.0)
        is_healthy = jp.where(data.q[2] > max_z, 0.0, is_healthy)
        if self._terminate_when_unhealthy:
            healthy_reward = self._healthy_reward
        else:
            healthy_reward = self._healthy_reward * is_healthy

        ctrl_cost = self._ctrl_cost_weight * jp.sum(jp.square(action))

        reward = forward_reward + healthy_reward - ctrl_cost

        state.metrics.update(
            forward_reward=forward_reward,
            reward_linvel=forward_reward,
            reward_quadctrl=-ctrl_cost,
            reward_alive=healthy_reward,
            x_position=com_after[0],
            y_position=com_after[1],
            distance_from_origin=jp.linalg.norm(com_after),
            x_velocity=velocity[0],
            y_velocity=velocity[1],
        )

        return reward

    def _get_obs(self, data: mjx.Data, action: jp.ndarray) -> jp.ndarray:
        """
        Observes the humanoid's state, including position, velocity, and other features.

        Args:
            data (mjx.Data): Current environment data.
            action (jp.ndarray): Action applied in the current step.

        Returns:
            jp.ndarray: Observation vector.
        """
        position = data.qpos

        if self._exclude_current_positions_from_observation:
            position = position[2:]

        return jp.concatenate(
            [
                position,
                data.qvel,
                data.cinert[1:].ravel(),
                data.cvel[1:].ravel(),
                data.qfrc_actuator,
            ]
        )

    def render(
        self,
        trajectory: List[base.State],
        camera: str | None = None,
        width: int = 320,
        height: int = 240,
    ) -> Sequence[jp.ndarray]:
        camera = camera or "side"
        return super().render(trajectory, camera=camera, width=width, height=height)

    def get_demo_video(
        self,
        make_inference_fn: Callable,
        params: tuple,
        eval_env: "InspirePickUp",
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
