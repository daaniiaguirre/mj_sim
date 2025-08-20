from typing import Callable, List, Sequence

import brax
import flax
import jax
import jax.numpy as jnp
import mujoco
import mujoco as mj
import mujoco.mjx as mjx
import numpy as np
from brax import base
from brax.base import System
from brax.envs import State

# from brax.base import State, System
from brax.envs.base import PipelineEnv
from brax.io import mjcf
from etils import epath
from jax import numpy as jp
from robot_descriptions import (
    robotiq_2f85_mj_description,
    ur10e_mj_description,
)


@flax.struct.dataclass
class ActionSpec:
    high: jp.ndarray
    low: jp.ndarray
    shape: tuple

    def clip(self, actions: jp.ndarray) -> jp.ndarray:
        """Clip actions to the valid range."""
        return jp.clip(actions, self.low, self.high)

    def scale(self, normalized_actions: jp.ndarray) -> jp.ndarray:
        """Scale actions from [-1, 1] range to environment's actual range."""
        return self.low + (normalized_actions + 1.0) * (self.high - self.low) / 2.0

    def normalize(self, actions: jp.ndarray) -> jp.ndarray:
        """Normalize actions to [-1, 1] range."""
        return 2.0 * (actions - self.low) / (self.high - self.low) - 1.0


class UR10e(PipelineEnv):
    def __init__(
        self,
        **kwargs,
    ):
        """
        HumanoidRunning is a simulation environment for a humanoid robot running task.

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
        jax.debug.print("!!!!!!!!!!!!!!!!!!!!!!!!!!")
        forward_reward_weight = 1.25
        ctrl_cost_weight = 0.1
        healthy_reward = 5.0
        terminate_when_unhealthy = True
        healthy_z_range = (1.0, 2.0)
        reset_noise_scale = 1e-2
        exclude_current_positions_from_observation = True

        sys = self.init()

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
        self._action_spec = ActionSpec(
            high=jp.array(ctrl_range[:, 1])
            if ctrl_range.size > 0
            else jp.ones(self.sys.nu),
            low=jp.array(ctrl_range[:, 0])
            if ctrl_range.size > 0
            else -jp.ones(self.sys.nu),
            shape=(self.sys.nu,),
        )

    def _calculate_observation_size(self) -> int:
        """Correct observation size calculation matching Brax's implementation"""
        d = mj.MjData(self.mj_model)
        mj.mj_step(self.mj_model, d)
        o_size = len(self._get_obs(d, jp.zeros(self.mj_model.na)))
        del d
        return o_size

    @property
    def observation_size(self) -> int:
        """Safe observation size access that doesn't trigger pipeline init."""
        return self._observation_size

    def init(self) -> System:
        self.arm_A_name = "arm_A"
        # path = epath.Path(epath.resource_path("mujoco")) / ("mjx/test_data/humanoid")
        path = epath.Path(__file__).parent.parent.parent / ("scenes/empty.xml")

        self.scene = mj.MjSpec.from_file(str(path))
        self.arm = mj.MjSpec.from_file(ur10e_mj_description.MJCF_PATH)

        # self.key: mj.MjsKey = self.arm.key("home")
        self.home_q = jnp.array([-90, -90, -90, -90, 90, 0])
        self.home_ctrl = jnp.array([-90, -90, -90, -90, 90, 0])

        self.goal_qpos = jnp.array(
            [
                -1.57164700e00,
                -1.83474929e00,
                -2.15635775e00,
                -7.21053124e-01,
                1.52077162e00,
                2.02127267e-05,
            ]
        )
        self.goal_ctrl = jnp.array(
            [
                -1.57164700e00,
                -1.82521327e00,
                -2.15136273e00,
                -7.20543575e-01,
                1.52076979e00,
                2.02127267e-05,
            ]
        )

        self.scene.worldbody.add_frame(
            pos=[0, 0, 0],
            quat=[1, 0, 0, 0],
        ).attach_body(self.arm.worldbody.first_body(), prefix=f"{self.arm_A_name}/")

        self.mj_model: mj.MjModel = self.scene.compile()

        self.mj_model.opt.solver = mujoco.mjtSolver.mjSOL_CG
        self.mj_model.opt.iterations = 6
        self.mj_model.opt.ls_iterations = 6

        return mjcf.load_model(self.mj_model)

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

        qpos = self.home_q + jax.random.uniform(
            rng1, (self.sys.nq,), minval=low, maxval=hi
        )
        # qpos = self.sys.qpos0 + jax.random.uniform(
        #     rng1, (self.sys.nq,), minval=low, maxval=hi
        # )

        qvel = jax.random.uniform(rng2, (self.sys.nv,), minval=low, maxval=hi)

        # obs random start is overridden
        data: State = self.pipeline_init(qpos, qvel)

        obs = self._get_obs(data, jp.zeros(self.sys.nu))

        reward, done, zero = jp.zeros(3)
        metrics = {"reward": []}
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
        data0 = state.pipeline_state
        data = self.pipeline_step(data0, action)

        obs = self._get_obs(data, action)

        reward = self.reward(state, data0, data, action)

        # done = 1.0 - is_healthy if self._terminate_when_unhealthy else 0.0
        done = 0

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

        reward = jnp.linalg.norm(data0.q - self.home_q)

        # com_before = data0.subtree_com[1]
        # com_after = data.subtree_com[1]
        # velocity = (com_after - com_before) / self.dt
        # forward_reward = self._forward_reward_weight * velocity[0]

        # min_z, max_z = self._healthy_z_range
        # is_healthy = jp.where(data.q[2] < min_z, 0.0, 1.0)
        # is_healthy = jp.where(data.q[2] > max_z, 0.0, is_healthy)
        # if self._terminate_when_unhealthy:
        #     healthy_reward = self._healthy_reward
        # else:
        #     healthy_reward = self._healthy_reward * is_healthy

        # ctrl_cost = self._ctrl_cost_weight * jp.sum(jp.square(action))

        # reward = forward_reward + healthy_reward - ctrl_cost
        state.metrics.update(
            reward=reward
            # forward_reward=forward_reward,
            # reward_linvel=forward_reward,
            # reward_quadctrl=-ctrl_cost,
            # reward_alive=healthy_reward,
            # x_position=com_after[0],
            # y_position=com_after[1],
            # distance_from_origin=jp.linalg.norm(com_after),
            # x_velocity=velocity[0],
            # y_velocity=velocity[1],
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
        return jp.concatenate(
            [
                data.qpos,
                data.qvel,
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
        eval_env: "UR10e",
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
