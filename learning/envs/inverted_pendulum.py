from typing import Callable, List, Sequence

import flax
import jax
import mujoco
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


class InvertedPendulum(PipelineEnv):
    def __init__(
        self,
        **kwargs,
    ):
        """
        InvertedPendulum is a simulation environment for the classic control problem.
        """
        # Pendulum-specific parameters
        self._angle_threshold = 0.2  # radians (~12 degrees) from vertical
        self._balance_reward_weight = 1.0
        self._velocity_penalty_weight = 0.1
        self._control_cost_weight = 0.01
        self._reset_noise_scale = 0.05
        self._exclude_current_positions_from_observation = True

        sys = self.init()

        # Physics parameters
        self.mj_model = sys.mj_model
        self.mj_model.opt.solver = mujoco.mjtSolver.mjSOL_CG
        self.mj_model.opt.iterations = 6
        self.mj_model.opt.ls_iterations = 6

        # Step configuration
        physics_steps_per_control_step = 5
        kwargs["n_frames"] = kwargs.get("n_frames", physics_steps_per_control_step)
        kwargs["backend"] = "mjx"

        super().__init__(sys, **kwargs)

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
    def action_spec(self) -> ActionSpec:
        return self._action_spec

    def init(self) -> System:
        # root
        _MJ_SIM = Path(__file__).parent.parent.parent

        # pendulum path
        _XML_PENDULUM = Path(_MJ_SIM / "assets/pendulum/pendulum.xml")
        pendulum = dm_mjcf.from_path(_XML_PENDULUM)
        pendulum.worldbody.add(
            "camera",
            name="cam",
            pos="1 1 1",
            mode="targetbody",
            target="beam",
        )

        m = mj.MjModel.from_xml_string(pendulum.to_xml_string(), pendulum.get_assets())

        return mjcf.load_model(m)

    def reset(self, rng: jp.ndarray) -> State:
        """Resets the environment to an initial state."""
        rng, rng1, rng2 = jax.random.split(rng, 3)

        # Start near upright position with some noise
        low, hi = -self._reset_noise_scale, self._reset_noise_scale
        qpos = self.sys.qpos0 + jax.random.uniform(
            rng1, (self.sys.nq,), minval=low, maxval=hi
        )
        qvel = jax.random.uniform(rng2, (self.sys.nv,), minval=low, maxval=hi)

        data = self.pipeline_init(qpos, qvel)
        obs = self._get_obs(data, jp.zeros(self.sys.nu))

        reward, done, zero = jp.zeros(3)
        metrics = {
            "balance_reward": zero,
            "velocity_penalty": zero,
            "control_cost": zero,
            "angle": zero,
            "angular_velocity": zero,
        }
        return State(data, obs, reward, done, metrics)

    def step(self, state: State, action: jp.ndarray) -> State:
        """Runs one timestep of the environment's dynamics."""
        data0 = state.pipeline_state
        data = self.pipeline_step(data0, action)

        # Get angle from vertical (qpos[1] is the rotational joint)
        angle = data.qpos[1]
        ang_vel = data.qvel[1]

        # Check if pendulum has fallen
        done = jp.where(jp.abs(angle) > self._angle_threshold, 1.0, 0.0)

        obs = self._get_obs(data, action)
        reward = self.reward(state, data0, data, action, angle, ang_vel)

        return state.replace(pipeline_state=data, obs=obs, reward=reward, done=done)

    def reward(
        self,
        state: State,
        data0: State,
        data: State,
        action: jp.ndarray,
        angle: float,
        ang_vel: float,
    ) -> float:
        """Computes the reward for the current state transition."""
        # Reward for being upright (cosine of angle)
        balance_reward = self._balance_reward_weight * jp.cos(angle)

        # Penalty for angular velocity (want to minimize swinging)
        velocity_penalty = self._velocity_penalty_weight * jp.square(ang_vel)

        # Control cost
        ctrl_cost = self._control_cost_weight * jp.sum(jp.square(action))

        total_reward = balance_reward - velocity_penalty - ctrl_cost

        state.metrics.update(
            balance_reward=jp.array(balance_reward),
            velocity_penalty=jp.array(-velocity_penalty),
            control_cost=jp.array(-ctrl_cost),
            angle=jp.array(angle),
            angular_velocity=jp.array(ang_vel),
        )

        return total_reward

    def _get_obs(self, data: mjx.Data, action: jp.ndarray) -> jp.ndarray:
        """Observes the pendulum's state (angle and angular velocity)."""
        position = data.qpos
        velocity = data.qvel

        if self._exclude_current_positions_from_observation:
            position = position[1:]  # Only keep the joint angle, not the base position

        # For pendulum, we just need angle and angular velocity
        return jp.concatenate(
            [
                position,  # joint angle
                velocity,  # angular velocity
            ]
        )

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
        eval_env: "InvertedPendulum",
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
