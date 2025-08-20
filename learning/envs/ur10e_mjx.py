from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jnp
import mujoco
import mujoco as mj
from etils import epath
from ml_collections import config_dict
from mujoco import mjx
from mujoco_playground._src import mjx_env
from robot_descriptions import (
    ur10e_mj_description,
)


def default_config() -> config_dict.ConfigDict:
    return config_dict.create(
        ctrl_dt=0.01, sim_dt=0.01, episode_length=1000, action_repeat=1, noise_lim=0.1
    )


class UR10e(mjx_env.MjxEnv):
    def __init__(
        self,
        config: config_dict.ConfigDict = default_config(),
        config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
    ):
        super().__init__(config, config_overrides=config_overrides)
        self.ctrl_scale = 0.01
        self._mj_model = self._init_model()
        self._mj_model.opt.timestep = self.sim_dt
        self._mjx_model = mjx.put_model(self._mj_model)
        self._post_init()

    def _init_model(self) -> mj.MjModel:
        self.arm_A_name = "arm_A"
        self._xml_path = (
            epath.Path(__file__).parent.parent.parent / "scenes/empty_mjx.xml"
        )

        self.scene = mj.MjSpec.from_file(self._xml_path.as_posix())
        self.arm = mj.MjSpec.from_file(ur10e_mj_description.MJCF_PATH)
        # self.arm = mj.MjSpec.from_file(ur10e_mj_description.MJCF_PATH)
        self.arm_A_name = "arm_A"

        self.home_q = jnp.deg2rad(jnp.array([-90, -90, -90, -90, 90, 0]))
        self.home_ctrl = jnp.deg2rad(jnp.array([-90, -90, -90, -90, 90, 0]))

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
            pos=[0, 0, 3],
            quat=[1, 0, 0, 0],
        ).attach_body(self.arm.worldbody.first_body(), prefix=f"{self.arm_A_name}/")

        return self.scene.compile()

    def _post_init(self) -> None:
        # Get joint addresses for easier access
        self._joint_qposadrs = []
        for i in range(1, 7):  # UR10e has 6 joints
            joint_name = (
                f"{self.arm_A_name}/shoulder_pan_joint"
                if i == 1
                else f"{self.arm_A_name}/shoulder_lift_joint"
                if i == 2
                else f"{self.arm_A_name}/elbow_joint"
                if i == 3
                else f"{self.arm_A_name}/wrist_1_joint"
                if i == 4
                else f"{self.arm_A_name}/wrist_2_joint"
                if i == 5
                else f"{self.arm_A_name}/wrist_3_joint"
            )
            joint_id = self._mj_model.joint(joint_name).id
            self._joint_qposadrs.append(self._mj_model.jnt_qposadr[joint_id])
        self.ctrl_limits = jnp.array(self.mj_model.actuator_ctrlrange)
        self.min_ctrl = self.ctrl_limits[:, 0]
        self.max_ctrl = self.ctrl_limits[:, 1]

    # @jax.jit
    def _normalize_action(self, action: jax.Array) -> jax.Array:
        return self.min_ctrl + (action + 1) / 2 * (self.max_ctrl - self.min_ctrl)

    def reset(self, rng: jax.Array) -> mjx_env.State:
        rng, rng1, rng2 = jax.random.split(rng, 3)

        # Initialize qpos around home position with small noise
        qpos = jnp.zeros(self.mjx_model.nq)

        qpos = self.home_q + jax.random.uniform(
            rng1, minval=-self._config.noise_lim, maxval=self._config.noise_lim
        )

        # Initialize qvel with small noise
        qvel = 0.01 * jax.random.normal(rng2, (self.mjx_model.nv,))

        data = mjx_env.init(self.mjx_model, qpos=qpos, qvel=qvel)

        metrics = {
            "reward/distance_to_goal": jnp.zeros(()),
            "reward/control_cost": jnp.zeros(()),
        }
        info = {"rng": rng}

        reward, done = jnp.zeros(2)
        obs = self._get_obs(data, jnp.zeros(self.mjx_model.nu))

        # return braxState(data, obs, reward, done, metrics, info)
        return mjx_env.State(data, obs, reward, done, metrics, info)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        action = self.ctrl_scale * self._normalize_action(action)

        action = state.data.ctrl + action

        # jax.debug.print("action = {x}", x=action)
        data = mjx_env.step(self.mjx_model, state.data, action, self.n_substeps)

        # Compute reward
        reward = self._get_reward(data, action, state.metrics)

        # Check termination conditions
        done = jnp.isnan(data.qpos).any() | jnp.isnan(data.qvel).any()
        done = done.astype(float)

        # jax.debug.print("done = {x}", x=done)

        obs = self._get_obs(data, action)

        # return braxState(data, obs, reward, done, state.metrics, state.info)
        return mjx_env.State(data, obs, reward, done, state.metrics, state.info)

    # @jax.jit
    def _get_reward(
        self,
        data: mjx.Data,
        action: jax.Array,
        metrics: dict[str, Any],
    ) -> jax.Array:
        # Distance to goal position
        current_qpos = jnp.array([data.qpos[adr] for adr in self._joint_qposadrs])
        # jax.debug.print("current_qpos = {x}", x=current_qpos)
        distance_to_goal = jnp.linalg.norm(current_qpos - self.goal_qpos)

        # jax.debug.print("distance_to_goal = {x}", x=distance_to_goal)
        # jax.debug.print("current_qpos = {x}", x=current_qpos)

        # jax.debug.print("distance_to_goal = {x}", x=distance_to_goal)
        metrics["reward/distance_to_goal"] = distance_to_goal

        # Control cost
        control_cost = jnp.sum(jnp.square(action))
        # jax.debug.print("action = {x}", x=action)
        # jax.debug.print("control_cost = {x}", x=control_cost)
        metrics["reward/control_cost"] = control_cost

        # jax.debug.print("debug {x}", x=distance_to_goal)

        # Combine rewards (higher weight for reaching goal)
        reward = -distance_to_goal - 0.1 * control_cost

        return reward

    # @jax.jit
    def _get_obs(self, data: mjx.Data, action: jax.Array) -> jax.Array:
        """Get observation consisting of joint positions and velocities."""
        qpos = jnp.concatenate(
            [data.qpos[adr].reshape(1) for adr in self._joint_qposadrs]
        )
        qvel = data.qvel[
            : len(self._joint_qposadrs)
        ]  # First nv elements are arm velocities

        return jnp.concatenate([qpos, qvel])

    @property
    def mj_model(self) -> mujoco.MjModel:
        return self._mj_model

    @property
    def mjx_model(self) -> mjx.Model:
        return self._mjx_model

    @property
    def action_size(self) -> int:
        return self.mjx_model.nu

    @property
    def xml_path(self) -> str:
        return self._xml_path
