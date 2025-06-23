from pathlib import Path

import glfw
import mujoco as mj
import numpy as np
from dm_control import mjcf

from sims import BaseSim
from sims.base_sim import SimSync


class MjSim(BaseSim):
    def __init__(self):
        super().__init__()

        self._model, self._data = self.init()

        self.threads = [self.spin]

    def init(self):
        # root
        _HERE = Path(__file__).parent.parent.parent
        # scene path
        _XML_SCENE = Path(_HERE / "scenes/empty.xml")
        scene = mjcf.from_path(_XML_SCENE)

        # shadow hand path
        _XML_PENDULUM = Path(_HERE / "assets/pendulum/pendulum.xml")
        pendulum = mjcf.from_path(_XML_PENDULUM)

        pendulum.worldbody.add(
            "camera",
            name="cam",
            pos="1 1 1",
            mode="targetbody",
            target="beam",
        )

        scene.attach(pendulum)

        m = mj.MjModel.from_xml_string(pendulum.to_xml_string(), pendulum.get_assets())
        # m = mj.MjModel.from_xml_string(scene.to_xml_string(), scene.get_assets())
        d = mj.MjData(m)

        # step once to compute the poses of objects
        mj.mj_step(m, d)

        return m, d

    def get_o(self) -> np.ndarray:
        theta = self.data.joint(0).qpos
        dtheta = self.data.joint(0).qvel
        return np.concatenate([theta, dtheta])

    def get_a(self) -> np.ndarray:
        theta = self.data.joint(0).qpos
        dtheta = self.data.joint(0).qvel
        m = 1
        l = 1
        g = 9.82
        kp = 10
        kd = 10
        theta_d = 0
        dtheta_d = 0
        tau = (
            -m * l * np.sin(theta) * g
            + kp * (theta_d - theta)
            + kd * (dtheta_d - dtheta)
        )
        return tau

    def get_r(self) -> np.ndarray:
        self._control_cost_weight = 0.01
        self._balance_reward_weight = 1.0
        self._velocity_penalty_weight = 0.1
        theta = self.data.joint(0).qpos
        dtheta = self.data.joint(0).qvel

        balance_reward = self._balance_reward_weight * np.cos(theta)

        # Penalty for angular velocity (want to minimize swinging)
        velocity_penalty = self._velocity_penalty_weight * np.square(dtheta)

        a = self.get_a()

        # Control cost
        ctrl_cost = self._control_cost_weight * np.sum(np.square(a))

        total_reward = balance_reward - velocity_penalty - ctrl_cost

        return total_reward.flatten()

    def get_d(self) -> int:
        return 0

    def spin(self, ss: SimSync):
        i = 0

        episode_data = {
            "states": [],
            "actions": [],
            "next_states": [],
            "rewards": [],
            "dones": [],
            "metrics": [],
        }

        while True:
            o = self.get_o()
            a = self.get_a()

            self.data.actuator(0).ctrl = a

            ss.step()

            o2 = self.get_o()

            r = self.get_r()

            d = self.get_d()

            episode_data["states"].append(o)
            episode_data["actions"].append(a)
            episode_data["next_states"].append(o2)
            episode_data["rewards"].append(r)
            episode_data["dones"].append(d)
            i += 1

            if i % 1000 == 0:
                self.data.joint(0).qpos = np.random.uniform(-1, 1)
            if i > 10_000:
                break

        dataset = {
            "states": np.array(episode_data["states"]),
            "actions": np.array(episode_data["actions"]),
            "next_states": np.array(episode_data["next_states"]),
            "rewards": np.array(episode_data["rewards"]).flatten(),
            "dones": np.array(episode_data["dones"]),
        }
        output_path = "tmp/pendulum_single_sim_dataset.npz"
        np.savez(output_path, **dataset)
        print("done...")

    @property
    def data(self) -> mj.MjData:
        return self._data

    @property
    def model(self) -> mj.MjModel:
        return self._model

    def keyboard_callback(self, key: int):
        if key is glfw.KEY_SPACE:
            print("You pressed space...")
            self.data.joint(0).qpos = 1.0


if __name__ == "__main__":
    sim = MjSim()
    sim.run(headless=True)
