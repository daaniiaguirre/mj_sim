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

        self.tasks = [self.spin]

    def init(self):
        # root
        _HERE = Path(__file__).parent.parent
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

    def spin(self, ss: SimSync):
        m = 1
        l = 1
        g = 9.82
        kp = 10
        kd = 10
        theta_d = 0
        dtheta_d = 0
        i = 0
        while i < 1000:
            theta = self.data.joint(0).qpos
            dtheta = self.data.joint(0).qvel
            tau = (
                -m * l * np.sin(theta) * g
                + kp * (theta_d - theta)
                + kd * (dtheta_d - dtheta)
            )
            self.data.actuator(0).ctrl = tau
            print(theta, dtheta)
            ss.step()
            i += 1
            if i % 100 == 0:
                self.data.joint(0).qpos = np.random.random()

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
    sim.run()
