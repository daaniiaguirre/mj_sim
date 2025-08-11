from pathlib import Path

import glfw
import mujoco as mj
import numpy as np
from dm_control import mjcf
from robot_descriptions import ur10_description, ur10e_mj_description

from robots.base_robot import BaseRobot
from sims import BaseSim
from sims.base_sim import SimSync
from utils.mj import (
    RobotInfo,
    get_contact_states,
)


class MjSim(BaseSim):
    def __init__(self):
        super().__init__()

        self._model, self._data = self.init()

        self.threads = [self.spin]

    def init(self):
        # root
        _MJ_SIM = Path(__file__).parent.parent

        scene = mj.MjSpec().from_file(str(_MJ_SIM / "scenes/empty.xml"))

        hande_1 = mj.MjSpec().from_file(
            str(_MJ_SIM / "assets/robotiq_hande/hande2.xml")
        )
        hande_2 = mj.MjSpec().from_file(
            str(_MJ_SIM / "assets/robotiq_hande/hande2.xml")
        )

        ur10_1 = mj.MjSpec.from_file(ur10e_mj_description.MJCF_PATH)
        ur10_2 = mj.MjSpec.from_file(ur10e_mj_description.MJCF_PATH)

        attachment_site_ur10_1: mj.MjsSite = ur10_1.worldbody.find_all(
            mj.mjtObj.mjOBJ_SITE
        )[0]
        attachment_site_ur10_1.attach_body(hande_1.worldbody.first_body())

        scene.worldbody.add_frame(
            name="robot_1",
            pos=[0, 0, 0],
            euler=np.array([0, 0, 0]),
        ).attach_body(ur10_1.worldbody.first_body(), "robot_1/")

        attachment_site_ur10_2: mj.MjsSite = ur10_2.worldbody.find_all(
            mj.mjtObj.mjOBJ_SITE
        )[0]
        attachment_site_ur10_2.attach_body(hande_2.worldbody.first_body())

        scene.worldbody.add_frame(
            name="robot_2",
            pos=[2, 0, 0],
            euler=np.array([0, 0, 0]),
        ).attach_body(ur10_2.worldbody.first_body(), "robot_2/")

        m = scene.compile()

        d = mj.MjData(m)

        # step once to compute the poses of objects
        mj.mj_step(m, d)

        return m, d

    def spin(self, ss: SimSync):
        while True:
            ss.step()

    @property
    def data(self) -> mj.MjData:
        return self._data

    @property
    def model(self) -> mj.MjModel:
        return self._model

    def keyboard_callback(self, key: int):
        if key is glfw.KEY_SPACE:
            print("You pressed space...")


if __name__ == "__main__":
    sim = MjSim()
    sim.run()
