from pathlib import Path

import glfw
import mujoco as mj
from dm_control import mjcf

from robots.base_robot import BaseRobot
from sims import BaseSim
from sims.base_sim import SimSync
from utils.mj import (
    RobotInfo,
    get_bodies_in_contact,
    get_contact_states,
)


class MjSim(BaseSim):
    def __init__(self):
        super().__init__()

        self._model, self._data = self.init()

        self.tasks = [self.spin]

        print(self.data.joint(0))

    def init(self):
        # root
        _HERE = Path(__file__).parent.parent
        # scene path
        _XML_SCENE = Path(_HERE / "scenes/empty.xml")
        scene = mjcf.from_path(_XML_SCENE)
        neura_right = mjcf.from_path(
            _HERE / "assets/4ne1_g-10000_primitiv-kinematic_rev.C/out_right.xml"
        )
        neura_left = mjcf.from_path(
            _HERE / "assets/4ne1_g-10000_primitiv-kinematic_rev.C/out_left.xml"
        )
        # neura2 = mjcf.from_path(
        #     _HERE / "assets/4ne1_g-10000_primitiv-kinematic_rev.C/out.xml"
        # )

        # scene.attach(neura_right)
        scene.attach(neura_left)
        # scene.attach(neura_2)

        m = mj.MjModel.from_xml_string(scene.to_xml_string(), scene.get_assets())
        d = mj.MjData(m)

        # step once to compute the poses of objects
        mj.mj_step(m, d)

        # print(get_bodies_in_contact(d, m))

        # quit()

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
