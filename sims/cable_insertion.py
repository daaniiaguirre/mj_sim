from pathlib import Path

import glfw
import mujoco as mj
from dm_control import mjcf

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

        self.tasks = [self.spin]

    def init(self):
        # root
        _MJ_SIM = Path(__file__).parent.parent

        _XML_SCENE = Path(_MJ_SIM / "scenes/empty.xml")

        scene = mj.MjSpec().from_file(str(_XML_SCENE))

        han_eco_mod_6 = mj.MjSpec().from_file(
            (_MJ_SIM / "assets/HARTING/han_eco_mod_6.xml").as_posix()
        )

        han_eco_mod_6_frame = scene.worldbody.add_frame(
            name="han_eco_mod_6", pos=[0, 0, 0.1]
        )
        b = han_eco_mod_6.body("han_mod_6")

        # han_eco_mod_6_frame.attach_body(b, "", "")

        # quit()

        scene = mjcf.from_path(_XML_SCENE)

        _right = mjcf.from_path(
            "assets/4ne1_g-10000_primitiv-kinematic_rev.C/RH56DFTP_2R.xml"
        )
        right = scene.attach(_right)
        right.add("freejoint")
        right.pos = [0, -0.1, 1]

        _left = mjcf.from_path(
            "assets/4ne1_g-10000_primitiv-kinematic_rev.C/RH56DFTP_2L.xml"
        )
        left = scene.attach(_left)
        left.add("freejoint")
        left.pos = [0, 0.1, 1]

        m_right = scene.worldbody.add(
            "body",
            name="m_right",
            pos=right.pos,
            mocap="true",
        ).add("geom", type="box", size="0.01 0.01 0.01", contype="0", conaffinity="0")

        m_left = scene.worldbody.add(
            "body",
            name="m_left",
            pos=left.pos,
            # pos="0 0.1 0.1",
            mocap="true",
        ).add("geom", type="box", size="0.01 0.01 0.01", contype="0", conaffinity="0")

        scene.equality.add(
            "weld",
            name="w_right",
            body1="m_right",
            body2=f"{_right.model}/link_right_wrist_x",
            solref="0.00001 1",
            # solref="0.00000001 1",
        )

        scene.equality.add(
            "weld",
            name="w_left",
            body1="m_left",
            body2=f"{_left.model}/link_left_wrist_x",
            solref="0.00001 1",
            # solref="0.00000001 1",
        )

        # load in han eco mod
        _HEM_PATH = _MJ_SIM / "assets/HARTING/han_eco_mod_6.xml"
        _hem = mjcf.from_path(_HEM_PATH)
        hem = scene.attach(_hem)
        hem.add("freejoint")

        m = mj.MjModel.from_xml_string(scene.to_xml_string(), scene.get_assets())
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
