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

        self.threads = [self.spin]

        print(self.data.joint(0))

    def init(self):
        # root
        _HERE = Path(__file__).parent.parent
        # scene path
        _XML_SCENE = Path(_HERE / "scenes/empty.xml")
        scene = mjcf.from_path(_XML_SCENE)

        prop = scene.worldbody.add("body", name="prop", pos="0 0 0.1")
        prop.add("geom", type="box", size="0.02 0.02 0.02")
        prop.add("freejoint")

        mocap_body = scene.worldbody.add(
            "body", name="mocap", mocap="true", pos="0 0 1"
        )
        mocap_body.add(
            "geom",
            name="mocap",
            type="box",
            size="0.05 0.05 0.05",
            contype="0",
            conaffinity="0",
        )

        left = False

        if left:
            neura = mjcf.from_path(
                _HERE / "assets/4ne1_g-10000_primitiv-kinematic_rev.C/RH56DFTP_2L.xml"
            )
            neura_root = scene.attach(neura)
            neura_root.add("freejoint")
            neura_root.pos = [0, 0, 1]
            # Add weld constraints
            scene.equality.add(
                "weld",
                name="weld_right_mocap",
                body1="mocap",
                body2=f"{neura.model}/link_left_wrist_x",
                solref="0.00001 1",
                # solref="0.00000001 1",
            )
        else:
            neura = mjcf.from_path(
                _HERE / "assets/4ne1_g-10000_primitiv-kinematic_rev.C/RH56DFTP_2R.xml"
            )
            # scene.attach(neura_right)
            neura_root = scene.attach(neura)
            neura_root.add("freejoint")
            neura_root.pos = [0, 0, 1]
            scene.equality.add(
                "weld",
                name="weld_right_mocap",
                body1="mocap",
                body2=f"{neura.model}/link_right_wrist_x",
                solref="0.00001 1",
                # solref="0.00000001 1",
            )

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
