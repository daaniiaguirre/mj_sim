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
        _MJ_SIM = Path(__file__).parent.parent
        # scene path
        _XML_SCENE = Path(
            _MJ_SIM
            / "assets/neura_3/humanoid_models-devel-neura_4ne1_g3_V1/neura_4ne1_g3_V1/scene_debug.xml"
        )
        scene = mjcf.from_path(_XML_SCENE)

        right_hand = mj.MjSpec().from_file(
            str(
                _MJ_SIM
                / "assets/4ne1_g-10000_primitiv-kinematic_rev.C/RH56DFTP/RH56DFTP_2R_new.xml"
            )
        )
        left_hand = mj.MjSpec().from_file(
            str(
                _MJ_SIM
                / "assets/4ne1_g-10000_primitiv-kinematic_rev.C/RH56DFTP/RH56DFTP_2L_new.xml"
            )
        )

        # prop = scene.worldbody.add("body", name="prop", pos="0 0 0.13")
        # prop.add("freejoint")
        # prop.add("geom", name="prop", type="sphere", size="0.1")

        m = mj.MjModel.from_xml_string(scene.to_xml_string(), scene.get_assets())
        d = mj.MjData(m)

        # step once to compute the poses of objects
        mj.mj_step(m, d)

        return m, d

    def spin(self, ss: SimSync):
        while True:
            ss.step()
            # <contact>
            #       <exclude body1='RH56DFTP_2L' body2='left_thumb_1' />
            bic = get_bodies_in_contact(self.data, self.model)
            for b1, b2 in bic:
                print(f"<exclude body1='{b1}' body2='{b2}' />")
            quit()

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
