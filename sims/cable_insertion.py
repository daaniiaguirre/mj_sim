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

        self.threads = [self.spin]

    def init(self):
        # root
        _MJ_SIM = Path(__file__).parent.parent

        _XML_SCENE = Path(_MJ_SIM / "scenes/empty.xml")

        scene = mj.MjSpec().from_file(str(_XML_SCENE))

        han_eco_mod_6 = mj.MjSpec().from_file(
            (_MJ_SIM / "assets/HARTING/han_eco_mod_6.xml").as_posix()
        )

        rh56dftp_2l = mj.MjSpec().from_file(
            (
                _MJ_SIM
                / "assets/4ne1_g-10000_primitiv-kinematic_rev.C/RH56DFTP/RH56DFTP_2L_new.xml"
            ).as_posix()
        )
        rh56dftp_2l_frame = scene.worldbody.add_frame(
            name="rh56dftp_2l", pos=[0, -0.1, 1]
        )
        rh56dftp_2l = rh56dftp_2l.body("RH56DFTP_2L")
        rh56dftp_2l.add_freejoint()
        rh56dftp_2l_frame.attach_body(rh56dftp_2l)

        rh56dftp_2r = mj.MjSpec().from_file(
            (
                _MJ_SIM
                / "assets/4ne1_g-10000_primitiv-kinematic_rev.C/RH56DFTP/RH56DFTP_2R_new.xml"
            ).as_posix()
        )
        rh56dftp_2r_frame = scene.worldbody.add_frame(
            name="rh56dftp_2r", pos=[0, 0.1, 1]
        )
        rh56dftp_2r = rh56dftp_2r.body("RH56DFTP_2R")
        # rh56dftp_2r_frame.attach_body(rh56dftp_2r)

        han_eco_mod_6_frame = scene.worldbody.add_frame(
            name="han_eco_mod_6", pos=[0, 0, 0.1]
        )

        han_eco_mod_6 = han_eco_mod_6.body("han_eco_mod_6")
        han_eco_mod_6_frame.attach_body(han_eco_mod_6)

        scene.worldbody.add_body(name="left_mocap", mocap=True).add_geom(
            name="left_mocap", type=mj.mjtGeom.mjGEOM_BOX, size=[0.01, 0.01, 0.01]
        )
        scene.add_equality(
            name="left_mocap",
            type=mj.mjtEq.mjEQ_WELD,
            # type=mj.mjtEq.mjEQ_WELD,
            name1="RH56DFTP_2L",
            name2="left_mocap",
            objtype=mj.mjtObj.mjOBJ_BODY,
        )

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
