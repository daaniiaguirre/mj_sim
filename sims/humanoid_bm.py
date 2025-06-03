import datetime
import sys
from pathlib import Path
from pprint import pprint
from typing import List, Tuple

import cv2
import glfw
import mujoco as mj
import numpy as np
import spatialmath as sm
from dm_control import mjcf
from scipy.spatial.transform import Rotation

from robots import ShadowHand
from robots.inspire_hand import InspireHand
from robots.mocap import Mocap
from sensors.camera.camera import Camera
from sims import BaseSim
from sims.base_sim import SimSync
from utils.mj import (
    ContactState,
    ObjType,
    get_contact_states,
    get_names,
    get_pose,
    set_pose,
)
from utils.sm import make_tf
from utils.specs import add_ns


class MjSim(BaseSim):
    def __init__(self):
        super().__init__()

        self._model, self._data = self.init()

        self.tasks = [self.move]

        self.mocap_left = Mocap(self.model, self.data, "mocap_left")
        self.mocap_right = Mocap(self.model, self.data, "mocap_right")

        self.rh56dftp_2l = InspireHand(
            self.model, self.data, type=InspireHand.Type.LEFT, name="RH56DFTP_2L"
        )
        self.rh56dftp_2r = InspireHand(
            self.model, self.data, type=InspireHand.Type.RIGHT, name="RH56DFTP_2R"
        )

    def init(self):
        # Root path
        _MJ_SIM = Path(__file__).parent.parent

        # Scene path
        _XML_SCENE = Path(_MJ_SIM / "assets/props/string_scene.xml")

        scene = mj.MjSpec().from_file(str(_MJ_SIM / "assets/props/string_scene.xml"))

        string: mj.MjsBody = scene.body("string")

        string.pos = [0.6, 0.6, 1.2]
        rot = Rotation.from_euler("xyz", [0, 0, 0], degrees=False)
        # rot = Rotation.from_euler("xyz", [0, 0, np.pi], degrees=False)
        string.quat = rot.as_quat()

        # [0.00588826, -0.24076581, 0.88430518]
        def mk_mocap(spec: mj.MjSpec, name: str, pos: list) -> mj.MjSpec:
            mocap_right = spec.worldbody.add_body(
                name=name,
                mocap=True,
                pos=pos,
            )
            mocap_right.add_geom(
                name=name,
                type=mj.mjtGeom.mjGEOM_BOX,
                contype=0,
                conaffinity=0,
                size=[0.05, 0.05, 0.05],
            )
            mocap_right.add_site(name=name)
            return spec

        scene = mk_mocap(
            scene, "mocap_right", pos=[0.00588826, -0.24076581, 0.88430518]
        )
        scene = mk_mocap(scene, "mocap_left", pos=[0.00588826, 0.24076581, 0.88430518])

        humanoid_spawn = True
        hands_spawn = True
        table_spawn = True
        han_eco_mod_6_spawn = True

        if hands_spawn:
            right = mj.MjSpec().from_file(
                str(
                    _MJ_SIM
                    / "assets/4ne1_g-10000_primitiv-kinematic_rev.C/RH56DFTP/RH56DFTP_2R_new.xml"
                )
            )
            left = mj.MjSpec().from_file(
                str(
                    _MJ_SIM
                    / "assets/4ne1_g-10000_primitiv-kinematic_rev.C/RH56DFTP/RH56DFTP_2L_new.xml"
                )
            )

            # add_ns(right)
            # add_ns(left)

            b_right = right.body("RH56DFTP_2R")
            # b_right.pos = [0.00588826, -0.24076581, 0.88430518]

            b_left = left.body("RH56DFTP_2L")
            # b_left = left.body("link_left_wrist_x")
            # b_left.pos = [0.00588826, 0.24076581, 0.88430518]

            b_right.add_freejoint()
            b_left.add_freejoint()

            right_frame = scene.worldbody.add_frame(
                name="right_hand", pos=[0.00588826, -0.24076581, 0.88430518]
            )
            left_frame = scene.worldbody.add_frame(
                name="left_hand", pos=[0.00588826, 0.24076581, 0.88430518]
            )

            right_frame.attach_body(b_right)
            left_frame.attach_body(b_left)

            scene.add_equality(
                name="weld_left_hand",
                type=mj.mjtEq.mjEQ_WELD,
                objtype=mj.mjtObj.mjOBJ_BODY,
                name1="mocap_left",
                name2="RH56DFTP_2L",
                # name2=f"{left.modelname}/link_left_wrist_x",
                data=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                solref=[0.0000001, 1],
            )
            scene.add_equality(
                name="weld_right_hand",
                type=mj.mjtEq.mjEQ_WELD,
                objtype=mj.mjtObj.mjOBJ_BODY,
                name1="mocap_right",
                name2="RH56DFTP_2R",
                data=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                solref=[0.0000001, 1],
            )

        if humanoid_spawn:
            # humanoid no hands
            humanoid = mjcf.from_path(_MJ_SIM / "assets/neura/humanoid_no_hands.xml")

            humanoid = mj.MjSpec().from_file(
                str(_MJ_SIM / "assets/neura/humanoid_no_hands.xml")
            )

            humanoid_frame = scene.worldbody.add_frame(name="humanoid")

            b_humanoid = humanoid.body("link_pelvis")

            humanoid_frame.attach_body(b_humanoid)

            scene.add_equality(
                name="weld_left_wrist",
                type=mj.mjtEq.mjEQ_WELD,
                objtype=mj.mjtObj.mjOBJ_BODY,
                name1="mocap_left",
                # name2="link_left_wrist_x",
                name2="link_left_wrist_x",
                data=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                solref=[0.0000001, 1],
            )
            scene.add_equality(
                name="weld_right_wrist",
                type=mj.mjtEq.mjEQ_WELD,
                objtype=mj.mjtObj.mjOBJ_BODY,
                name1="mocap_right",
                name2="link_right_wrist_x",
                data=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                solref=[0.0000001, 1],
            )

        if table_spawn:
            table = scene.worldbody.add_body(name="table", pos=[0.8, 0, 0.5])
            table.add_geom(
                name="table",
                type=mj.mjtGeom.mjGEOM_BOX,
                size=[0.5, 1, 0.5],
                solref=[0.000001, 1],
            )

        if han_eco_mod_6_spawn:
            han_eco_mod_6 = mj.MjSpec().from_file(
                str(_MJ_SIM / "assets/HARTING/han_eco_mod_6.xml")
            )
            b_han_eco_mod_6: mj.MjsBody = han_eco_mod_6.body("han_eco_mod_6")
            han_eco_mod_6_frame = scene.worldbody.add_frame(
                name="han_eco_mod_6", pos=[0.7, -0.4, 1.4]
            )
            b_han_eco_mod_6.add_freejoint()
            han_eco_mod_6_frame.attach_body(b_han_eco_mod_6)

        # print([a.name for a in left.actuators])

        # Create model and data
        m = scene.compile()

        # print(scene.to_xml())
        # m = mj.MjModel.from_xml_string(scene.to_xml_string(), scene.get_assets())
        d = mj.MjData(m)

        # Step once to compute poses
        mj.mj_step(m, d)

        return m, d

    def move(self, ss: SimSync) -> None:
        # pre_pinch = [1.57, 0, 0, 0, 1.57, 0]
        # self.rh56dftp_2r.set_ctrl(pre_pinch)
        FAST = 5
        SLOW = 0.25

        # move to init
        self.mocap_right.move_l(
            sm.SE3.Tz(0.4) @ self.mocap_right.T_world_base @ sm.SE3.Ry(-np.pi / 2),
            ss,
            velocity=FAST,
        )
        self.mocap_right.move_l(
            self.mocap_right.T_world_base @ sm.SE3.Tz(-0.3) @ sm.SE3.Rz(np.pi / 2),
            ss,
            velocity=FAST,
        )

        # move
        # get pose of object
        T_w_obj = get_pose(self.model, self.data, "han_eco_mod_6", ObjType.BODY)
        T_w_s = get_pose(self.model, self.data, "pinch", ObjType.SITE)
        T_w_m = self.mocap_right.T_world_base
        T_mocap_site = T_w_m.inv() @ T_w_s

        T_mocap_tcp = T_w_m.inv() @ T_w_s

        # T_w_obj @ T_mocap_tcp

        T = T_w_obj @ T_mocap_tcp.inv()

        self.mocap_right.move_l(make_tf(pos=T.t, ori=T_w_m.R), ss)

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

        if key is glfw.KEY_PERIOD:
            pass


if __name__ == "__main__":
    sim = MjSim()
    sim.run()
