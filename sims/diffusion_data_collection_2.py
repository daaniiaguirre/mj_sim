import csv
import datetime
import os
import sys
import time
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
from sims.base_sim import SimSync, sleep
from utils.mj import (
    ContactState,
    ObjType,
    get_contact_states,
    get_names,
    get_pose,
    load_keyframe,
    save_keyframe,
    set_pose,
)
from utils.sm import make_tf
from utils.specs import add_ns


class MjSim(BaseSim):
    def __init__(self):
        super().__init__()

        # self.obj_name = "le_box"
        self.obj_name = "han_eco_mod_6"

        self._model, self._data = self.init()

        self.threads = [self.spin]
        # self.tasks = [self.move_right, self.move_left, self.spin]

        self.mocap_left = Mocap(self.model, self.data, "mocap_left")
        self.mocap_right = Mocap(self.model, self.data, "mocap_right")

        self.rh56dftp_2l = InspireHand(
            self.model, self.data, type=InspireHand.Type.LEFT, name="RH56DFTP_2L"
        )
        self.rh56dftp_2r = InspireHand(
            self.model, self.data, type=InspireHand.Type.RIGHT, name="RH56DFTP_2R"
        )
        self.FAST = 5
        self.SLOW = 0.25

        self.step = 0.01  # 1 cm

        # TODO: Record data
        self.recorded_data = []  # obj 2D pos (e.g. x,y) + pusher 2D pos (e.g. x,y)
        self.timestep = 0

    def init(self):
        # Root path
        _MJ_SIM = Path(__file__).parent.parent

        # Scene path
        _XML_SCENE = Path(_MJ_SIM / "assets/props/string_scene.xml")

        scene = mj.MjSpec().from_file(str(_MJ_SIM / "assets/props/string_scene.xml"))

        string: mj.MjsBody = scene.body("string")

        string.pos = [0.4, 0.3, 1.2]
        # string.pos = [0.4, 0.6, 1.2]
        # string.pos = [0.6, 0.6, 1.2]
        rot = Rotation.from_euler("xyz", [0, 0, 0], degrees=False)
        # rot = Rotation.from_euler("xyz", [0, 0, np.pi], degrees=False)
        string.quat = rot.as_quat()

        # [0.00588826, -0.24076581, 0.88430518]
        def mk_mocap(
            spec: mj.MjSpec, name: str, pos: list, group: int = 2
        ) -> mj.MjSpec:
            mocap_right = spec.worldbody.add_body(name=name, mocap=True, pos=pos)
            mocap_right.add_geom(
                name=name,
                type=mj.mjtGeom.mjGEOM_BOX,
                contype=0,
                conaffinity=0,
                size=[0.05, 0.05, 0.05],
                group=group,
            )
            mocap_right.add_site(name=name)
            return spec

        scene = mk_mocap(
            scene, "mocap_right", pos=[0.00588826, -0.24076581, 0.88430518], group=4
        )
        scene = mk_mocap(
            scene, "mocap_left", pos=[0.00588826, 0.24076581, 0.88430518], group=4
        )

        humanoid_spawn = False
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

            han_eco_mod_6 = mj.MjSpec().from_file(
                str(_MJ_SIM / "assets/HARTING/le_box.xml")
            )
            han_eco_mod_6 = mj.MjSpec().from_file(
                str(_MJ_SIM / "assets/HARTING/han_eco_mod_6.xml")
            )
            # b_han_eco_mod_6: mj.MjsBody = han_eco_mod_6.body("han_eco_mod_6")
            # name="han_eco_mod_6", pos=[0.7, -0.4, 1.4]

            b_han_eco_mod_6: mj.MjsBody = han_eco_mod_6.body(self.obj_name)
            # b_han_eco_mod_6: mj.MjsBody = han_eco_mod_6.body("le_box")
            han_eco_mod_6_frame = scene.worldbody.add_frame(
                name=self.obj_name,
                pos=[0.5, -0.4, 1.4],
            )
            # han_eco_mod_6_frame = scene.worldbody.add_frame(
            #     name="le_box",
            #     pos=[0.5, -0.4, 1.4],
            # )

            # han_eco_mod_6_frame = scene.worldbody.add_frame(
            #     name="han_eco_mod_6",
            #     pos=[0.5, -0.4, 1.4],
            #     # name="han_eco_mod_6", pos=[0.7, -0.4, 1.4]
            # )
            b_han_eco_mod_6.add_freejoint()
            han_eco_mod_6_frame.attach_body(b_han_eco_mod_6)

        scene.worldbody.add_body(name="test", mocap=True).add_geom(
            name="test",
            size=[0.01, 0.01, 0.01],
        )

        width = 0.061
        length = 0.07752
        depth = 0.057

        f_han: mj.MjsBody = han_eco_mod_6_frame

        target_pose: sm.SE3 = sm.SE3.Trans(
            0.55828316, -0.4087142, 1.34976008
        ) @ sm.SE3.RPY(-0.52054314, -0.3402656, 0.13143808)

        # offset = sm.SE3.Rx(np.pi/8)
        # offset = sm.SE3.Ty(0.02)
        # offset = sm.SE3.Ty(0.02) @ sm.SE3.Rx(np.pi/8)

        # target_pose = target_pose @ offset

        if self.obj_name == "han_eco_mod_6":
            scene.worldbody.add_geom(
                name="target",
                type=mj.mjtGeom.mjGEOM_MESH,
                meshname="han_eco_mod_6",
                contype=0,
                conaffinity=0,
                rgba=[1, 0, 0, 0.3],
                pos=target_pose.t - np.array([0, 0.03, 0]),
                euler=target_pose.rpy("xyz"),
            )
        else:
            # target mesh
            scene.worldbody.add_geom(
                name="target",
                type=mj.mjtGeom.mjGEOM_BOX,
                size=[0.025, 0.05, 0.025],
                contype=0,
                conaffinity=0,
                rgba=[1, 0, 0, 0.3],
                pos=target_pose.t,
                euler=target_pose.rpy("xyz"),
                # euler=[0.05558604, -0.24368817, -0.5164441]
            )

        # scene.worldbody.add_body(name="corner_1", mocap=True).add_geom(
        #     name="corner_1",
        #     size=[0.01, 0.01, 0.01],
        #     pos=f_han.pos
        #     + np.array(
        #         [
        #             width / 2,
        #             length / 2,
        #             depth / 2,
        #         ]
        #     ),
        # )
        # scene.worldbody.add_body(name="corner_2", mocap=True).add_geom(
        #     name="corner_2",
        #     size=[0.01, 0.01, 0.01],
        #     pos=f_han.pos
        #     + np.array(
        #         [
        #             width / 2,
        #             length / 2,
        #             depth / 2,
        #         ]
        #     ),
        # )
        # scene.worldbody.add_body(name="corner_3", mocap=True).add_geom(
        #     name="corner_3", size=[0.01, 0.01, 0.01]
        # )
        # scene.worldbody.add_body(name="corner_4", mocap=True).add_geom(
        #     name="corner_4", size=[0.01, 0.01, 0.01]
        # )

        scene.worldbody.add_camera(
            name="look",
            pos=[1.237, -0.308, 1.343],
            xyaxes=[-0.057, 0.998, -0.000, 0.022, 0.001, 1.000],
        )

        keys = mj.MjSpec().from_file(str(_MJ_SIM / "keyframes/pivot"))

        key: mj.MjsKey = keys.keys[0]

        scene.add_key(
            name=key.name,
            qpos=key.qpos,
            qvel=key.qvel,
            ctrl=key.ctrl,
            mpos=key.mpos,
            mquat=key.mquat,
        )

        # Create model and data
        m = scene.compile()

        # print(scene.to_xml())
        # m = mj.MjModel.from_xml_string(scene.to_xml_string(), scene.get_assets())
        d = mj.MjData(m)

        mj.mj_resetDataKeyframe(m, d, 0)
        # Step once to compute poses
        mj.mj_step(m, d)
        mj.mj_step(m, d)
        # mj.mj_step(self.model, self.data)

        return m, d

    def open(self, hand: str = "rh") -> None:
        self.data.actuator(f"{hand}_FF").ctrl = 0
        self.data.actuator(f"{hand}_TH_radial").ctrl = 1.3
        self.data.actuator(f"{hand}_TH_clamp").ctrl = 0

    def close(self, hand: str = "rh") -> None:
        self.data.actuator(f"{hand}_FF").ctrl = 1.2
        self.data.actuator(f"{hand}_TH_radial").ctrl = 1.3
        self.data.actuator(f"{hand}_TH_clamp").ctrl = 0.4

    def get_T(self, pos: np.ndarray, hand: str = "rh") -> sm.SE3:
        T_w_m = (
            self.mocap_right.T_world_base
            if hand == "rh"
            else self.mocap_left.T_world_base
        )

        R_w_target = T_w_m.R
        t_target = pos

    def _pick_up_cable(self, ss: SimSync) -> None:
        # ---------------------------------------------------------------------------

        T_w_s = get_pose(self.model, self.data, "pinch_left", ObjType.SITE)
        new_pose = (
            T_w_s @ sm.SE3.Rx(-np.pi / 2) @ T_w_s.inv() @ self.mocap_left.T_world_base
            # T_w_s @ sm.SE3.Rx(np.pi / 6) @ T_w_s.inv() @ self.mocap_left.T_world_base
        )
        self.mocap_left.move_l(new_pose, ss, velocity=self.FAST)

        # Get current poses
        T_w_s = get_pose(
            self.model, self.data, "pinch_left", ObjType.SITE
        )  # Gripper site in world frame
        T_w_obj = get_pose(
            self.model, self.data, "string:B_5", ObjType.BODY
        )  # Object in world frame
        T_w_m = self.mocap_left.T_world_base  # Mocap in world frame

        # Calculate the offset between the site and mocap (in mocap frame)
        T_m_s = T_w_m.inv() @ T_w_s

        # Desired position: object position + small z offset (just above)
        desired_pos = T_w_obj.t + np.array([0, 0, 0.05])  # Adjust z-offset as needed

        sleep(0.1, ss, self.model)

        # Maintain current mocap orientation, just change position to put site above object
        new_mocap_pose = sm.SE3.Rt(R=T_w_m.R, t=desired_pos - (T_w_m.R @ T_m_s.t))

        # Move to the new position
        self.mocap_left.move_l(new_mocap_pose, ss, velocity=self.FAST)

        sleep(0.1, ss, self.model)
        self.mocap_left.move_l(
            sm.SE3.Tz(-0.05) @ self.mocap_left.T_world_base, ss, velocity=self.SLOW
        )

        sleep(0.1, ss, self.model)
        self.mocap_left.move_l(
            sm.SE3.Tx(-0.03) @ self.mocap_left.T_world_base,
            ss,
            velocity=self.SLOW,
        )

        self.close("lh")
        self.data.actuator("lh_FF").ctrl = 2.0
        self.data.actuator("lh_TH_clamp").ctrl = 0.5

        sleep(0.5, ss, self.model)
        # self.mocap_left.move_l(
        #     sm.SE3.Tz(0.02) @ self.mocap_left.T_world_base, ss, velocity=self.SLOW
        # )
        # sleep(0.1, ss, self.model)
        self.mocap_left.move_l(
            sm.SE3.Ty(-0.5) @ self.mocap_left.T_world_base, ss, velocity=self.SLOW
        )
        sleep(0.1, ss, self.model)
        self.mocap_left.move_l(
            sm.SE3.Tz(0.2) @ self.mocap_left.T_world_base, ss, velocity=self.SLOW
        )

    def _pick_up_han_eco_mod_6(self, ss: SimSync) -> None:
        GRASP_ANGLE = np.pi / 8

        T_w_s = get_pose(self.model, self.data, "pinch_right", ObjType.SITE)
        new_pose = (
            T_w_s @ sm.SE3.Rx(np.pi / 6) @ T_w_s.inv() @ self.mocap_right.T_world_base
        )
        self.mocap_right.move_l(new_pose, ss, velocity=self.FAST)

        # -----------
        new_pose = (
            T_w_s
            @ sm.SE3.Rz(-GRASP_ANGLE)
            @ T_w_s.inv()
            @ self.mocap_right.T_world_base
            # T_w_s @ sm.SE3.Rz(-np.pi / 6) @ T_w_s.inv() @ self.mocap_right.T_world_base
        )
        self.mocap_right.move_l(new_pose, ss, velocity=self.FAST)
        # -----------

        # Get current poses
        T_w_s = get_pose(
            self.model, self.data, "pinch_right", ObjType.SITE
        )  # Gripper site in world frame
        T_w_obj = get_pose(
            self.model,
            self.data,
            self.obj_name,
            ObjType.GEOM,
            # self.model, self.data, "le_box", ObjType.GEOM
        )  # Object in world frame
        # T_w_obj = get_pose(
        #     self.model, self.data, "han_eco_mod_6", ObjType.GEOM
        # )  # Object in world frame
        T_w_m = self.mocap_right.T_world_base  # Mocap in world frame

        # Calculate the offset between the site and mocap (in mocap frame)
        T_m_s = T_w_m.inv() @ T_w_s

        # Desired position: object position + small z offset (just above)
        desired_pos = T_w_obj.t + np.array([0, 0, 0.05])  # Adjust z-offset as needed

        sleep(0.1, ss, self.model)

        # Maintain current mocap orientation, just change position to put site above object
        new_mocap_pose = sm.SE3.Rt(R=T_w_m.R, t=desired_pos - (T_w_m.R @ T_m_s.t))

        # Move to the new position
        self.mocap_right.move_l(new_mocap_pose, ss, velocity=self.FAST)

        sleep(0.1, ss, self.model)
        self.mocap_right.move_l(
            sm.SE3.Tz(-0.025) @ self.mocap_right.T_world_base,
            # sm.SE3.Tz(-0.02) @ self.mocap_right.T_world_base,
            ss,
            velocity=self.SLOW,
        )
        sleep(0.1, ss, self.model)

        # self.close("rh")
        self.data.actuator("rh_FF").ctrl = 1
        # self.data.actuator("rh_FF").ctrl = 0.0
        self.data.actuator("rh_MF").ctrl = 0
        self.data.actuator("rh_RF").ctrl = 0
        self.data.actuator("rh_TH_clamp").ctrl = 0.45

        sleep(0.2, ss, self.model)
        self.mocap_right.move_l(
            sm.SE3.Tz(0.05) @ self.mocap_right.T_world_base, ss, velocity=self.SLOW
        )
        sleep(0.1, ss, self.model)

        # -----------
        new_pose = (
            T_w_s @ sm.SE3.Rz(GRASP_ANGLE) @ T_w_s.inv() @ self.mocap_right.T_world_base
            # T_w_s @ sm.SE3.Rz(-np.pi / 6) @ T_w_s.inv() @ self.mocap_right.T_world_base
        )
        self.mocap_right.move_l(new_pose, ss, velocity=self.SLOW)
        # -----------

    def move_left(self, ss: SimSync) -> None:
        self.open("lh")

        # move to init
        self.mocap_left.move_l(
            sm.SE3.Tz(0.4) @ self.mocap_left.T_world_base @ sm.SE3.Ry(-np.pi / 2),
            ss,
            velocity=self.FAST,
        )
        self.mocap_left.move_l(
            self.mocap_left.T_world_base @ sm.SE3.Tz(-0.3) @ sm.SE3.Rz(-np.pi / 2),
            ss,
            velocity=self.FAST,
        )

        sleep(0.1, ss, self.model)

        self.mocap_left.move_l(
            sm.SE3.Tx(0.2) @ self.mocap_left.T_world_base,
            ss,
            velocity=self.FAST,
        )
        T_w_s = get_pose(self.model, self.data, "ff_tcp", ObjType.SITE)
        new_pose = (
            T_w_s @ sm.SE3.Ry(-np.pi / 2) @ T_w_s.inv() @ self.mocap_left.T_world_base
        )
        self.mocap_left.move_l(new_pose, ss, velocity=self.FAST)

        self.data.actuator("lh_MF").ctrl = 3.14
        self.data.actuator("lh_RF").ctrl = 3.14
        self.data.actuator("lh_LF").ctrl = 3.14

        self.mocap_left.move_l(
            sm.SE3.Ty(-0.5) @ sm.SE3.Tx(-0.2) @ self.mocap_left.T_world_base,
            ss,
            velocity=self.FAST,
        )

        # self._pick_up_cable(ss)

        while True:
            ss.step()

    def move_right(self, ss: SimSync) -> None:
        # pre_pinch = [1.57, 0, 0, 0, 1.57, 0]
        # self.rh56dftp_2r.set_ctrl(pre_pinch)
        # input()

        self.open("rh")

        # move to init
        self.mocap_right.move_l(
            sm.SE3.Tz(0.4) @ self.mocap_right.T_world_base @ sm.SE3.Ry(-np.pi / 2),
            ss,
            velocity=self.FAST,
        )
        self.mocap_right.move_l(
            self.mocap_right.T_world_base @ sm.SE3.Tz(-0.3) @ sm.SE3.Rz(np.pi / 2),
            ss,
            velocity=self.FAST,
        )

        self._pick_up_han_eco_mod_6(ss)

        self.mocap_right.move_l(
            sm.SE3.Tz(0.2) @ self.mocap_right.T_world_base,
            ss,
            velocity=self.SLOW,
        )

        while True:
            ss.step()

    def spin(self, ss: SimSync) -> None:
        self.data.actuator("rh_FF").ctrl = 0
        # self.data.actuator("rh_FF").ctrl = 0.0
        self.data.actuator("rh_MF").ctrl = 1
        self.data.actuator("rh_RF").ctrl = 0
        self.data.actuator("rh_TH_clamp").ctrl = 0.5  # 0.45
        print(get_names(self.model, ObjType.GEOM))

        while True:
            # b, css = get_contact_states(self.data, self.model, ["le_box_1","le_box_2","le_box_3","le_box_4"])
            # if b:
            #     print(css[0].w_wrench)
            ss.step()
            # input()

    def get_obs(self):
        pusher_pose = get_pose(
            model=self.model, data=self.data, identifier="ff_tcp", obj_type=ObjType.SITE
        )
        obj_pose = get_pose(
            model=self.model,
            data=self.data,
            identifier=self.obj_name,
            obj_type=ObjType.GEOM,
        )
        # obj_pose = get_pose(model=self.model, data=self.data, identifier=self.obj_name,obj_type=ObjType.SITE)
        # obj_pose = get_pose(model=self.model, data=self.data, identifier="le_box",obj_type=ObjType.SITE)

        # pusher_pose = np.concatenate((np.array(pusher_pose.t[1:]), np.array(pusher_pose.rpy())))
        pusher_pose = np.array(pusher_pose.t[1:])
        obj_pose = np.concatenate(
            (np.array(obj_pose.t[1:]), np.array(obj_pose.rpy()))
        )  # 2 (y, z), 3 (r,p,y)
        print("pusher_pose (y,z): ", pusher_pose)
        print("obj_pose 2 (y, z), 3 (r,p,y): ", obj_pose)

        return obj_pose, pusher_pose

    @property
    def data(self) -> mj.MjData:
        return self._data

    @property
    def model(self) -> mj.MjModel:
        return self._model

    def keyboard_callback(self, key: int):
        # if key is glfw.KEY_SPACE:
        #     print("You pressed space...")
        #     save_keyframe(
        #         self.model, self.data, "pivot", f"keyframes/{Path(__file__).stem}.xml"
        #     )

        if key is glfw.KEY_COMMA:
            T = get_pose(self.model, self.data, self.obj_name, ObjType.BODY)
            # T = get_pose(self.model, self.data, "le_box", ObjType.BODY)
            print(T.t, T.rpy(order="zyx"))
            return
            pass

        if key is glfw.KEY_SPACE:
            print("Saving recorded data")
            # print("data: ", self.recorded_data, type(self.recorded_data))

            # TODO: ensure folder structure is correct, make folders
            # Ensure "data" folder otherwise create
            # Ensure "train" folder otherwise create
            # Ensure "eval" folder otherwise create
            for directory in [
                "data",
                "data/train",
                "data/val",
            ]:  # I guess this isn't necessary
                if not os.path.exists(directory):
                    os.makedirs(directory)

            # Create new recordings folder
            time_stamp = time.strftime("%Y-%m-%d-%H-%M-%S")

            split_folder = input("train/val folder: ")
            folder_name = f"data/{split_folder}/recording-traj-" + time_stamp
            # folder_name = "data/val/recording-traj-"+ time_stamp
            # create folder if it doesn't exist
            if not os.path.exists(folder_name):
                os.makedirs(folder_name)
            if not os.path.exists(folder_name + "/images"):
                os.makedirs(folder_name + "/images")

            filename = folder_name + "/" + "recordings.csv"

            # TODO: Save recording with correct name
            # save array into csv file
            with open(filename, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    ["image_filename", "step", "current_state", "action", "action_dt"]
                )

                for data_line in self.recorded_data:
                    writer.writerow(data_line)

        # TODO: Add recording
        action = [0, 0]  # y-axis, z-axis
        # pusher_pose = get_pose(model=self.model, data=self.data, identifier="ff_tcp", obj_type=ObjType.SITE)
        # obj_pose = get_pose(model=self.model, data=self.data, identifier="le_box",obj_type=ObjType.SITE)
        # img_file_name = "no_img"

        # # pusher_pose = np.concatenate((np.array(pusher_pose.t[1:]), np.array(pusher_pose.rpy())))
        # pusher_pose = np.array(pusher_pose.t[1:])
        # obj_pose = np.concatenate((np.array(obj_pose.t[1:]), np.array(obj_pose.rpy()))) # 2 (y, z), 3 (r,p,y)
        # print("pusher_pose (y,z): ", pusher_pose)
        # print("obj_pose 2 (y, z), 3 (r,p,y): ", obj_pose)

        obj_pose, pusher_pose = self.get_obs()

        if key == glfw.KEY_PERIOD:
            # idel key
            action = [0, 0]
        if key == glfw.KEY_UP:
            print("↑")
            set_pose(
                self.model,
                self.data,
                "mocap_left",
                ObjType.BODY,
                sm.SE3.Tz(self.step) @ self.mocap_left.T_world_base,
            )
            action[1] = self.step
        if key == glfw.KEY_DOWN:
            print("↓")
            set_pose(
                self.model,
                self.data,
                "mocap_left",
                ObjType.BODY,
                sm.SE3.Tz(-self.step) @ self.mocap_left.T_world_base,
            )
            action[1] = -self.step
        if key == glfw.KEY_LEFT:
            print("←")
            set_pose(
                self.model,
                self.data,
                "mocap_left",
                ObjType.BODY,
                sm.SE3.Ty(-self.step) @ self.mocap_left.T_world_base,
            )
            action[0] = -self.step
        if key == glfw.KEY_RIGHT:
            print("→")
            set_pose(
                self.model,
                self.data,
                "mocap_left",
                ObjType.BODY,
                sm.SE3.Ty(self.step) @ self.mocap_left.T_world_base,
            )
            action[0] = self.step

        # Convert array to string to fit any n-dim array into one cell in csv
        current_state = np.concatenate(
            (obj_pose, pusher_pose)
        )  # 2 (y, z), 3 (r,p,y) + 2 (y, z)
        current_state = "[{:s}]".format(
            ", ".join(["{:.2f}".format(x) for x in current_state])
        )

        # Convert array to string to fit any n-dim array into one cell in csv
        action_dt = np.array(action)
        action_dt = "[{:s}]".format(", ".join(["{:.2f}".format(x) for x in action_dt]))

        action = np.array(action) + pusher_pose
        action = "[{:s}]".format(", ".join(["{:.2f}".format(x) for x in action]))

        img_file_name = "no_img"

        # Collecting all data for one data line in the csv file
        # "image_filename", "step", "current_state", "action", "action_dt"
        data_entry = [img_file_name, self.timestep, current_state, action, action_dt]
        print("data_entry: ", data_entry)
        self.recorded_data.append(data_entry)

        # Increment timestep, not really used in our case
        self.timestep += 1

        if key is glfw.KEY_PERIOD:
            pass
        # <key
        #   time="5.204"
        #   qpos="0.902954 -0.0273373 0.423461 0.0678843 0.990091 0.0029639 0.140344 0.00381315 0.998938 0.0136621 0.0190722 -0.0396552 0.98842 0.144514 -0.0122882 -0.0446113 0.998327 -0.00781557 -0.0405796 0.040432 0.999316 -0.00498428 -0.0316373 0.0184928 0.999487 -0.00318894 -0.0305933 0.00888496 0.999387 -0.00210696 -0.0345276 0.00531907 0.999123 -0.00148051 -0.0416018 0.00461075 0.998714 -0.00111164 -0.0504174 0.00512332 0.998209 -0.000856473 -0.0595165 0.00595452 0.997727 -0.000629577 -0.0670664 0.00652088 0.997476 -0.000410641 -0.0707239 0.00635622 0.997699 -0.000242394 -0.0676145 0.00502055 0.998524 -0.000208969 -0.0542655 0.00204668 0.999659 -0.000429708 -0.0260419 -0.00164786 0.999998 -0.000634776 -0.000125949 -0.00213295 0.999999 -0.00058491 0.000107047 0.00120251 0.999995 -0.00032734 0.000351893 0.00300084 0.999997 -0.000121542 0.000266404 0.00228315 1 -5.44952e-05 9.99557e-05 0.000856756 1 -3.57012e-05 9.28314e-05 0.000797881 0.999999 -1.87223e-05 0.000131321 0.00112936 0.999999 -1.52742e-05 0.000155631 0.00133874 0.999999 -1.39891e-05 0.000166151 0.0014298 0.999999 -6.99869e-06 0.000164171 0.00141303 0.999999 3.54639e-06 0.000158232 0.00136165 0.999999 1.29375e-05 0.00015141 0.00130205 0.999999 2.48475e-05 0.000133003 0.00114102 0.999999 2.55036e-05 0.000140237 0.00119976 0.999999 1.9558e-05 0.00012411 0.00105563 1 2.27238e-05 8.15713e-05 0.000681753 1 1.64681e-05 7.94822e-05 0.000653303 1 6.64666e-06 8.19235e-05 0.000659662 1 6.59461e-06 7.48868e-05 0.000581287 1 6.70308e-06 3.89083e-05 0.000249097 1 4.16459e-06 3.19316e-05 0.00016494 1 1.0104e-06 -1.50746e-05 1.14363e-05 0.436779 -0.471935 1.50278 0.543706 -0.306704 -0.420727 0.658259 1.29753 0.448137 -0.0258646 -0.0152963 0.0211453 0.978641 -0.00103851 1.00084 -0.0055294 1.00466 0.000790324 -0.000791384 0.305352 -0.273894 1.24515 0.719736 -0.0117887 -0.694037 -0.0123889 1.30009 -0.00116067 0.000246493 0.000881277 1.86142e-05 1.47212e-05 1.60273 1.53726 1.57819 1.56184 1.58332 1.55671 0.555658 -0.418604 1.3652 0.972034 -0.182653 -0.12351 0.0808306"
        #   qvel="-0.00202101 0.0368955 -0.0173452 -0.00199866 -0.0215163 -0.00183139 -0.000870736 -0.0212328 0.0151152 0.000228175 -0.00570398 0.01824 0.000496526 0.00321229 -0.00100609 0.000358829 0.00477716 -0.00490565 0.000157653 0.00415514 -0.00446448 -1.03626e-05 0.00303667 -0.0028847 -0.00010324 0.00185227 -0.00131003 -0.000104693 0.000538155 -6.01331e-05 -1.9756e-05 -0.001007 0.00081805 0.000122771 -0.00264944 0.00131445 0.000269006 -0.00387078 0.0013652 0.000345936 -0.00369316 0.000821287 0.000282508 -0.000574281 -0.000578465 7.3477e-05 0.00826648 -0.000990584 5.58994e-05 -6.37085e-05 7.79932e-06 3.9181e-05 2.52857e-05 -2.79431e-06 2.55111e-05 2.90192e-05 -3.42091e-06 1.53841e-05 2.22326e-05 -2.6759e-06 7.84779e-06 8.37095e-06 -9.52791e-07 1.61635e-06 7.79361e-06 -8.65873e-07 -3.57134e-06 1.10994e-05 -1.25761e-06 -7.66485e-06 1.30977e-05 -1.49282e-06 -1.06959e-05 1.39896e-05 -1.60156e-06 -1.27516e-05 1.37834e-05 -1.5828e-06 -1.39542e-05 1.3249e-05 -1.53082e-06 -1.44153e-05 1.26387e-05 -1.4806e-06 -1.42332e-05 1.10248e-05 -1.29565e-06 -1.35303e-05 1.15745e-05 -1.38839e-06 -1.22924e-05 1.01577e-05 -1.2445e-06 -1.06558e-05 6.52358e-06 -8.00192e-07 -8.8831e-06 6.2571e-06 -7.64579e-07 -7.03747e-06 6.30289e-06 -7.6375e-07 -5.19442e-06 5.56725e-06 -6.82805e-07 -3.47073e-06 2.36452e-06 -2.69524e-07 -2.03521e-06 1.60145e-06 -1.83313e-07 -8.81688e-07 5.45704e-08 3.58089e-08 1.66571e-07 -2.9868e-07 1.99999e-07 2.51654e-06 -2.6001e-06 3.48654e-05 -0.00117072 3.04271e-05 0.000221456 -9.18752e-06 0.000146831 -0.000288389 0.000114558 -7.06626e-05 -2.47618e-05 1.09855e-05 0.000129181 -0.000129176 -6.22456e-10 1.29193e-09 1.28048e-09 -5.23016e-09 5.72627e-09 -1.63279e-08 6.16254e-12 -2.43958e-07 2.27706e-07 1.62518e-08 1.59289e-07 -1.59289e-07 -5.50831e-09 5.52609e-09 -1.66967e-08 1.66965e-08 -3.28742e-07 1.53475e-08 -4.56434e-06 3.92348e-05 8.62082e-06 -0.000325965 0.000646585 -0.000936731"
        #   ctrl="1 1 1 0 1.3 0.45 0 3.14 3.14 3.14 1.3 0"
        #   mpos="0.436777 -0.471935 1.50278 0.305352 -0.273892 1.24515 0 0 0"
        #   mquat="0.543484 -0.307009 -0.421299 0.657935 0.719441 -0.0118817 -0.694343 -0.0123114 1 0 0 0"
        # />


# <camera pos="1.237 -0.308 1.343" xyaxes="-0.057 0.998 -0.000 0.022 0.001 1.000"/>


if __name__ == "__main__":
    sim = MjSim()
    sim.run()
