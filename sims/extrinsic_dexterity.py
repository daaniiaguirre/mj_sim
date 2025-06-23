import csv
import datetime
import os
import sys
import time
from collections import deque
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
from spatialmath.base import r2q

from diffusion_policy.agent import diffusion_agent
from diffusion_policy.config_manager import get_config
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

        self._model, self._data = self.init_mjcf()
        # self._model, self._data = self.init()
        self.threads = [self.spin]  #
        # self.tasks = [self.move_right, self.move_left, self.spin]

        self.rh56dftp_2l = InspireHand(
            self.model, self.data, type=InspireHand.Type.LEFT, name="RH56DFTP_2L"
        )
        self.rh56dftp_2r = InspireHand(
            self.model, self.data, type=InspireHand.Type.RIGHT, name="RH56DFTP_2R"
        )
        self.FAST = 5
        self.SLOW = 0.25

    def init_mjcf(self):
        _MJ_SIM = Path(__file__).parent.parent
        _XML_SCENE = Path(_MJ_SIM / "assets/props/string_scene.xml")

        scene = mjcf.from_path(_XML_SCENE)

        hands_spawn = True
        table_spawn = True

        if hands_spawn:
            right = mjcf.from_path(
                str(
                    _MJ_SIM
                    / "assets/4ne1_g-10000_primitiv-kinematic_rev.C/RH56DFTP/RH56DFTP_2R_new.xml"
                )
            )
            left = mjcf.from_path(
                str(
                    _MJ_SIM
                    / "assets/4ne1_g-10000_primitiv-kinematic_rev.C/RH56DFTP/RH56DFTP_2L_new.xml"
                )
            )

            def add_cartesian(
                model,
                pos: list = [0, 0, 0],
                rpy: list = [0, 0, 0],
                pos_range: str = "-1 1",
                rot_range: str = "-3.1415 3.1415",
            ):
                b = model.worldbody.find("body", model.model)

                b.gravcomp = 1

                b.add("joint", name="x", axis="1 0 0", range=pos_range, type="slide")
                model.actuator.add(
                    "position",
                    name="x",
                    joint="x",
                    ctrlrange=pos_range,
                    kp="1000",
                    kv="100",
                )
                b.add("joint", name="y", axis="0 1 0", range=pos_range, type="slide")
                model.actuator.add(
                    "position",
                    name="y",
                    joint="y",
                    ctrlrange=pos_range,
                    kp="1000",
                    kv="100",
                )
                b.add("joint", name="z", axis="0 0 1", range=pos_range, type="slide")
                model.actuator.add(
                    "position",
                    name="z",
                    joint="z",
                    ctrlrange=pos_range,
                    kp="1000",
                    kv="100",
                )

                b.add(
                    "joint",
                    name="rx",
                    axis="1 0 0",
                    range=rot_range,
                    type="hinge",
                )
                model.actuator.add(
                    "position",
                    name="rx",
                    joint="rx",
                    ctrlrange=rot_range,
                    kp="1000",
                    kv="100",
                )
                b.add(
                    "joint",
                    name="ry",
                    axis="0 1 0",
                    range=rot_range,
                    type="hinge",
                )
                model.actuator.add(
                    "position",
                    name="ry",
                    joint="ry",
                    ctrlrange=rot_range,
                    kp="1000",
                    kv="100",
                )
                b.add(
                    "joint",
                    name="rz",
                    axis="0 0 1",
                    range=rot_range,
                    type="hinge",
                )
                model.actuator.add(
                    "position",
                    name="rz",
                    joint="rz",
                    ctrlrange=rot_range,
                    kp="1000",
                    kv="100",
                )

            add_cartesian(right, pos_range="-5 5")
            add_cartesian(left, pos_range="-5 5")

            r = scene.attach(right)
            l = scene.attach(left)

        if table_spawn:
            table = scene.worldbody.add("body", name="table", pos=[0.8, 0, 0.5])
            table.add(
                "geom",
                name="table",
                type="box",
                size=[0.5, 1, 0.5],
                solref=[0.000001, 1],
            )

            han_eco_mod_6 = mjcf.from_path(_MJ_SIM / "assets/HARTING/han_eco_mod_6.xml")

            b_han_eco_mod_6 = han_eco_mod_6.worldbody.find("body", "han_eco_mod_6")

            # b_han_eco_mod_6.mocap = True

            h = scene.attach(han_eco_mod_6)
            h.mocap = True
            # h.add("freejoint")

        s = scene.worldbody.find("body", "string")

        s.pos = [0.4, 0.3, 1.2]

        m = mj.MjModel.from_xml_string(scene.to_xml_string(), scene.get_assets())
        d = mj.MjData(m)

        # right_pos = [0.436779, -0.471935, 1.50278]
        # left_pos = [0.305352, -0.273894, 1.24515]
        # right_pos = [0.00588826, -0.24076581, 0.88430518]
        # left_pos = [0.00588826, 0.24076581, 0.88430518]

        # right = [ 0.43680543 -0.47192581  1.50282082 | 0.54383497 -0.30635187 -0.4199578 0.65880764]
        # left = [ 0.3063151  -0.27392705  1.24511332  | 0.71960232 -0.01179124 -0.69417585 -0.01238406]

        right_rpy = sm.UnitQuaternion(
            s=0.54383497, v=[-0.30635187, -0.4199578, 0.65880764]
        ).rpy(order="zyx")
        left_rpy = sm.UnitQuaternion(
            s=0.71960232, v=[-0.01179124, -0.69417585, -0.01238406]
        ).rpy(order="zyx")

        right_pos = [0.43680543, -0.47192581, 1.50282082]
        left_pos = [0.3063151, -0.27392705, 1.24511332]

        right_pose = [*right_pos, *right_rpy]
        left_pose = [*left_pos, *left_rpy]

        # [ 0.43679202 -0.4719263   1.50279396  0.54383637 -0.30642788 -0.42009811 0.65868166]
        # [ 0.30631516 -0.27392693  1.24511328  0.71960241 -0.01178983 -0.69417574 -0.01238575]

        # for model, values in zip([right], [right_pose]):
        for model, values in zip([right, left], [right_pose, left_pose]):
            for j, v in zip(["x", "y", "z", "rx", "ry", "rz"], values):
                d.joint(f"{model.model}/{j}").qpos = v
                d.actuator(f"{model.model}/{j}").ctrl = v

        return m, d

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
        # def mk_mocap(
        #     spec: mj.MjSpec, name: str, pos: list, group: int = 2
        # ) -> mj.MjSpec:
        #     mocap_right = spec.worldbody.add_body(name=name, mocap=True, pos=pos)
        #     mocap_right.add_geom(
        #         name=name,
        #         type=mj.mjtGeom.mjGEOM_BOX,
        #         contype=0,
        #         conaffinity=0,
        #         size=[0.05, 0.05, 0.05],
        #         group=group,
        #     )
        #     mocap_right.add_site(name=name)
        #     return spec

        # scene = mk_mocap(
        #     scene, "mocap_right", pos=[0.00588826, -0.24076581, 0.88430518], group=4
        # )
        # self.mocap_left_initial_pos = [0.00588826, 0.24076581, 1.88430518]
        # scene = mk_mocap(
        #     scene, "mocap_left", pos=[0.00588826, 0.24076581, 1.88430518], group=0
        # )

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

            # b_right.add_freejoint()
            # b_left.add_freejoint()

            b_right.gravcomp = 1
            b_left.gravcomp = 1

            b_right.add_joint(name="r_x", range=[-1, 1])
            b_right.add_joint(name="r_y", range=[-1, 1])
            b_right.add_joint(name="r_z", range=[-1, 1])
            b_right.add_joint(name="r_rx", range=[-np.pi, np.pi])
            b_right.add_joint(name="r_ry", range=[-np.pi, np.pi])
            b_right.add_joint(name="r_rz", range=[-np.pi, np.pi])

            b_left.add_joint(name="l_x", range=[-1, 1])
            b_left.add_joint(name="l_y", range=[-1, 1])
            b_left.add_joint(name="l_z", range=[-1, 1])
            b_left.add_joint(name="l_rx", range=[-np.pi, np.pi])
            b_left.add_joint(name="l_ry", range=[-np.pi, np.pi])
            b_left.add_joint(name="l_rz", range=[-np.pi, np.pi])

            right_frame = scene.worldbody.add_frame(name="right_hand")
            left_frame = scene.worldbody.add_frame(name="left_hand")

            right_frame.attach_body(b_right)
            left_frame.attach_body(b_left)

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

            # han_eco_mod_6 = mj.MjSpec().from_file(
            #     str(_MJ_SIM / "assets/HARTING/le_box.xml")
            # )
            han_eco_mod_6 = mj.MjSpec().from_file(
                str(_MJ_SIM / "assets/HARTING/han_eco_mod_6.xml")
            )
            b_han_eco_mod_6: mj.MjsBody = han_eco_mod_6.body(self.obj_name)
            han_eco_mod_6_frame = scene.worldbody.add_frame(
                name=self.obj_name,
                pos=[0.5, -0.4, 1.4],
            )

            b_han_eco_mod_6.add_freejoint()
            han_eco_mod_6_frame.attach_body(b_han_eco_mod_6)

        scene.worldbody.add_body(name="test", mocap=True).add_geom(
            name="test",
            size=[0.01, 0.01, 0.01],
        )
        scene.worldbody.add_geom(
            name="blue_sphere",
            type=mj.mjtGeom.mjGEOM_SPHERE,
            size=[0.01, 0.01, 0.01],  # Radius of the sphere
            rgba=[0, 0, 1, 1],  # Blue color with full opacity
            pos=[0.305, -0.273892, 1.24515],
        )

        target_pose: sm.SE3 = sm.SE3.Trans(
            0.55828316, -0.4087142, 1.34976008
        ) @ sm.SE3.RPY(0, 0, 0)
        # target_pose: sm.SE3 = sm.SE3.Trans(0.55828316,-0.4087142,1.34976008) @ sm.SE3.RPY(-0.52054314, -0.3402656, 0.13143808)

        # --------------------------------- RED PART --------------------------------- #
        if self.obj_name == "han_eco_mod_6":
            scene.worldbody.add_geom(
                name="target",
                type=mj.mjtGeom.mjGEOM_MESH,
                meshname="han_eco_mod_6",
                contype=0,
                conaffinity=0,
                rgba=[1, 0, 0, 0.3],
                pos=target_pose.t,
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

        scene.worldbody.add_camera(
            name="look",
            pos=[1.237, -0.308, 1.343],
            xyaxes=[-0.057, 0.998, -0.000, 0.022, 0.001, 1.000],
        )

        # keys = mj.MjSpec().from_file(str(_MJ_SIM / "keyframes/pivot"))

        # key: mj.MjsKey = keys.keys[0]

        # scene.add_key(
        #     name=key.name,
        #     qpos=key.qpos,
        #     qvel=key.qvel,
        #     ctrl=key.ctrl,
        #     mpos=key.mpos,
        #     mquat=key.mquat,
        # )
        # Create model and data
        m = scene.compile()

        # self.set_camera_from_named(m, cam_name="look")
        # print(scene.to_xml())
        # m = mj.MjModel.from_xml_string(scene.to_xml_string(), scene.get_assets())
        d = mj.MjData(m)

        mj.mj_resetDataKeyframe(m, d, 0)
        # Step once to compute poses
        mj.mj_step(m, d)
        mj.mj_step(m, d)
        # mj.mj_step(self.model, self.data)

        return m, d

    @property
    def model(self) -> mj.MjModel:
        return self._model

    @property
    def data(self) -> mj.MjData:
        return self._data

    def keyboard_callback(self, key: int):
        if key is glfw.KEY_SPACE:
            c = self.data.actuator(f"{self.rh56dftp_2l.name}/x").ctrl
            print(c)
            self.data.actuator(f"{self.rh56dftp_2l.name}/x").ctrl = c + 0.02
        if key is glfw.KEY_0:
            save_keyframe(self.model, self.data, "test", "keyframes/test")

    def spin(self, ss: SimSync) -> None:
        set_pose(
            self.model,
            self.data,
            "han_eco_mod_6/",
            ObjType.BODY,
            make_tf(
                pos=[0.55873876, -0.41654475, 1.35690639],
                ori=[0.982325, -0.16577057, -0.05981802, 0.06308338],
            ),
        )
        while True:
            ss.step()
            # input()
            # set_pose(
            #     self.model,
            #     self.data,
            #     "han_eco_mod_6/",
            #     ObjType.JOINT,
            #     make_tf(
            #         pos=[0.55873876, -0.41654475, 1.35690639],
            #         ori=[0.982325, -0.16577057, -0.05981802, 0.06308338],
            #     ),
            # )


if __name__ == "__main__":
    sim = MjSim()
    sim.run()
