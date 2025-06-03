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
from sims.base_sim import SimSync, sleep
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

        self.tasks = [self.move_right, self.move_left]

        self.mocap_left = Mocap(self.model, self.data, "mocap_left")
        self.mocap_right = Mocap(self.model, self.data, "mocap_right")

        self.rh56dftp_2l = InspireHand(
            self.model, self.data, type=InspireHand.Type.LEFT, name="RH56DFTP_2L"
        )
        self.rh56dftp_2r = InspireHand(
            self.model, self.data, type=InspireHand.Type.RIGHT, name="RH56DFTP_2R"
        )
        # self.FAST = 0.25
        self.FAST = 5
        self.SLOW = 0.25
        self.ready = False

        self.photo = Camera(self.model, self.data, "photo", width=1920, height=1080)

        # print(get_names(self.model, ObjType.BODY))
        # print()
        # quit()

    def init(self):
        # Root path
        _MJ_SIM = Path(__file__).parent.parent

        # Scene path
        _XML_SCENE = Path(_MJ_SIM / "assets/props/string_scene.xml")

        scene = mj.MjSpec().from_file(
            str(_MJ_SIM / "assets/props/string_scene_stiff.xml")
        )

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
                str(_MJ_SIM / "assets/HARTING/han_eco_mod_6.xml")
            )
            b_han_eco_mod_6: mj.MjsBody = han_eco_mod_6.body("han_eco_mod_6")
            han_eco_mod_6_frame = scene.worldbody.add_frame(
                name="han_eco_mod_6",
                pos=[0.5, -0.4, 1.4],
                # name="han_eco_mod_6", pos=[0.7, -0.4, 1.4]
            )
            b_han_eco_mod_6.add_freejoint()
            han_eco_mod_6_frame.attach_body(b_han_eco_mod_6)

        width = 0.061
        length = 0.07752
        depth = 0.057

        f_han: mj.MjsBody = han_eco_mod_6_frame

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
        #             -width / 2,
        #             length / 2,
        #             depth / 2,
        #         ]
        #     ),
        # )
        # scene.worldbody.add_body(name="corner_3", mocap=True).add_geom(
        #     name="corner_3",
        #     size=[0.01, 0.01, 0.01],
        #     pos=f_han.pos
        #     + np.array(
        #         [
        #             width / 2,
        #             -length / 2,
        #             depth / 2,
        #         ]
        #     ),
        # )
        # scene.worldbody.add_body(name="corner_4", mocap=True).add_geom(
        #     name="corner_4",
        #     size=[0.01, 0.01, 0.01],
        #     pos=f_han.pos
        #     + np.array(
        #         [
        #             width / 2,
        #             length / 2,
        #             -depth / 2,
        #         ]
        #     ),
        # )
        # scene.worldbody.add_body(name="corner_5", mocap=True).add_geom(
        #     name="corner_5",
        #     size=[0.01, 0.01, 0.01],
        #     pos=f_han.pos
        #     + np.array(
        #         [
        #             width / 2,
        #             -length / 2,
        #             -depth / 2,
        #         ]
        #     ),
        # )
        # scene.worldbody.add_body(name="corner_6", mocap=True).add_geom(
        #     name="corner_6",
        #     size=[0.01, 0.01, 0.01],
        #     pos=f_han.pos
        #     + np.array(
        #         [
        #             -width / 2,
        #             -length / 2,
        #             -depth / 2,
        #         ]
        #     ),
        # )
        # scene.worldbody.add_body(name="corner_7", mocap=True).add_geom(
        #     name="corner_7",
        #     size=[0.01, 0.01, 0.01],
        #     pos=f_han.pos
        #     + np.array(
        #         [
        #             -width / 2,
        #             -length / 2,
        #             depth / 2,
        #         ]
        #     ),
        # )
        # scene.worldbody.add_body(name="corner_8", mocap=True).add_geom(
        #     name="corner_8",
        #     size=[0.01, 0.01, 0.01],
        #     pos=f_han.pos
        #     + np.array(
        #         [
        #             -width / 2,
        #             length / 2,
        #             -depth / 2,
        #         ]
        #     ),
        # )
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

        # <camera pos="1.533 -0.095 1.352" xyaxes="-0.010 1.000 -0.000 -0.081 -0.001 0.997"/>
        scene.worldbody.add_camera(
            name="photo",
            pos=[1.533, -0.095, 1.352],
            xyaxes=[-0.010, 1.000, -0.000, -0.081, -0.001, 0.997],
            resolution=[1920, 1080],
        )

        scene.visual.global_.offheight = 2000
        scene.visual.global_.offwidth = 2000

        # Create model and data
        m = scene.compile()

        # print(scene.to_xml())
        # m = mj.MjModel.from_xml_string(scene.to_xml_string(), scene.get_assets())
        d = mj.MjData(m)

        # Step once to compute poses
        mj.mj_step(m, d)

        return m, d

    def open(self, hand: str = "rh") -> None:
        self.data.actuator(f"{hand}_FF").ctrl = 0.5
        self.data.actuator(f"{hand}_TH_radial").ctrl = 1.3
        self.data.actuator(f"{hand}_TH_clamp").ctrl = 0

    def close(self, hand: str = "rh") -> None:
        self.data.actuator(f"{hand}_FF").ctrl = 1.2
        self.data.actuator(f"{hand}_TH_radial").ctrl = 1.3
        self.data.actuator(f"{hand}_TH_clamp").ctrl = 0.45

    def _pick_up_cable(self, ss: SimSync) -> None:
        # ---------------------------------------------------------------------------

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
            sm.SE3.Tx(-0.04) @ self.mocap_left.T_world_base,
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
            sm.SE3.Ty(-0.35) @ self.mocap_left.T_world_base,
            ss,
            velocity=self.SLOW,
            # sm.SE3.Ty(-0.5) @ self.mocap_left.T_world_base, ss, velocity=self.SLOW
        )
        sleep(0.1, ss, self.model)
        self.mocap_left.move_l(
            sm.SE3.Tz(0.3) @ self.mocap_left.T_world_base,
            ss,
            velocity=self.SLOW,
            # sm.SE3.Tz(0.25) @ self.mocap_left.T_world_base, ss, velocity=self.SLOW
        )

        self.ready = True

    def _pick_up_han_eco_mod_6(self, ss: SimSync) -> None:
        T_w_s = get_pose(self.model, self.data, "pinch_right", ObjType.SITE)
        new_pose = (
            T_w_s @ sm.SE3.Rx(np.pi / 6) @ T_w_s.inv() @ self.mocap_right.T_world_base
        )
        self.mocap_right.move_l(new_pose, ss, velocity=self.FAST)

        # -----------
        new_pose = (
            T_w_s @ sm.SE3.Rz(-np.pi / 8) @ T_w_s.inv() @ self.mocap_right.T_world_base
            # T_w_s @ sm.SE3.Rz(-np.pi / 6) @ T_w_s.inv() @ self.mocap_right.T_world_base
        )
        self.mocap_right.move_l(new_pose, ss, velocity=self.FAST)
        # -----------

        # Get current poses
        T_w_s = get_pose(
            self.model, self.data, "pinch_right", ObjType.SITE
        )  # Gripper site in world frame
        T_w_obj = get_pose(
            self.model, self.data, "han_eco_mod_6", ObjType.GEOM
        )  # Object in world frame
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
        self.data.actuator("rh_FF").ctrl = 0
        self.data.actuator("rh_MF").ctrl = 1
        self.data.actuator("rh_RF").ctrl = 0
        self.data.actuator("rh_TH_clamp").ctrl = 0.47

        sleep(0.2, ss, self.model)
        self.mocap_right.move_l(
            sm.SE3.Tz(0.05) @ self.mocap_right.T_world_base, ss, velocity=self.SLOW
        )
        sleep(0.1, ss, self.model)

    def _insert_cable(self, ss: SimSync) -> None:
        pass
        # wait for cable to be ready
        while not self.ready:
            sleep(0.01, ss, self.model)
        print("inserting...")

        # get cable tip body
        # while np.linalg.norm(self.data.body("string:B_last").cvel[3:]) > 0.01:
        #     sleep(0.01, ss, self.model)
        #     pass
        print("cable has setteled...")

        T_w_s = get_pose(self.model, self.data, "hole", ObjType.SITE)

        self.mocap_right.move_l(
            sm.SE3.Tz(0.05) @ self.mocap_right.T_world_base, ss, velocity=self.SLOW
        )

        new_pose = (
            T_w_s @ sm.SE3.Rx(np.pi / 3.5) @ T_w_s.inv() @ self.mocap_right.T_world_base
            # T_w_s @ sm.SE3.Rz(-np.pi / 6) @ T_w_s.inv() @ self.mocap_right.T_world_base
        )
        self.mocap_right.move_l(
            sm.SE3.Ty(0.25) @ sm.SE3.Tz(0.05) @ new_pose, ss, velocity=self.SLOW
        )

        # while

        #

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
        T_w_s = get_pose(self.model, self.data, "pinch_left", ObjType.SITE)
        new_pose = (
            T_w_s @ sm.SE3.Rx(-np.pi / 2) @ T_w_s.inv() @ self.mocap_left.T_world_base
            # T_w_s @ sm.SE3.Rx(np.pi / 6) @ T_w_s.inv() @ self.mocap_left.T_world_base
        )
        self.mocap_left.move_l(new_pose, ss, velocity=self.FAST)

        self._pick_up_cable(ss)
        while True:
            ss.step()

    def move_right(self, ss: SimSync) -> None:
        # Get object pose (T_w_obj: transformation from object frame to world frame)
        # T_w_obj = get_pose(
        #     self.model, self.data, "han_eco_mod_6", ObjType.BODY
        # )  # Object in world frame

        # # Get all geometry names and filter for "corner" geometries
        # b_names = get_names(self.model, ObjType.GEOM)
        # b_names = [b_name for b_name in b_names if b_name is not None]
        # b_names = [b_name for b_name in b_names if "corner" in b_name]

        # # Get poses of all corners (in world frame)
        # corner_poses_world = [
        #     (b_name, get_pose(self.model, self.data, b_name, ObjType.GEOM).t)
        #     for b_name in b_names
        # ]

        # # Compute inverse transformation (T_obj_world: world → object frame)
        # T_obj_world = np.linalg.inv(T_w_obj.A)  # A is the 4x4 homogeneous matrix

        # # Transform each corner point from world frame to object frame
        # corner_poses_obj = []
        # for name, p_world in corner_poses_world:
        #     p_world_homog = np.append(p_world, 1)  # Convert to [x,y,z,1]
        #     p_obj_homog = T_obj_world @ p_world_homog  # Transform
        #     p_obj = p_obj_homog[:3]  # Drop homogeneous scaling
        #     corner_poses_obj.append((name, p_obj))

        # # Print the transformed points (in object frame)
        # for name, p_obj in corner_poses_obj:
        #     print(f"Corner {name} in object frame: {p_obj}")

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
        self._insert_cable(ss)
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
            self.photo.save()

        if key is glfw.KEY_PERIOD:
            pass


if __name__ == "__main__":
    sim = MjSim()
    sim.run()
