import copy
import datetime
import json
import sys
from pathlib import Path
from pprint import pprint
from typing import List, Tuple, Union

import cv2
import glfw
import mujoco as mj
import numpy as np
import pandas as pd
import spatialmath as sm
import spatialmath.base as smb
from dm_control import mjcf
from scipy.spatial.transform import Rotation

from ctrl.dmp_cartesian.dmp_cartesian import DMPCartesian
from robots import ShadowHand
from robots.inspire_hand import InspireHand
from robots.mocap import Mocap
from sensors.camera.camera import Camera
from sims import BaseSim
from sims.base_sim import SimSync, sleep
from utils import draw
from utils.math import npq2np, rotation_from_z_axis
from utils.mj import (
    ContactState,
    ObjType,
    get_contact_states,
    get_names,
    get_pose,
    save_keyframe,
    set_pose,
)
from utils.sm import axis_to_R, ctraj, make_tf
from utils.specs import add_ns


class MjSim(BaseSim):
    def __init__(self):
        super().__init__()

        self.key_name = "dmp_th_2_10"

        self._model, self._data = self.init()

        # self.threads = []
        self.threads = [self.move_left, self.spin, self.move_right]
        # self.threads = [self.move_right, self.move_left]

        self.mocap_left = Mocap(self.model, self.data, "mocap_left")
        self.mocap_right = Mocap(self.model, self.data, "mocap_right")

        self.rh56dftp_2l = InspireHand(
            self.model, self.data, type=InspireHand.Type.LEFT, name="RH56DFTP_2L"
        )
        self.rh56dftp_2r = InspireHand(
            self.model, self.data, type=InspireHand.Type.RIGHT, name="RH56DFTP_2R"
        )
        # self.FAST = 0.25
        # self.FAST = 0.5
        self.FAST = 5
        self.SLOW = 0.2
        self.ready = False
        self.start = False
        self._pick_up_cable_done = False
        self._insert_cable_done = False
        self.insert_done = False
        self.begin = True

        self.segment_name = "string:G5"

        self.photo = Camera(self.model, self.data, "photo", width=1920, height=1080)

        # path to demo file for picking up objects
        pick_up_demo_path = Path(__file__).parent.parent / "data/tmp/dmp_demo_data.csv"

        # path to demo file
        cable_pick_up_demo_path = (
            Path(__file__).parent.parent / "data/tmp/merged_data.csv"
        )

        T_w_wrist = self.mocap_right.T_world_base
        T_w_site = get_pose(self.model, self.data, "pinch_right", ObjType.SITE)
        self.T_wrist_site = T_w_wrist.inv() @ T_w_site

        # pick up traj for housing with right hand
        self.housing_pick_up_traj_down = self.get_housing_pick_up_traj(
            pick_up_demo_path, normalize=True, up=False
        )

        self.housing_pick_up_traj_up = self.get_housing_pick_up_traj(
            pick_up_demo_path, normalize=True, up=True
        )

        # trajectory of wrist normalized for left hand to pick up cable
        self.cable_pick_up_traj = self.get_cable_pick_up_traj(
            cable_pick_up_demo_path, normalize=True
        )

        # pose of housing
        T_w_housing = self.get_T_w_housing() @ sm.SE3.Tx(0.02)
        T_w_module = self.get_T_w_module() @ sm.SE3.Tx(0.02)
        T_w_tip = self.get_cable_segment_pose(5)

        # pick up dmp etc.
        (
            self.dmp_module_hold,
            self.traj_module_hold,
            self.info_module_hold,
        ) = self._dmp(
            self.housing_pick_up_traj_down,
            new_start=get_pose(self.model, self.data, "pinch_right", ObjType.SITE),
            new_goal=make_tf(
                pos=(sm.SE3.Tz(0.03) @ T_w_module).t,
                ori=T_w_site.R,
            )
            @ sm.SE3.Rz(45, unit="deg"),
        )

        self.node_id = 3

        self.T_w_c = self.get_cable_segment_pose(self.node_id)

        # new_goal = T_w_cable_segment
        new_goal = make_tf(
            pos=self.T_w_c.t,
            ori=get_pose(self.model, self.data, "pinch_left", ObjType.SITE).R,
        )

        (
            self.dmp_cable_pick_up,
            self.traj_cable_pick_up,
            self.info_cable_pick_up,
        ) = self._dmp(
            self.get_cable_traj(),
            new_start=get_pose(self.model, self.data, "pinch_left", ObjType.SITE)
            @ sm.SE3.Rz(np.pi / 2),
            new_goal=sm.SE3.Tz(-0.01) @ new_goal,
            # new_goal=make_tf(
            #     pos=(sm.SE3.Tz(0.03) @ T_w_tip).t,
            #     ori=self.housing_pick_up_traj_down[-1].R,
            # ori=(self.housing_pick_up_traj_down[-1] @ sm.SE3.Rz(np.pi)).R,
        )

        with open("data/tmp/dmp_tmp.json", "w") as f:
            json.dump(self.info_cable_pick_up, f)

        # set_pose(self.model, self.data, "debug_2", ObjType.BODY, make_tf())

        # set_pose(self.model, self.data, "han_200A_crimp_module/", ObjType.JOINT, )

    def _dmp(
        self,
        Traj: List[sm.SE3],
        new_start: sm.SE3 = None,
        new_goal: sm.SE3 = None,
    ):
        # define dmp
        dmp = DMPCartesian(n_bfs=50, alpha=30, roto_dilatation=True)
        # dmp = DMPCartesian(n_bfs=50, alpha=50, roto_dilatation=True)
        # Traj = Traj[: int(len(Traj) * cut)]

        n_dp = len(Traj)

        info = {
            "p": [],
            "q": [],
            "dmp_p": [],
            "dmp_q": [],
        }
        for T in Traj:
            pi = T.t
            qi = smb.r2q(T.R)
            info["p"].append(pi.tolist())
            info["q"].append(qi.tolist())

        dt = 1 / 10
        # dt = 1 / n_dp
        tau = n_dp * dt
        ts = np.arange(0, tau, dt)
        # ts = ts / ts[-1]

        dmp.train(
            positions=np.array(info["p"]),
            quaternions=np.array(info["q"]),
            ts=ts,
            tau=tau,
        )

        if new_start is not None:
            dmp.position_dmp.p0 = new_start.t
            q_start = -copy.deepcopy(np.quaternion(*smb.r2q(new_start.R)))

            dmp.quaternion_dmp.q0 = (
                -q_start
                if np.dot(np.array(info["q"][0]), npq2np(q_start)) < 0
                else q_start
            )

        if new_goal is not None:
            dmp.position_dmp.gp = copy.deepcopy(new_goal.t)
            q_goal = -copy.deepcopy(np.quaternion(*smb.r2q(new_goal.R)))
            dmp.quaternion_dmp.go = (
                -q_goal
                if np.dot(np.array(info["q"][-1]), npq2np(q_goal)) < 0
                else q_goal
            )
            # dmp.quaternion_dmp.go = (
            #     -q_goal if np.dot(info["q"][-1], q_goal) < 0 else q_goal
            # )

            # dmp.quaternion_dmp.go = -copy.deepcopy(np.quaternion(*smb.r2q(new_goal.R)))

        dmp.reset()

        Traj = []
        for i, t in enumerate(ts):
            x = dmp.cs.step(dt, tau)
            p, v, a, q, w, dw = dmp.step(x, dt, tau)
            info["dmp_p"].append(p.tolist())
            info["dmp_q"].append(q.tolist())
            Traj.append(make_tf(p, q))
            # Traj.append(make_tf(p, q) @ self.T_wrist_site)
            # print(p)

        dmp.reset()

        return dmp, Traj, info

    def get_cable_segment_pose(self, i: int) -> sm.SE3:
        name1, name2 = f"string:J_{i}", f"string:J_{i + 1}"
        T_w_j1 = get_pose(self.model, self.data, name1, ObjType.JOINT)
        T_w_j2 = get_pose(self.model, self.data, name2, ObjType.JOINT)
        t = np.mean([T_w_j1.t, T_w_j2.t], axis=0)
        z_axis = T_w_j2.t - T_w_j1.t
        R = axis_to_R(z_axis)
        T_w_cable_segment = make_tf(pos=t, ori=R)
        return T_w_cable_segment

    def get_traj(self, path: Union[str, Path], normalize: bool = True) -> list[sm.SE3]:
        data = pd.read_csv(path)

        positions = np.array(
            [
                data["rh_wrist_x"].to_numpy(),
                data["rh_wrist_y"].to_numpy(),
                data["rh_wrist_z"].to_numpy(),
            ]
        ).T

        quaternions = np.array(
            [
                data["rh_wrist_qw"].to_numpy(),
                data["rh_wrist_qx"].to_numpy(),
                data["rh_wrist_qy"].to_numpy(),
                data["rh_wrist_qz"].to_numpy(),
            ]
        ).T

        T = []

        if normalize:
            T0 = make_tf(pos=positions[0])
        else:
            T0 = make_tf()

        for p, q in zip(positions, quaternions):
            T.append(
                T0.inv()
                @ make_tf(pos=p, ori=q)
                @ sm.SE3.Ry(-np.pi / 2)
                @ sm.SE3.Rz(-np.pi / 2)
            )

        return T

    def init(self):
        # Root path
        _MJ_SIM = Path(__file__).parent.parent

        # Scene path
        # _XML_SCENE = Path(_MJ_SIM / "assets/props/string_scene.xml")

        scene = mj.MjSpec().from_file(
            str(_MJ_SIM / "assets/props/string_scene_stiff.xml")
        )

        string: mj.MjsBody = scene.body("string:B_first")

        string.pos = [0.6, 0, 1.2]
        # string.pos = [0.4, 0.6, 1.2]
        # string.pos = [0.6, 0.6, 1.2]
        rot = Rotation.from_euler("xyz", [90, 0, 0], degrees=True)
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

            b_right.add_freejoint(name="RH56DFTP_2R/")
            b_left.add_freejoint(name="RH56DFTP_2L/")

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
                friction=[0.01, 0.01, 0.01],
            )

            han_eco_mod_6 = mj.MjSpec().from_file(
                str(_MJ_SIM / "assets/HARTING/han_eco_mod_6.xml")
            )
            b_han_eco_mod_6: mj.MjsBody = han_eco_mod_6.body("han_eco_mod_6")
            han_eco_mod_6_frame = scene.worldbody.add_frame(
                name="han_eco_mod_6",
                pos=[0.5, -0.4, 1.1],
                # name="han_eco_mod_6", pos=[0.7, -0.4, 1.4]
            )
            b_han_eco_mod_6.add_freejoint(name="han_eco_mod_6/")
            han_eco_mod_6_frame.attach_body(b_han_eco_mod_6)

        width = 0.061
        length = 0.07752
        depth = 0.057

        f_han: mj.MjsBody = han_eco_mod_6_frame

        for i in range(1, 3):
            debug = scene.worldbody.add_body(name=f"debug_{i}", mocap=True)
            debug.add_geom(
                name=f"debug_{i}",
                size=[0.015, 0.015, 0.015],
                pos=[0, 0, 0],
                contype=0,
                conaffinity=0,
                rgba=[0, 1, 0, 1] if i == 1 else [1, 0, 0, 1],
            )
            debug.add_site(name=f"debug_{i}")

        # <camera pos="1.533 -0.095 1.352" xyaxes="-0.010 1.000 -0.000 -0.081 -0.001 0.997"/>
        scene.worldbody.add_camera(
            name="photo",
            pos=[1.533, -0.095, 1.352],
            xyaxes=[-0.010, 1.000, -0.000, -0.081, -0.001, 0.997],
            resolution=[1920, 1080],
        )

        scene.visual.global_.offheight = 2000
        scene.visual.global_.offwidth = 2000

        keyframes = mj.MjSpec().from_file(str(_MJ_SIM / "keyframes/dmp_th_3_10"))

        key: mj.MjsKey = keyframes.keys[0]

        scene.add_key(
            name=key.name,
            qpos=key.qpos,
            qvel=key.qvel,
            ctrl=key.ctrl,
            mpos=key.mpos,
            mquat=key.mquat,
        )

        # <camera pos="1.083 -0.276 1.366" xyaxes="0.722 0.692 -0.000 -0.214 0.223 0.951"/>

        scene.worldbody.add_camera(
            name="video",
            pos=[1.083, -0.276, 1.366],
            xyaxes=[0.722, 0.692, -0.000, -0.214, 0.223, 0.951],
        )

        # Create model and data
        m = scene.compile()

        # print(scene.to_xml())
        # m = mj.MjModel.from_xml_string(scene.to_xml_string(), scene.get_assets())
        d = mj.MjData(m)

        # set key
        mj.mj_resetDataKeyframe(m, d, 0)

        # load in connector

        obj = mj.MjSpec().from_file(
            str(_MJ_SIM / "assets/HARTING/han_200A_crimp_module_big.xml")
        )

        obj_body: mj.MjsBody = obj.worldbody.first_body()

        obj_body.add_freejoint(name=f"{obj.modelname}/")

        attachment_frame = scene.worldbody.add_frame(pos=[0, -1, 2])
        attachment_frame.attach_body(obj_body)

        m, d = scene.recompile(m, d)

        # init pose for 200A crimp module:
        T_w_module = [
            [-0.9987, -3.598e-05, -0.05185, 0.6051],
            [0.05185, -2.202e-05, -0.9987, -0.7428],
            [3.479e-05, -1, 2.386e-05, 1.026],
            [0, 0, 0, 1],
        ]
        set_pose(m, d, "han_200A_crimp_module/", ObjType.JOINT, sm.SE3(T_w_module))

        # Step once to compute poses
        mj.mj_step(m, d)

        return m, d

    def open(self, hand: str = "rh") -> None:
        self.data.actuator(f"{hand}_FF").ctrl = 0.0
        self.data.actuator(f"{hand}_MF").ctrl = 0.0
        self.data.actuator(f"{hand}_RF").ctrl = 0.0
        self.data.actuator(f"{hand}_LF").ctrl = 0.0
        self.data.actuator(f"{hand}_TH_radial").ctrl = 1.3
        self.data.actuator(f"{hand}_TH_clamp").ctrl = 0

    def close(self, hand: str = "rh") -> None:
        self.data.actuator(f"{hand}_FF").ctrl = 1.2
        self.data.actuator(f"{hand}_TH_radial").ctrl = 1.3
        self.data.actuator(f"{hand}_TH_clamp").ctrl = 0.45

    def close_mf(self, hand: str = "rh") -> None:
        self.data.actuator(f"{hand}_FF").ctrl = 0
        self.data.actuator(f"{hand}_MF").ctrl = 1.5
        self.data.actuator(f"{hand}_RF").ctrl = 0
        self.data.actuator(f"{hand}_TH_clamp").ctrl = 0.5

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
            sm.SE3.Tz(-0.1) @ self.mocap_left.T_world_base,
            ss,
            velocity=self.FAST,
            # sm.SE3.Tz(-0.05) @ self.mocap_left.T_world_base, ss, velocity=self.FAST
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

        # sleep(0.5, ss, self.model)
        # self.mocap_left.move_l(
        #     sm.SE3.Tz(0.02) @ self.mocap_left.T_world_base, ss, velocity=self.SLOW
        # )
        # sleep(0.1, ss, self.model)
        self.mocap_left.move_l(
            sm.SE3.Ty(-0.5) @ self.mocap_left.T_world_base,
            # sm.SE3.Ty(-0.35) @ self.mocap_left.T_world_base,
            ss,
            velocity=self.SLOW * 2,
            # sm.SE3.Ty(-0.5) @ self.mocap_left.T_world_base, ss, velocity=self.SLOW
        )

        print(f"{self._pick_up_cable_done=}")

        self._pick_up_cable_done = True

    def _pick_up_han_eco_mod_6(self, ss: SimSync) -> None:
        T_w_s = get_pose(self.model, self.data, "pinch_right", ObjType.SITE)
        new_pose = (
            T_w_s @ sm.SE3.Rx(np.pi / 6) @ T_w_s.inv() @ self.mocap_right.T_world_base
        )
        # self.mocap_right.move_l(new_pose, ss, velocity=self.SLOW)
        self.mocap_right.move_l(new_pose, ss, velocity=self.FAST)

        # -----------
        new_pose = (
            T_w_s @ sm.SE3.Rz(-np.pi / 8) @ T_w_s.inv() @ self.mocap_right.T_world_base
            # T_w_s @ sm.SE3.Rz(-np.pi / 6) @ T_w_s.inv() @ self.mocap_right.T_world_base
        )
        # self.mocap_right.move_l(new_pose, ss, velocity=self.SLOW)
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
        # self.mocap_right.move_l(new_mocap_pose, ss, velocity=self.SLOW)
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
        self.data.actuator("rh_MF").ctrl = 1.2
        self.data.actuator("rh_RF").ctrl = 0
        self.data.actuator("rh_TH_clamp").ctrl = 0.47

        sleep(1, ss, self.model)
        self.mocap_right.move_l(
            sm.SE3.Tz(0.05) @ self.mocap_right.T_world_base, ss, velocity=self.SLOW
        )
        sleep(0.1, ss, self.model)

    def _pick_up_han_eco_mod_6_2(self, ss: SimSync) -> None:
        T_w_han = get_pose(self.model, self.data, "han_eco_mod_6", ObjType.GEOM)

        T_w_m = self.mocap_right.T_world_base

        T_w_s = get_pose(self.model, self.data, "pinch_right", ObjType.SITE)

        # Create target site pose: position from last string body, orientation from original site
        T_w_target_site = sm.SE3.Rt(t=T_w_han.t, R=T_w_s.R)

        # Now we need to calculate what mocap pose would result in this site pose
        # Assuming the site's pose relative to mocap is fixed (T_m_s)
        T_m_s = T_w_m.inv() @ T_w_s  # Current mocap to site transform

        # The target mocap pose that would put the site at T_w_target_site is:
        T_w_target_mocap = T_w_target_site @ T_m_s.inv()

        # Move the mocap to achieve the desired site position
        self.mocap_right.move_l(sm.SE3.Tz(0.02) @ T_w_target_mocap, ss)

        self.open("rh")

        sleep(0.3, ss, self.model)

        self.data.actuator("rh_FF").ctrl = 0
        self.data.actuator("rh_MF").ctrl = 1
        self.data.actuator("rh_RF").ctrl = 0
        self.data.actuator("rh_TH_clamp").ctrl = 0.47

    def _insert_cable(self, ss: SimSync) -> None:
        # self.mocap_right.move_l(
        #     sm.SE3.Tz(0.1) @ sm.SE3.Ty(-0.1) @ self.mocap_right.T_world_base,
        #     ss,
        #     velocity=self.SLOW,
        # )

        self.ready = False

        # Get current poses
        T_w_s = get_pose(
            self.model, self.data, "hole", ObjType.SITE
        )  # World frame to site
        T_w_last = get_pose(
            self.model, self.data, "string:B_last", ObjType.BODY
        )  # World frame to last string body
        T_w_m = self.mocap_right.T_world_base  # Current mocap pose in world frame

        # We want to move the site to the position of the last string body, keeping site's orientation
        # So the new site position should be T_w_last's position but with original site orientation

        # Create target site pose: position from last string body, orientation from original site
        T_w_target_site = sm.SE3.Rt(t=T_w_last.t, R=T_w_s.R)

        # Now we need to calculate what mocap pose would result in this site pose
        # Assuming the site's pose relative to mocap is fixed (T_m_s)
        T_m_s = T_w_m.inv() @ T_w_s  # Current mocap to site transform

        # The target mocap pose that would put the site at T_w_target_site is:
        T_w_target_mocap = T_w_target_site @ T_m_s.inv()

        # Move the mocap to achieve the desired site position
        self.mocap_right.move_l(sm.SE3.Ty(-0.05) @ T_w_target_mocap, ss)

        self.mocap_right.move_l(
            sm.SE3.Ty(0.1) @ self.mocap_right.T_world_base,
            # sm.SE3.Ty(0.22) @ sm.SE3.Tz(0.01) @ self.mocap_right.T_world_base,
            ss,
            velocity=self.SLOW,
        )
        self._insert_cable_done = True

    def pinch(self, hand: InspireHand) -> None:
        hand_type = "lh" if hand._type == "left" else "rh"

        self.data.actuator(f"{hand_type}_FF").ctrl = 1.6
        self.data.actuator(f"{hand_type}_TH_clamp").ctrl = 0.8
        self.data.actuator(f"{hand_type}_TH_radial").ctrl = 1

    def get_cable_pick_up_traj(
        self, path: Union[str, Path], normalize: bool = True
    ) -> list[sm.SE3]:
        data = pd.read_csv(path)

        markers = [col for col in data.columns if "marker_" in col]
        markers = [col for col in markers if "_pos_x" in col]
        ids = [int(s.split("_")[1]) for s in markers]
        n_markers = max(ids)
        tip_id = 98
        neighbor_id = 97

        tip_positions = np.array(
            [
                data[f"marker_{tip_id}_pos_x"].to_numpy(),
                data[f"marker_{tip_id}_pos_y"].to_numpy(),
                data[f"marker_{tip_id}_pos_z"].to_numpy(),
            ]
        ).T
        neighbor_positions = np.array(
            [
                data[f"marker_{neighbor_id}_pos_x"].to_numpy(),
                data[f"marker_{neighbor_id}_pos_y"].to_numpy(),
                data[f"marker_{neighbor_id}_pos_z"].to_numpy(),
            ]
        ).T

        # build frames from

        T = []

        if normalize:
            T0 = make_tf(pos=tip_positions[0])
        else:
            T0 = make_tf()

        for i in range(1, len(tip_positions)):
            p1 = neighbor_positions[i]
            p0 = tip_positions[i]
            t = p0

            z = p0 - p1
            z = z / np.linalg.norm(z)

            R = rotation_from_z_axis(z)
            T_w_tip = make_tf(pos=t, ori=R)

            T.append(
                T0.inv() @ T_w_tip
                # @ make_tf(pos=p, ori=q)
                # @ sm.SE3.Ry(-np.pi / 2)
                # @ sm.SE3.Rz(-np.pi / 2)
            )

        return T

    def get_housing_pick_up_traj(
        self, path: Union[str, Path], normalize: bool = True, up: bool = False
    ) -> list[sm.SE3]:
        # get normalized traj
        housing_pick_up_traj = self.get_traj(path, normalize=normalize)

        if not up:
            housing_pick_up_traj = housing_pick_up_traj[
                : int(len(housing_pick_up_traj) / 2)
            ]
        else:
            housing_pick_up_traj = housing_pick_up_traj[
                int(len(housing_pick_up_traj) / 2) : int(len(housing_pick_up_traj) / 2)
                + int(len(housing_pick_up_traj) / 4)
            ]

        # current wrist pose in world frame
        T_w_wrist = self.mocap_right.T_world_base

        T_w_site = get_pose(self.model, self.data, "pinch_right", ObjType.SITE)

        # transform trajectory into current hand pose
        housing_pick_up_traj = [T_w_wrist @ T for T in housing_pick_up_traj]

        # return housing_pick_up_traj
        # transform from wrist to pick up site
        T_wrist_site = T_w_site.inv() @ T_w_wrist

        # trajectory of site in world frame
        housing_pick_up_traj = [T_wrist_site.inv() @ T for T in housing_pick_up_traj]
        # dt
        T_d_s = housing_pick_up_traj[0].inv() @ T_w_site
        housing_pick_up_traj = [T @ T_d_s for T in housing_pick_up_traj]

        T0 = housing_pick_up_traj[0]

        housing_pick_up_traj = [
            T0 @ sm.SE3.Rx(-np.pi / 2) @ T0.inv() @ T for T in housing_pick_up_traj
        ]

        # lift up and rotate
        housing_pick_up_traj = [
            sm.SE3.Tz(0.15) @ T @ sm.SE3.Rx(np.pi / 2.5) for T in housing_pick_up_traj
        ]

        return housing_pick_up_traj

    def get_T_w_tip(self) -> sm.SE3:
        return get_pose(self.model, self.data, "string:B_first", ObjType.BODY)

    def get_T_wrist_tip(self) -> sm.SE3:
        T_w_wrist = self.mocap_left.T_world_base
        T_w_tip = get_pose(self.model, self.data, "string:B_last", ObjType.BODY)
        return T_w_wrist.inv() @ T_w_tip

    def get_cable_traj(self) -> list[sm.SE3]:
        demo_path = Path(__file__).parent.parent / "data/tmp/dmp_demo_data.csv"

        # trajectory of wrist normalized
        Traj = self.get_traj(demo_path, normalize=True)
        Traj = Traj[: int(len(Traj) / 2)]

        # current wrist pose in world frame
        T_w_wrist = self.mocap_left.T_world_base

        # current site pose in world frame
        self.T_w_site = get_pose(self.model, self.data, "pinch_left", ObjType.SITE)

        # transform trajectory into current hand pose
        Traj = [T_w_wrist @ T for T in Traj]

        # transform from wrist to site
        self.T_wrist_site = self.T_w_site.inv() @ T_w_wrist

        # trajectory of site in world frame
        Traj = [self.T_wrist_site.inv() @ T for T in Traj]

        # dt
        T_d_s = Traj[0].inv() @ self.T_w_site
        Traj = [T @ T_d_s for T in Traj]

        T0 = Traj[0]

        Traj = [T0 @ sm.SE3.Rx(-np.pi / 2) @ T0.inv() @ T for T in Traj]

        # lift up and rotate
        Traj = [sm.SE3.Tz(0.15) @ T @ sm.SE3.Rx(np.pi / 2.5) for T in Traj]

        return Traj

    def get_T_w_housing(self) -> sm.SE3:
        return get_pose(self.model, self.data, "han_eco_mod_6/", ObjType.JOINT)

    def get_T_w_module(self) -> sm.SE3:
        return get_pose(self.model, self.data, "han_200A_crimp_module/", ObjType.JOINT)

    def move_left(self, ss: SimSync) -> None:
        input()
        sleep(0.2, ss, self.model)
        # input()

        # while True:
        #     ss.step()

        # # for i, T in enumerate(self.traj_housing_pick_down[::-1]):
        # #     draw.frame(self.scene, T, name=f"2_{i}")

        # while not self.ready:
        #     ss.step()

        # T_w_wrist = self.mocap_left.T_world_base
        # T_w_tip = self.get_T_w_tip()
        # T_wrist_tip = T_w_wrist.inv() @ T_w_tip

        T_w_wrist = self.mocap_left.T_world_base
        T_w_site = get_pose(self.model, self.data, "pinch_left", ObjType.SITE)
        T_wrist_site = T_w_wrist.inv() @ T_w_site

        for T in self.traj_cable_pick_up:
            # draw.frame(self.scene, T)
            self.mocap_left.move_l(T @ T_wrist_site.inv(), ss, velocity=1)
            # self.mocap_left.move_l(T @ T_wrist_site.inv(), ss, velocity=0.5)

        # pre insertion pose
        # T_w_hole = get_pose(self.model, self.data, "hole", ObjType.SITE)

        # for i, T in enumerate(self.traj_housing_pick_up):
        #     print(f"{i}/{len(self.hou)}")
        #     # execute the site poses using the mocap
        #     self.T_wrist_tip = self.get_T_wrist_tip()
        #     self.mocap_left.move_l(T @ self.T_wrist_tip, ss, velocity=1)

        # for i, T in enumerate(self.cable_pick_up_traj):
        #     draw.frame(self.scene, T, name=f"2_{i}")

        # self.data.actuator("lh_TH_clamp").ctrl += 0.3
        # self.data.actuator("lh_FF").ctrl += 0.3
        # self.data.actuator("lh_MF").ctrl = self.data.actuator("lh_FF").ctrl - 0.3
        # self.data.actuator("lh_RF").ctrl = self.data.actuator("lh_FF").ctrl - 0.3
        # self.data.actuator("lh_LF").ctrl = self.data.actuator("lh_FF").ctrl - 0.3

        # # move til completely inserted
        # T_w_site = get_pose(self.model, self.data, "pinch_left", ObjType.SITE)
        # T_w_hole = get_pose(self.model, self.data, "hole", ObjType.SITE)
        # # -0.07 as for the hands and connector to not collide
        # dt = np.abs((T_w_site.t - T_w_hole.t)[1]) - 0.07

        # # final_dest = sm.SE3.Ty(-dt) @ (Traj[-1] @ T_wrist_tip.inv())

        # # draw.frame(self.scene, final_dest, name="final dest")

        # self.mocap_left.move_l(
        #     sm.SE3.Ty(-dt) @ (Traj[-1] @ T_wrist_tip.inv()), ss, velocity=0.5
        # )

        # self.insert_done = True

        # # self.mocap_left.move_l()

        # self.mocap_left.move_l(
        #     sm.SE3.Tz(-0.3) @ self.mocap_left.T_world_base, ss, velocity=1
        # )

        self.data.actuator("lh_FF").ctrl = 1.57
        self.data.actuator("lh_MF").ctrl = 2.0
        self.data.actuator("lh_RF").ctrl = 2.0
        self.data.actuator("lh_TH_clamp").ctrl = 1
        sleep(0.7, ss, self.model)

        # align tip of cable with hole in module and insert

        # self.mocap_left.move_l(
        #     sm.SE3.Tz(0.3) @ self.mocap_left.T_world_base, ss, velocity=0.5
        # )
        while not self.ready:
            ss.step()

        T_w_wrist = self.mocap_left.T_world_base
        T_w_tip = self.get_T_w_tip()
        T_wrist_tip = T_w_wrist.inv() @ T_w_tip
        T_w_hole = get_pose(
            self.model, self.data, "han_200A_crimp_module_hole", ObjType.SITE
        )

        T_start = T_w_tip
        T_goal = make_tf(pos=T_w_hole.t + np.array([0, 0.1, 0]), ori=T_w_tip.R)

        Traj = ctraj(T_start, T_goal, 10)

        # print(f"{len(Traj)=}")
        # print(f"{Traj=}")

        for T in Traj:
            # draw.frame(self.scene, T)
            self.mocap_left.move_l(T @ T_wrist_tip.inv(), ss, velocity=0.25)

        # move til completely inserted
        T_w_site = get_pose(self.model, self.data, "pinch_left", ObjType.SITE)
        T_w_hole = get_pose(
            self.model, self.data, "han_200A_crimp_module_hole", ObjType.SITE
        )
        # -0.07 as for the hands and connector to not collide
        dt = np.abs((T_w_site.t - T_w_hole.t)[1]) - 0.07

        # final_dest = sm.SE3.Ty(-dt) @ (Traj[-1] @ T_wrist_tip.inv())

        # draw.frame(self.scene, final_dest, name="final dest")

        self.mocap_left.move_l(
            sm.SE3.Ty(-dt) @ (Traj[-1] @ T_wrist_tip.inv()), ss, velocity=0.25
        )

        # self.open("lh")

        while True:
            ss.step()

    def move_right(self, ss: SimSync) -> None:
        sleep(0.01, ss, self.model)
        # input()
        # for T in self.pick_up_traj:
        # #     draw.frame(self.scene, T)
        # # for T in self.traj_housing_pick_up:
        # #     draw.frame(self.scene, T)

        # # print(f"{len(self.traj_housing_pick_up)=}")

        # # if we assume that self.traj_housing_pick_up is the pose of the grasp site

        # while not self.start:
        #     ss.step()

        # # set_pose(
        # #     self.model,
        # #     self.data,
        # #     "debug_1",
        # #     ObjType.BODY,
        # #     self.traj_housing_pick_down[0],
        # # )
        # # set_pose(
        # #     self.model,
        # #     self.data,
        # #     "debug_2",
        # #     ObjType.BODY,
        # #     self.traj_housing_pick_up[-1],
        # # )

        # # self.traj_housing_pick_up = [self.traj_housing_pick_up[0]]

        # # for i, T in enumerate(self.traj_housing_pick_down):
        # #     draw.frame(self.scene, T, name=f"1_{i}")

        # for i, T in enumerate(self.traj_housing_pick_down):
        #     print(f"{i}/{len(self.traj_housing_pick_down)}")
        #     # execute the site poses using the mocap
        #     self.mocap_right.move_l(T @ self.T_wrist_site.inv(), ss, velocity=1)
        #     # self.mocap_right.move_l(self.T_wrist_site.inv() @ T, ss, velocity=1)

        # # grasp housing

        # self.close_mf("rh")

        # sleep(0.3, ss, self.model)

        # while not self.insert_done:
        #     ss.step()

        # self.mocap_right.move_l(
        #     sm.SE3.Tz(-0.3) @ self.mocap_right.T_world_base, ss, velocity=1
        # )

        # self.open("rh")
        # sleep(0.3, ss, self.model)

        # self.mocap_right.move_l(
        #     sm.SE3.Tz(0.3) @ self.mocap_right.T_world_base, ss, velocity=1
        # )

        T_w_wrist = self.mocap_right.T_world_base
        T_w_site = get_pose(self.model, self.data, "pinch_right", ObjType.SITE)
        T_wrist_site = T_w_wrist.inv() @ T_w_site

        for i, T in enumerate(self.traj_module_hold):
            # for i, T in enumerate(self.traj_housing_pick_up):
            # draw.frame(self.scene, T)
            print(f"{i}/{len(self.traj_module_hold)}")
            # execute the site poses using the mocap
            self.mocap_right.move_l(T @ T_wrist_site.inv(), ss, velocity=1)
            # self.mocap_left.move_l(T @ self.T_wrist_site.inv(), ss, velocity=1)
            # self.mocap_right.move_l(self.T_wrist_site.inv() @ T, ss, velocity=1)

        self.close_mf("rh")
        sleep(1, ss, self.model)

        self.mocap_right.move_l(sm.SE3.Tz(0.05) @ self.mocap_right.T_world_base, ss)

        # correct module pose
        T_w_hole = get_pose(
            self.model, self.data, "han_200A_crimp_module_hole", ObjType.SITE
        )
        T_w_new_hole = make_tf(pos=T_w_hole.t, ori=T_w_hole)
        T_w_wrist = self.mocap_right.T_world_base
        T_wrist_hole = T_w_wrist.inv() @ T_w_hole
        self.mocap_right.move_l(T_w_new_hole @ T_wrist_hole.inv(), ss, velocity=0.5)

        self.ready = True

        while True:
            ss.step()

    def spin(self, ss: SimSync):
        grasp_id = int(self.key_name.split("_")[-1])
        while True:
            # set_pose(
            #     self.model,
            #     self.data,
            #     "debug_2",
            #     ObjType.BODY,
            #     self.get_cable_segment_pose(grasp_id),
            # )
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
            # self.photo.save()
            # save_keyframe(self.model, self.data, "x0", "keyframes/dmp_th_3_10")
            # self.start = True

        if key is glfw.KEY_PERIOD:
            print(
                get_pose(self.model, self.data, "han_200A_crimp_module/", ObjType.JOINT)
            )


if __name__ == "__main__":
    sim = MjSim()
    sim.run(show_left_ui=False, show_right_ui=False)
