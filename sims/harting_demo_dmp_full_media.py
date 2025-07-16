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
from scipy.spatial.transform import Rotation as R

from ctrl.dmp_cartesian.dmp_cartesian import DMPCartesian
from robots import ShadowHand
from robots.inspire_hand import InspireHand
from robots.mocap import Mocap
from sensors.camera.camera import Camera
from sims import BaseSim
from sims.base_sim import SimSync, sleep
from utils import draw
from utils.math import angle, npq2np, rodrigues, rotation_between_vectors
from utils.mj import (
    ContactState,
    ObjType,
    get_bodies_in_contact,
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

        self._model, self._data = self.init()

        # self.threads = [self.move_right]
        self.threads = [self.move_left, self.move_right, self.spin]

        self.mocap_left = Mocap(self.model, self.data, "mocap_left")
        self.mocap_right = Mocap(self.model, self.data, "mocap_right")

        self.rh56dftp_2l = InspireHand(
            self.model, self.data, type=InspireHand.Type.LEFT, name="RH56DFTP_2L"
        )
        self.rh56dftp_2r = InspireHand(
            self.model, self.data, type=InspireHand.Type.RIGHT, name="RH56DFTP_2R"
        )

        self.FAST = 2
        self.SLOW = 0.5
        self.ready = False
        self._pick_up_cable_done = False
        self._insert_cable_done_housing = False
        self.begin = False
        self.node_id = 12
        # self.node_id = 10
        self.aligned_house = False
        self.aligned_cable = False
        self.housing_inserted = False
        self.contine = False

        self.photo = Camera(self.model, self.data, "photo", width=1920, height=1080)

        cable_path = (
            Path(__file__).parent.parent
            / "data/demo/marker_data_20250609_160536-part-1.csv"
        )

        self.pick_up_demo_path = (
            Path(__file__).parent.parent / "data/tmp/dmp_demo_data.csv"
        )

        # get trajectory to pick up housing

        cut = 11

        self.housing_pick_up_traj_down = self.get_housing_pick_up_traj(
            self.pick_up_demo_path, normalize=True, up=False
        )[cut:]
        self.cable_pick_up_traj_down = self.get_cable_pick_up_traj(
            self.pick_up_demo_path, normalize=True, up=False
        )[cut:]

        T_w_site_left = get_pose(self.model, self.data, "pinch_left", ObjType.SITE)
        T_w_site_right = get_pose(self.model, self.data, "pinch_right", ObjType.SITE)
        T_w_housing = get_pose(self.model, self.data, "han_eco_mod_6", ObjType.BODY)

        self.T_wrist_site_left = self.mocap_left.T_world_base.inv() @ T_w_site_left
        self.T_wrist_site_right = self.mocap_right.T_world_base.inv() @ T_w_site_right

        # [0.51858343 0.18295774 1.24400022]
        # [-0.50421885 -0.53003065  0.35025912  0.58493539]
        # [ 0.51857172 -0.18296634  1.24409644]
        # [ 0.50414514 -0.53007645 -0.3504171   0.5848628 ]

        self.T_w_left_0 = make_tf(
            pos=[0.51858343, 0.18295774, 1.24400022],
            ori=[-0.50421885, -0.53003065, 0.35025912, 0.58493539],
        )
        self.T_w_right_0 = make_tf(
            pos=[0.51857172, -0.18296634, 1.24409644],
            ori=[0.50414514, -0.53007645, -0.3504171, 0.5848628],
        )

    def replay(self, ss: SimSync) -> None:
        for T in self.cable_pick_up_traj_down:
            draw.frame(self.scene, T)
            self.mocap_left.move_l(T, ss)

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

    def get_cable_pick_up_traj(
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
            sm.SE3.Tz(0.15) @ T @ sm.SE3.Rx(np.pi / 2.2) for T in housing_pick_up_traj
        ]

        return housing_pick_up_traj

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

        # scene
        scene = mj.MjSpec().from_file(
            str(_MJ_SIM / "assets/props/string_scene_stiff.xml")
        )

        # place string as intended
        string: mj.MjsBody = scene.body("string:B_first")

        string.pos = [0.7, 0, 1.01]
        # string.pos = [0.7, 0, 1.2]
        # string.pos = [0.6, 0, 1.2]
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

        # humanoid specs
        humanoid = mj.MjSpec().from_file(
            str(
                _MJ_SIM
                / "assets/neura_3/humanoid_models-devel-neura_4ne1_g3_V1/neura_4ne1_g3_V1/neura_4ne1_g3_V1_fixed_v2.xml"
                # / "assets/neura_3/humanoid_models-devel-neura_4ne1_g3_V1/neura_4ne1_g3_V1/neura_4ne1_g3_V1_fixed.xml"
            )
        )

        # right and left hand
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

        pr, pl = None, None

        # attach hands to wrists of humanoid
        for b in humanoid.bodies:
            b: mj.MjsBody = b
            if b.name == "right_attachment":
                f = b.add_frame(pos=[-0.02, 0, 0])
                f.attach_body(right_hand.worldbody.first_body())
            if b.name == "left_attachment":
                f = b.add_frame(pos=[-0.02, 0, 0])
                f.attach_body(left_hand.worldbody.first_body())

        # attach new humanoid model to world
        world_frame = scene.worldbody.add_frame(name="humanoid", pos=[0, 0, 0])
        world_frame.attach_body(humanoid.worldbody.first_body())

        # build table
        table = scene.worldbody.add_body(name="table", pos=[0.8, 0, 0.5])
        table.add_geom(
            name="table",
            type=mj.mjtGeom.mjGEOM_BOX,
            size=[0.5, 1, 0.5],
            solref=[0.000001, 1],
            friction=[0.01, 0.01, 0.01],
        )

        # attach han eco mod 6
        han_eco_mod_6 = mj.MjSpec().from_file(
            str(_MJ_SIM / "assets/HARTING/han_eco_mod_6.xml")
        )
        b_han_eco_mod_6: mj.MjsBody = han_eco_mod_6.body("han_eco_mod_6")
        han_eco_mod_6_frame = scene.worldbody.add_frame(
            name="han_eco_mod_6",
            pos=[0.5, -0.4, 1.03],
            # pos=[0.5, -0.4, 1.1],
            # name="han_eco_mod_6", pos=[0.7, -0.4, 1.4]
        )
        b_han_eco_mod_6.add_freejoint(name="han_eco_mod_6/")
        han_eco_mod_6_frame.attach_body(b_han_eco_mod_6)

        # build debug mocap objects
        for i in range(1, 3):
            debug = scene.worldbody.add_body(name=f"debug_{i}", mocap=True)
            debug.add_geom(
                name=f"debug_{i}",
                size=[0.015, 0.015, 0.015],
                pos=[0, 0, 0],
                contype=0,
                conaffinity=0,
                rgba=[0, 1, 0, 1],
            )
            debug.add_site(name=f"debug_{i}")

        # # <camera pos="1.533 -0.095 1.352" xyaxes="-0.010 1.000 -0.000 -0.081 -0.001 0.997"/>
        scene.worldbody.add_camera(
            name="photo",
            pos=[1.533, -0.095, 1.352],
            xyaxes=[-0.010, 1.000, -0.000, -0.081, -0.001, 0.997],
            resolution=[1920, 1080],
        )

        scene.visual.global_.offheight = 2000
        scene.visual.global_.offwidth = 2000

        # keyframes = mj.MjSpec().from_file(str(_MJ_SIM / "keyframes/dmp"))

        # key: mj.MjsKey = keyframes.keys[0]

        # scene.add_key(
        #     name=key.name,
        #     qpos=key.qpos,
        #     qvel=key.qvel,
        #     ctrl=key.ctrl,
        #     mpos=key.mpos,
        #     mquat=key.mquat,
        # )

        # <camera pos="1.083 -0.276 1.366" xyaxes="0.722 0.692 -0.000 -0.214 0.223 0.951"/>

        scene.worldbody.add_camera(
            name="video",
            pos=[1.083, -0.276, 1.366],
            xyaxes=[0.722, 0.692, -0.000, -0.214, 0.223, 0.951],
        )

        # Create model and data
        m = scene.compile()
        d = mj.MjData(m)
        mj.mj_step(m, d)

        # now that the simulation has been initialized we need to place the
        # mocap objects in the wrists and weld them together

        # mocap_objects
        scene = mk_mocap(
            scene,
            "mocap_right",
            pos=d.body("right_attachment").xpos,
            group=4,
            # scene, "mocap_right", pos=[0.00588826, -0.24076581, 0.88430518], group=4
        )
        scene = mk_mocap(
            scene,
            "mocap_left",
            pos=d.body("left_attachment").xpos,
            group=4,
            # scene, "mocap_left", pos=[0.00588826, 0.24076581, 0.88430518], group=4
        )

        # equality welds
        scene.add_equality(
            name="weld_left_hand",
            type=mj.mjtEq.mjEQ_WELD,
            objtype=mj.mjtObj.mjOBJ_BODY,
            name1="mocap_left",
            name2="left_attachment",
            # name2="left_wrist_x",
            data=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            # solref=[0.0000000000001, 1],
            solimp=[0.9, 0.99, 1e-6, 0.1, 1],
            solref=[1e-8, 1],
        )
        scene.add_equality(
            name="weld_right_hand",
            type=mj.mjtEq.mjEQ_WELD,
            objtype=mj.mjtObj.mjOBJ_BODY,
            name1="mocap_right",
            # name2="right_wrist_x",
            name2="right_attachment",
            data=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            # solref=[0.0000000000001, 1],
            solimp=[0.9, 0.99, 1e-6, 0.1, 1],
            solref=[1e-8, 1],
        )

        # Step once to compute poses
        m, d = scene.recompile(m, d)
        mj.mj_step(m, d)

        obj = mj.MjSpec().from_file(
            str(_MJ_SIM / "assets/HARTING/han_200A_crimp_module_big.xml")
        )
        obj_body: mj.MjsBody = obj.worldbody.first_body()
        obj_body.pos = [1, 1, 1]
        obj_body.add_freejoint(name=f"{obj.modelname}/")
        attachment_frame = scene.worldbody.add_frame(pos=[0, -1, 2])
        attachment_frame.attach_body(obj_body)

        m, d = scene.recompile(m, d)
        mj.mj_step(m, d)

        T_w_module = sm.SE3.Trans(0.4, -0.2, 1.03) @ sm.SE3.Rx(np.pi / 2)
        set_pose(
            m,
            d,
            "han_200A_crimp_module/",
            ObjType.JOINT,
            sm.SE3(T_w_module),
        )
        d.joint("han_200A_crimp_module/").qvel = np.zeros(6)

        return m, d

    def open(self, hand: str = "rh") -> None:
        self.data.actuator(f"{hand}_FF").ctrl = 0
        self.data.actuator(f"{hand}_MF").ctrl = 0
        self.data.actuator(f"{hand}_RF").ctrl = 0
        self.data.actuator(f"{hand}_LF").ctrl = 0
        self.data.actuator(f"{hand}_TH_radial").ctrl = 1.3
        self.data.actuator(f"{hand}_TH_clamp").ctrl = 0

    def close(self, hand: str = "rh") -> None:
        self.data.actuator(f"{hand}_FF").ctrl = 1.2
        self.data.actuator(f"{hand}_TH_radial").ctrl = 1.3
        self.data.actuator(f"{hand}_TH_clamp").ctrl = 0.45

    def close_mf(self, hand: str = "rh") -> None:
        self.data.actuator(f"{hand}_FF").ctrl = 0
        self.data.actuator(f"{hand}_MF").ctrl = 1.57
        self.data.actuator(f"{hand}_RF").ctrl = 0
        self.data.actuator(f"{hand}_TH_clamp").ctrl = 0.5

    def _pick_up_cable(self, ss: SimSync, node_id: int) -> None:
        T_w_site_left = get_pose(self.model, self.data, "pinch_left", ObjType.SITE)
        T_w_cable = self.get_cable_segment_pose(node_id)

        # draw.frame(self.scene, T_w_cable)

        # Get the cable's z-axis in world frame
        cable_z_axis = T_w_cable.R[:, 2]

        # Get the site's x-axis in world frame
        site_x_axis = T_w_site_left.R[:, 0]

        # Determine whether to align with +z or -z of cable (whichever is closer)
        if np.dot(site_x_axis, -cable_z_axis) > np.dot(site_x_axis, cable_z_axis):
            target_axis = -cable_z_axis
        else:
            target_axis = cable_z_axis

        theta = angle(target_axis, site_x_axis)  # degrees
        # print(f"{45=}")
        # theta = 45
        Rz = R.from_euler("z", theta, degrees=True).as_matrix()

        # New rotation: Rz * RA
        RA_new = Rz @ T_w_site_left.R @ sm.SE3.Rx(-8, unit="deg").R
        # RA_new = Rz @ T_w_site_left.R @ sm.SE3.Rx(-10, unit="deg").R
        # RA_new = Rz @ T_w_site_left.R

        # New SE(3) matrix
        T_new = make_tf(
            pos=(sm.SE3.Tz(0.0) @ sm.SE3.Tx(-0.01) @ T_w_cable).t, ori=RA_new
        )
        # T_new = make_tf(
        #     pos=(sm.SE3.Tz(0.005) @ T_w_cable).t, ori=RA_new
        # )
        # draw.frame(self.scene, T_new, name="new")

        # draw.frame(self.scene, T_new @ self.T_wrist_site_left.inv(), name="goal")
        (
            dmp_cable_pick_up,
            traj_cable_pick_up,
            info_cable_pick_up,
        ) = self._dmp(
            self.cable_pick_up_traj_down,
            new_start=T_w_site_left,
            new_goal=T_new,
            # new_goal=make_tf(
            #     # pos=(T_w_cable).t,
            #     pos=(sm.SE3.Tz(0.01) @ sm.SE3.Tx(0.02) @ T_w_cable).t,
            #     ori=(T_w_left_wrist_new).R,
            #     # ori=(T_w_site_left).R,
            # ),
        )
        self.data.actuator("lh_TH_radial").ctrl = 1.57

        for T in traj_cable_pick_up:
            self.mocap_left.move_l(T @ self.T_wrist_site_left.inv(), ss, velocity=1)

        # self.close("lh")
        # self.data.actuator("lh_FF").ctrl = 2
        self.data.actuator("lh_FF").ctrl = 1.57
        # self.data.actuator("lh_MF").ctrl = 2
        self.data.actuator("lh_MF").ctrl = 1.57
        self.data.actuator("lh_RF").ctrl = 1
        self.data.actuator("lh_LF").ctrl = 1
        # self.data.actuator("lh_LF").ctrl = 2.0
        self.data.actuator("lh_TH_clamp").ctrl = 3
        # self.data.actuator("lh_TH_clamp").ctrl = 0.7
        self.data.actuator("lh_TH_radial").ctrl = 1.57
        # self.data.actuator("lh_TH_radial").ctrl = 1.57

        sleep(1, ss, self.model)
        self.data.actuator("lh_FF").ctrl = 2
        self.data.actuator("lh_MF").ctrl = 2
        self.data.actuator("lh_RF").ctrl = 2.5
        self.data.actuator("lh_LF").ctrl = 2.5
        # self.data.actuator("lh_RF").ctrl = 3
        # self.data.actuator("lh_LF").ctrl = 3
        self.mocap_left.move_l(
            sm.SE3.Tz(0.03) @ sm.SE3.Tx(-0.03) @ self.mocap_left.T_world_base, ss
        )

    def _pick_up_han_eco_mod_6(self, ss: SimSync) -> None:
        T_w_site_right = get_pose(self.model, self.data, "pinch_right", ObjType.SITE)
        T_w_housing = get_pose(self.model, self.data, "han_eco_mod_6", ObjType.GEOM)

        (
            dmp_housing_pick_up,
            traj_housing_pick_up,
            info_housing_pick_up,
        ) = self._dmp(
            self.housing_pick_up_traj_down,
            new_start=T_w_site_right,
            new_goal=make_tf(
                pos=(sm.SE3.Tz(0.02) @ T_w_housing @ sm.SE3.Ty(-0.02)).t,
                ori=(T_w_site_right @ sm.SE3.Rz(-30, unit="deg")).R,
                # ori=(T_w_site_right @ sm.SE3.Rz(30, unit="deg")).R,
            ),
        )
        self.data.actuator("rh_TH_radial").ctrl = 1.57
        self.data.actuator("rh_TH_clamp").ctrl = 0
        for T in traj_housing_pick_up:
            # draw.frame(self.scene, T)
            self.mocap_right.move_l(T @ self.T_wrist_site_right.inv(), ss, velocity=1)

        # self.close("rh")
        self.data.actuator("rh_TH_radial").ctrl = 1.57
        self.data.actuator("rh_FF").ctrl = 1.57
        self.data.actuator("rh_MF").ctrl = 0
        self.data.actuator("rh_MF").ctrl = 1.57
        self.data.actuator("rh_RF").ctrl = 0
        self.data.actuator("rh_TH_clamp").ctrl = 0.6
        sleep(0.75, ss, self.model)

        self.mocap_right.move_l(sm.SE3.Tz(0.05) @ self.mocap_right.T_world_base, ss)

        # for T in traj_housing_pick_up[::-1]:
        #     # draw.frame(self.scene, T)
        #     self.mocap_right.move_l(T @ self.T_wrist_site_right.inv(), ss, velocity=1)
        return

    def _pick_up_cable_2(self, ss: SimSync, node_id: int) -> None:
        T_w_site_left = get_pose(self.model, self.data, "pinch_left", ObjType.SITE)
        T_w_cable = self.get_cable_segment_pose(node_id)

        # draw.frame(self.scene, T_w_cable)

        # Get the cable's z-axis in world frame
        cable_z_axis = T_w_cable.R[:, 2]

        # Get the site's x-axis in world frame
        site_x_axis = T_w_site_left.R[:, 0]

        # Determine whether to align with +z or -z of cable (whichever is closer)
        if np.dot(site_x_axis, -cable_z_axis) > np.dot(site_x_axis, cable_z_axis):
            target_axis = -cable_z_axis
        else:
            target_axis = cable_z_axis

        theta = angle(target_axis, site_x_axis)  # degrees
        # print(f"{45=}")
        # theta = 45
        Rz = R.from_euler("z", theta, degrees=True).as_matrix()

        # New rotation: Rz * RA
        RA_new = Rz @ T_w_site_left.R @ sm.SE3.Rx(-10, unit="deg").R

        # New SE(3) matrix
        T_new = make_tf(pos=(sm.SE3.Tz(-0.01) @ T_w_cable).t, ori=RA_new)
        # draw.frame(self.scene, T_new, name="new")

        # draw.frame(self.scene, T_new @ self.T_wrist_site_left.inv(), name="goal")
        (
            dmp_cable_pick_up,
            traj_cable_pick_up,
            info_cable_pick_up,
        ) = self._dmp(
            self.cable_pick_up_traj_down,
            new_start=T_w_site_left,
            new_goal=T_new,
            # new_goal=make_tf(
            #     # pos=(T_w_cable).t,
            #     pos=(sm.SE3.Tz(0.01) @ sm.SE3.Tx(0.02) @ T_w_cable).t,
            #     ori=(T_w_left_wrist_new).R,
            #     # ori=(T_w_site_left).R,
            # ),
        )
        for T in traj_cable_pick_up:
            self.mocap_left.move_l(T @ self.T_wrist_site_left.inv(), ss, velocity=1)

        # self.close("lh")
        self.data.actuator("lh_FF").ctrl = 1.7
        # self.data.actuator("lh_FF").ctrl = 1.57
        self.data.actuator("lh_MF").ctrl = 1.7
        # self.data.actuator("lh_MF").ctrl = 1.57
        # self.data.actuator("lh_RF").ctrl = 1
        # self.data.actuator("lh_LF").ctrl = 1
        # self.data.actuator("lh_LF").ctrl = 2.0
        self.data.actuator("lh_TH_clamp").ctrl = 3.14
        # self.data.actuator("lh_TH_clamp").ctrl = 0.7
        self.data.actuator("lh_TH_radial").ctrl = 1.57

        sleep(0.7, ss, self.model)
        self.data.actuator("lh_TH_clamp").ctrl = 3
        self.data.actuator("lh_FF").ctrl = 2.5
        self.data.actuator("lh_MF").ctrl = 2.5
        # self.data.actuator("lh_RF").ctrl = 2
        # self.data.actuator("lh_LF").ctrl = 2
        # self.data.actuator("lh_RF").ctrl = 3
        # self.data.actuator("lh_LF").ctrl = 3
        self.mocap_left.move_l(
            sm.SE3.Tz(0.03) @ sm.SE3.Tx(-0.03) @ self.mocap_left.T_world_base, ss
        )
        return
        # T_w_site_left = get_pose(self.model, self.data, "pinch_left", ObjType.SITE)
        # T_w_housing = get_pose(self.model, self.data, "han_eco_mod_6", ObjType.GEOM)

        # (
        #     dmp_housing_pick_up,
        #     traj_housing_pick_up,
        #     info_housing_pick_up,
        # ) = self._dmp(
        #     self.housing_pick_up_traj_down,
        #     new_start=T_w_site_left,
        #     new_goal=make_tf(
        #         pos=(T_w_housing).t,
        #         # pos=(sm.SE3.Tz(0.01) @ sm.SE3.Ty(0.01) @ T_w_housing).t,
        #         ori=T_w_site_left.R,
        #     ),
        # )
        # for T in traj_housing_pick_up:
        #     # draw.frame(self.scene, T)
        #     self.mocap_left.move_l(T @ self.T_wrist_site_left.inv(), ss, velocity=1)

        # # self.close("rh")
        # self.data.actuator("lh_FF").ctrl = 0
        # self.data.actuator("lh_MF").ctrl = 1.57
        # self.data.actuator("lh_RF").ctrl = 0
        # self.data.actuator("lh_TH_clamp").ctrl = 1
        # self.data.actuator("lh_TH_radial").ctrl = 1.5
        # sleep(1, ss, self.model)

        # self.mocap_left.move_l(sm.SE3.Tz(0.03) @ self.mocap_left.T_world_base, ss)

        # # for T in traj_housing_pick_up[::-1]:
        # #     # draw.frame(self.scene, T)
        # #     self.mocap_right.move_l(T @ self.T_wrist_site_right.inv(), ss, velocity=1)
        # return
        return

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

    def _pick_up_module(self, ss: SimSync) -> None:
        # pose of housing
        T_w_module = self.get_T_w_module() @ sm.SE3.Tx(0.01)
        # assert self.node_id - 5 > 0, "OBS, you dont have enough cable to grasp on the other side of the housing"
        T_w_site = get_pose(self.model, self.data, "pinch_right", ObjType.SITE)
        T_w_wrist = self.mocap_right.T_world_base
        T_wrist_site = T_w_wrist.inv() @ T_w_site

        self.mocap_right.move_l(self.T_w_right_0, ss)
        self.mocap_right.move_l(
            make_tf(pos=(sm.SE3.Tz(0.1) @ T_w_module).t, ori=T_w_site.R)
            # make_tf(pos=(sm.SE3.Tz(0.1) @ T_w_module).t, ori=T_w_site.R)
            @ self.T_wrist_site_right.inv(),
            ss,
        )

        (
            dmp_module_hold,
            traj_module_hold,
            info_module_hold,
        ) = self._dmp(
            self.housing_pick_up_traj_down,
            new_start=get_pose(self.model, self.data, "pinch_right", ObjType.SITE),
            new_goal=make_tf(
                pos=(sm.SE3.Tz(0.0) @ T_w_module @ sm.SE3.Tz(0.02)).t,
                ori=T_w_site.R,
            )
            @ sm.SE3.Rz(0, unit="deg"),
            # @ sm.SE3.Rz(-45, unit="deg"),
        )
        for i, T in enumerate(traj_module_hold):
            # for i, T in enumerate(self.traj_housing_pick_up):
            print(f"{i}/{len(traj_module_hold)}")
            # execute the site poses using the mocap
            self.mocap_right.move_l(T @ T_wrist_site.inv(), ss, velocity=1)
        self.close_mf("rh")
        sleep(1, ss, self.model)

    def pinch(self, hand: InspireHand) -> None:
        hand_type = "lh" if hand._type == "left" else "rh"

        self.data.actuator(f"{hand_type}_FF").ctrl = 1.6
        self.data.actuator(f"{hand_type}_TH_clamp").ctrl = 0.8
        self.data.actuator(f"{hand_type}_TH_radial").ctrl = 1

    def _dmp(
        self,
        Traj: List[sm.SE3],
        new_start: sm.SE3 = None,
        new_goal: sm.SE3 = None,
    ):
        # define dmp
        dmp = DMPCartesian(n_bfs=50, alpha=40, roto_dilatation=True)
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

    def get_T_w_tip(self) -> sm.SE3:
        return get_pose(self.model, self.data, "string:B_first", ObjType.BODY)

    def get_T_w_housing(self) -> sm.SE3:
        return get_pose(self.model, self.data, "han_eco_mod_6/", ObjType.JOINT)

    def get_T_w_module(self) -> sm.SE3:
        return get_pose(self.model, self.data, "han_200A_crimp_module/", ObjType.JOINT)

    def _align_housing(self, ss: SimSync) -> None:
        # correct han eco mod 6 pose
        T_w_hole = get_pose(self.model, self.data, "hole", ObjType.SITE)
        T_w_new_hole = make_tf(pos=T_w_hole.t)
        T_w_wrist = self.mocap_right.T_world_base
        T_wrist_hole = T_w_wrist.inv() @ T_w_hole
        self.mocap_right.move_l(T_w_new_hole @ T_wrist_hole.inv(), ss, velocity=0.5)
        # self.mocap_right.move_l(T_w_new_hole @ T_wrist_hole.inv(), ss, velocity=0.5)

    def _align_cable(self, ss: SimSync) -> None:
        T_w_hole = self.get_T_w_tip()
        T_w_new_hole = make_tf(pos=T_w_hole.t)
        T_w_wrist = self.mocap_left.T_world_base
        T_wrist_hole = T_w_wrist.inv() @ T_w_hole
        self.mocap_left.move_l(T_w_new_hole @ T_wrist_hole.inv(), ss, velocity=0.25)

    def _align_module(self, ss: SimSync) -> None:
        T_w_hole = get_pose(
            self.model, self.data, "han_200A_crimp_module_hole", ObjType.SITE
        )

        # Get the module's current y-axis in world frame
        module_y_axis = T_w_hole.R[:, 1]
        world_y_axis = np.array([0, 1, 0])

        # Compute rotation to align module y-axis with world y-axis
        R_align = rotation_between_vectors(module_y_axis, world_y_axis)

        # Create new transform with aligned orientation but same position
        T_w_new_hole = sm.SE3.Rt(R=R_align @ T_w_hole.R, t=T_w_hole.t)

        T_w_wrist = self.mocap_right.T_world_base
        T_wrist_hole = T_w_wrist.inv() @ T_w_new_hole
        self.mocap_right.move_l(T_w_new_hole @ T_wrist_hole.inv(), ss, velocity=0.5)

    def _insert_cable_housing(self, ss: SimSync) -> None:
        # Get current poses

        for _ in range(2):
            T_w_s = get_pose(
                self.model, self.data, "hole", ObjType.SITE
            )  # World frame to site
            T_w_tip = self.get_T_w_tip()
            T_w_m = self.mocap_right.T_world_base  # Current mocap pose in world frame

            # We want to move the site to the position of the last string body, keeping site's orientation
            # So the new site position should be T_w_last's position but with original site orientation

            # Create target site pose: position from last string body, orientation from original site
            T_w_target_site = sm.SE3.Rt(t=T_w_tip.t, R=T_w_s.R)

            # Now we need to calculate what mocap pose would result in this site pose
            # Assuming the site's pose relative to mocap is fixed (T_m_s)
            T_m_s = T_w_m.inv() @ T_w_s  # Current mocap to site transform

            # The target mocap pose that would put the site at T_w_target_site is:
            T_w_target_mocap = T_w_target_site @ T_m_s.inv()

            # Move the mocap to achieve the desired site position
            self.mocap_right.move_l(
                sm.SE3.Ty(-self.node_id * 0.01) @ T_w_target_mocap, ss
            )
        print("readying...")
        print("ready...")

        sleep(0.15, ss, self.model)

        print("closing in...")
        self.mocap_right.move_l(
            sm.SE3.Ty(self.node_id * 0.01)  # alignment
            # @ sm.SE3.Tz(0.01)  # this is because the cable tends to bend
            @ self.mocap_right.T_world_base,
            # sm.SE3.Ty(0.22) @ sm.SE3.Tz(0.01) @ self.mocap_right.T_world_base,
            ss,
            velocity=0.25,
        )

        # get site pose of other hand
        # T_w_site_left = get_pose(self.model, self.data, "pinch_left", ObjType.SITE)
        T_w_target = sm.SE3.Ty(-0.07) @ self.get_cable_segment_pose(self.node_id)

        T_w_site_right = get_pose(self.model, self.data, "pinch_right", ObjType.SITE)

        T_w_site_insert = make_tf(
            pos=T_w_target.t,
            ori=T_w_site_right.R,
            # pos=T_w_target.t, ori=T_w_site_right.R @ sm.SE3.Ry(-20, unit="deg")
        )

        self.mocap_right.move_l(
            T_w_site_insert @ self.T_wrist_site_right.inv(),
            # sm.SE3.Ty(self.node_id * 0.01) @ self.mocap_right.T_world_base,
            # sm.SE3.Ty(0.22) @ sm.SE3.Tz(0.01) @ self.mocap_right.T_world_base,
            ss,
            velocity=0.25,
        )

        print("done...")

        self._insert_cable_done_housing = True

    def _insert_cable_module(self, ss: SimSync) -> None:
        T_w_wrist = self.mocap_left.T_world_base
        T_w_tip = self.get_T_w_tip()
        T_wrist_tip = T_w_wrist.inv() @ T_w_tip
        T_w_hole = get_pose(
            self.model, self.data, "han_200A_crimp_module_hole", ObjType.SITE
        )

        T_start = T_w_tip
        T_goal = make_tf(
            pos=T_w_hole.t + np.array([0, self.node_id * 0.01, 0]), ori=T_w_tip.R
        )

        Traj = ctraj(T_start, T_goal, 10)

        for T in Traj:
            # draw.frame(self.scene, T)
            self.mocap_left.move_l(T @ T_wrist_tip.inv(), ss, velocity=0.25)

        # move til completely inserted
        T_w_site = get_pose(self.model, self.data, "pinch_left", ObjType.SITE)
        T_w_hole = get_pose(
            self.model, self.data, "han_200A_crimp_module_hole", ObjType.SITE
        )
        # -0.07 as for the hands and connector to not collide
        dt = np.abs(np.linalg.norm(T_w_site.t - T_w_hole.t)) * 0.5
        print(np.abs(np.linalg.norm(T_w_site.t - T_w_hole.t)))
        print(np.linalg.norm(T_w_site.t - T_w_hole.t))
        print(T_w_site.t - T_w_hole.t)

        # final_dest = sm.SE3.Ty(-dt) @ (Traj[-1] @ T_wrist_tip.inv())

        # draw.frame(self.scene, final_dest, name="final dest")

        self.mocap_left.move_l(
            sm.SE3.Ty(-dt) @ (Traj[-1] @ T_wrist_tip.inv()), ss, velocity=0.25
        )

    def move_left(self, ss: SimSync) -> None:
        while not self.begin:
            print(self.data.time)
            self.data.body("han_200A_crimp_module").cvel = np.zeros(6)

            if self.data.time > 0.5:
                self.begin = True
            ss.step()
        # set the state of the simulation to humanoid with hands over table
        print("[PROGRESS left]: Init start")
        self._set_x1_left(ss)
        # self.T_w_left_0 = self._set_x1_left(ss)
        print("[PROGRESS left]: Init done")

        # while not self.contine:
        #     ss.step()

        def _get_cable_pick_up_traj(
            path: Union[str, Path], normalize: bool = True, up: bool = False
        ) -> list[sm.SE3]:
            # get normalized traj
            housing_pick_up_traj = self.get_traj(path, normalize=normalize)

            if not up:
                housing_pick_up_traj = housing_pick_up_traj[
                    : int(len(housing_pick_up_traj) / 2)
                ]
            else:
                housing_pick_up_traj = housing_pick_up_traj[
                    int(len(housing_pick_up_traj) / 2) : int(
                        len(housing_pick_up_traj) / 2
                    )
                    + int(len(housing_pick_up_traj) / 4)
                ]

            # current wrist pose in world frame
            T_w_wrist = self.mocap_left.T_world_base

            T_w_site = get_pose(self.model, self.data, "pinch_left", ObjType.SITE)

            # transform trajectory into current hand pose
            housing_pick_up_traj = [T_w_wrist @ T for T in housing_pick_up_traj]

            # return housing_pick_up_traj
            # transform from wrist to pick up site
            T_wrist_site = T_w_site.inv() @ T_w_wrist

            # trajectory of site in world frame
            housing_pick_up_traj = [
                T_wrist_site.inv() @ T for T in housing_pick_up_traj
            ]
            # dt
            # T_d_s = housing_pick_up_traj[0].inv() @ T_w_site
            # housing_pick_up_traj = [T @ T_d_s for T in housing_pick_up_traj]

            T0 = housing_pick_up_traj[-1]

            housing_pick_up_traj = [
                sm.SE3.Tx(-0.18)
                @ sm.SE3.Tz(-0.025)
                @ T0
                @ sm.SE3.Rz(np.pi / 2)
                @ T0.inv()
                @ T
                @ sm.SE3.Ry(np.pi / 4)
                @ sm.SE3.Rx(3, unit="deg")
                @ sm.SE3.Rz(5, unit="deg")
                for T in housing_pick_up_traj
            ]

            # # lift up and rotate
            # housing_pick_up_traj = [
            #     sm.SE3.Tz(0.15) @ T @ sm.SE3.Rx(np.pi / 2.2)
            #     for T in housing_pick_up_traj
            # ]

            return housing_pick_up_traj

        print("[PROGRESS left]: Init cable pick up start")
        # def replay(self, ss: SimSync) -> None:
        # for i, T in enumerate(self.cable_pick_up_traj_down):
        #     # draw.frame(self.scene, T @ self.T_wrist_site_left.inv(), name=f"a_{i}")
        #     # draw.frame(self.scene, T, name=f"b_{i}")
        #     # draw.frame(self.scene, self.mocap_left.T_world_base @ T, name=f"c_{i}")
        #     # draw.frame(self.scene, T @ self.mocap_left.T_world_base, name=f"d_{i}")
        #     # draw.frame(
        #     #     self.scene,
        #     #     self.mocap_left.T_world_base @ T @ self.T_wrist_site_left.inv(),
        #     #     name=f"e_{i}",
        #     # )
        #     draw.frame(
        #         self.scene,
        #         sm.SE3.Rz(np.pi)
        #         @ sm.SE3.Trans(-0.1, -0.2, 0.05)
        #         @ self.mocap_left.T_world_base
        #         @ T
        #         @ self.T_wrist_site_left.inv(),
        #         name=f"f_{i}",
        #     )
        # return

        Traj = _get_cable_pick_up_traj(self.pick_up_demo_path)

        self.data.actuator("lh_TH_radial").ctrl = 1.57
        for T in Traj:
            # draw.frame(self.scene, T)
            # self.mocap_left.move_l(Ti, ss)
            self.mocap_left.move_l(T @ self.T_wrist_site_left.inv(), ss, velocity=1)
            # input()
            # self.close("lh")
        # self.data.actuator("lh_FF").ctrl = 2
        self.data.actuator("lh_FF").ctrl = 1.57
        # self.data.actuator("lh_MF").ctrl = 2
        self.data.actuator("lh_MF").ctrl = 1.57
        self.data.actuator("lh_RF").ctrl = 1.57
        self.data.actuator("lh_LF").ctrl = 1.57
        # self.data.actuator("lh_LF").ctrl = 2.0
        self.data.actuator("lh_TH_clamp").ctrl = 3
        # self.data.actuator("lh_TH_clamp").ctrl = 0.7
        self.data.actuator("lh_TH_radial").ctrl = 1.57
        # self.data.actuator("lh_TH_radial").ctrl = 1.57

        sleep(1, ss, self.model)

        for T in Traj[::-1]:
            # draw.frame(self.scene, T)
            # self.mocap_left.move_l(Ti, ss)
            self.mocap_left.move_l(T @ self.T_wrist_site_left.inv(), ss, velocity=1)

        # self._pick_up_cable(ss, self.node_id)
        print("[PROGRESS left]: Init cable pick up done")

        while True:
            ss.step()

        while not self.aligned_house:
            ss.step()

        self.aligned_cable = True

        while not self.housing_inserted:
            ss.step()

        self.open("lh")

        sleep(0.5, ss, self.model)

        # reset
        self.mocap_left.move_l(self.T_w_left_0, ss, velocity=0.25)

        self._pick_up_cable_2(ss, 3)
        # self._pick_up_cable(ss, self.node_id - 7)

        while True:
            ss.step()

    def move_right(self, ss: SimSync) -> None:
        input()
        while not self.begin:
            ss.step()
        print("[PROGRESS right]: Init start")
        self._set_x1_right(ss)
        # self.T_w_right_0 = self._set_x1_right(ss)
        print("[PROGRESS right]: Init done")

        while True:
            ss.step()
        print("[PROGRESS right]: HAN ECO MOD 6 pick up start")
        self._pick_up_han_eco_mod_6(ss)
        print("[PROGRESS right]: HAN ECO MOD 6 pick up done")

        print("[PROGRESS right]: Align housing start")
        self._align_housing(ss)
        print("[PROGRESS right]: Align housing done")

        self.aligned_house = True

        while not self.aligned_cable:
            ss.step()
        print("[PROGRESS left]: inserting cable init")
        self._insert_cable_housing(ss)
        print("[PROGRESS left]: inserting cable done")

        self.housing_inserted = True

        self.open("rh")

        # reset
        self.mocap_right.move_l(self.T_w_right_0, ss, velocity=0.25)

        self._pick_up_module(ss)

        self.mocap_right.move_l(self.T_w_right_0, ss, velocity=0.25)

        # → insert module over cable
        self._insert_cable_module(ss)

        while True:
            ss.step()

    def spin(self, ss: SimSync):
        while True:
            # set_pose(
            #     self.model,
            #     self.data,
            #     "debug_2",
            #     ObjType.BODY,
            #     self.get_cable_segment_pose(self.node_id),
            # )
            ss.step()

    def _set_x1_left(self, ss: SimSync):
        sleep(0.01, ss, self.model)
        T_w_left_shoulder = get_pose(
            self.model, self.data, "left_shoulder_y", ObjType.BODY
        )
        T_w_left_wrist = get_pose(
            self.model, self.data, "left_attachment", ObjType.BODY
        )
        T_w_left_shoulder_z = get_pose(
            self.model, self.data, "left_shoulder_z", ObjType.BODY
        )

        Traj = []
        for theta in np.linspace(0, 1.2, 10):
            # for theta in np.linspace(0, 1.57, 10):
            # for theta in np.linspace(0, 1.57, 10):
            R_w_rot = T_w_left_shoulder * sm.SE3.Rx(theta) * T_w_left_shoulder.inv()
            T_w_left_wrist_new = R_w_rot * T_w_left_wrist
            Traj.append(T_w_left_wrist_new)

        for T in Traj[1:]:
            # draw.frame(self.scene, T)
            self.mocap_left.move_l(T, ss, velocity=2)

        T_w_left_wrist = get_pose(
            self.model, self.data, "left_attachment", ObjType.BODY
        )
        Traj = []
        for theta in np.linspace(0, -1.57, 10):
            # for theta in np.linspace(0, -1.57, 10):
            R_w_rot = T_w_left_shoulder_z * sm.SE3.Rz(theta) * T_w_left_shoulder_z.inv()
            T_w_left_wrist_new = R_w_rot * T_w_left_wrist
            Traj.append(T_w_left_wrist_new)

        for T in Traj:
            # draw.frame(self.scene, T)
            self.mocap_left.move_l(T, ss, velocity=2)

        self.mocap_left.move_l(
            self.T_w_left_0,
            ss,
            velocity=2,
        )
        # self.mocap_left.move_l(
        #     sm.SE3.Tz(-0.2) @ sm.SE3.Tx(-0.0) @ self.mocap_left.T_world_base,
        #     ss,
        #     velocity=2,
        # )
        return self.mocap_left.T_world_base

    def _set_x1_right(self, ss: SimSync):
        sleep(0.01, ss, self.model)
        T_w_right_shoulder = get_pose(
            self.model, self.data, "right_shoulder_y", ObjType.BODY
        )
        T_w_right_wrist = get_pose(
            self.model, self.data, "right_attachment", ObjType.BODY
        )
        T_w_right_shoulder_z = get_pose(
            self.model, self.data, "right_shoulder_z", ObjType.BODY
        )

        Traj = []
        for theta in np.linspace(0, -1.2, 10):
            # for theta in np.linspace(0, -1.57, 10):
            R_w_rot = T_w_right_shoulder * sm.SE3.Rx(theta) * T_w_right_shoulder.inv()
            T_w_right_wrist_new = R_w_rot * T_w_right_wrist
            Traj.append(T_w_right_wrist_new)

        for T in Traj[1:]:
            # draw.frame(self.scene, T)
            self.mocap_right.move_l(T, ss, velocity=2)

        T_w_right_wrist = get_pose(
            self.model, self.data, "right_attachment", ObjType.BODY
        )

        Traj = []
        for theta in np.linspace(0, 1.57, 10):
            R_w_rot = (
                T_w_right_shoulder_z * sm.SE3.Rz(theta) * T_w_right_shoulder_z.inv()
            )
            T_w_right_wrist_new = R_w_rot * T_w_right_wrist
            Traj.append(T_w_right_wrist_new)

        for T in Traj:
            # draw.frame(self.scene, T)
            self.mocap_right.move_l(T, ss, velocity=2)

        self.mocap_right.move_l(
            self.T_w_right_0,
            ss,
            velocity=2,
        )
        # self.mocap_right.move_l(
        #     sm.SE3.Tz(-0.2) @ sm.SE3.Tx(-0.0) @ self.mocap_right.T_world_base,
        #     ss,
        #     velocity=2,
        # )
        return self.mocap_right.T_world_base

    @property
    def data(self) -> mj.MjData:
        return self._data

    @property
    def model(self) -> mj.MjModel:
        return self._model

    def keyboard_callback(self, key: int):
        if key is glfw.KEY_SPACE:
            print("You pressed space...")
            print(self.mocap_left.T_world_base.t)
            print(smb.r2q(self.mocap_left.T_world_base.R))
            print(self.mocap_right.T_world_base.t)
            print(smb.r2q(self.mocap_right.T_world_base.R))
            # self.photo.save()
            # save_keyframe(self.model, self.data, "x0", "keyframes/debugging_th3")

        if key is glfw.KEY_PERIOD:
            self.begin = True
        if key is glfw.KEY_COMMA:
            self.contine = True


if __name__ == "__main__":
    sim = MjSim()
    sim.run(show_left_ui=False, show_right_ui=False)
