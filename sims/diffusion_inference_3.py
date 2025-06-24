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

"""
Script modified by Casper for data collection with the Inspire Hand pushing the Han Eco Mod 6 toward the red target.
"""


# TODO: 1) Load in DP model
# TODO: 2) Handle observation data
# TODO: 3) Execute actions


class MjSim(BaseSim):
    def __init__(self):
        super().__init__()

        # self.obj_name = "le_box"
        self.obj_name = "han_eco_mod_6"

        self._model, self._data = self.init()
        self.threads = [self.spin]  #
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

        self.mocap_left_initial_T = (
            self.mocap_left.T_world_base.copy()
        )  # Store initial pose of left mocap
        self.record = False  # Flag to indicate if recording is active

        print(self.mocap_left_initial_T.t)

        #####################   TODO: Load in DP models    #####################
        # Create diffusion model object
        self.agent = diffusion_agent()

        # Load in the trained diffusion model
        # self.agent.load_model(ckpt_path="models/best/neuraDP_v1.ckpt")
        self.agent.load_model(ckpt_path="models/best/neura_dp_v2.ckpt")
        # self.agent.load_model(ckpt_path="models/neuraDP_v1.ckpt")

        # Get the config file
        self.config = get_config()

        # Get initial observation
        # Get observation
        obj_pose, pusher_pose, target_pose = self.get_obs()
        # Convert array to string to fit any n-dim array into one cell in csv
        current_state = np.concatenate(
            (obj_pose, pusher_pose, target_pose)
        )  # 2 (y, z), 3 (r,p,y) + 2 (y, z) + 2 (y, z), 3 (r,p,y)

        # Store inital observation in deque
        # Note we repeat the initial observation to fill up the deque for length "obs_horizon"
        init_obs = {"image": "no image", "agent_pos": current_state}
        self.obs_deque = deque(
            [init_obs.copy() for _ in range(self.config["obs_horizon"])],
            maxlen=self.config["obs_horizon"],
        )

        # container for holding the predicted actions
        self.action_queue = []

        #########################################################################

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
        self.mocap_left_initial_pos = [0.00588826, 0.24076581, 1.88430518]
        scene = mk_mocap(
            scene, "mocap_left", pos=[0.00588826, 0.24076581, 1.88430518], group=0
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

        self.set_camera_from_named(m, cam_name="look")
        # print(scene.to_xml())
        # m = mj.MjModel.from_xml_string(scene.to_xml_string(), scene.get_assets())
        d = mj.MjData(m)

        mj.mj_resetDataKeyframe(m, d, 0)
        # Step once to compute poses
        mj.mj_step(m, d)
        mj.mj_step(m, d)
        # mj.mj_step(self.model, self.data)

        return m, d

    def set_camera_from_named(self, model: mj.MjModel, cam_name: str = "look"):
        """
        <camera pos="1.237 -0.308 1.343" xyaxes="-0.057 0.998 -0.000 0.022 0.001 1.000"/>
        <camera pos="1.237 -0.308 1.343" xyaxes="0.998 0.057 0.000 0.000 -0.000 1.000"/>


        """
        cam_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, cam_name)
        if cam_id == -1:
            raise ValueError(f"Camera '{cam_name}' not found in model.")

        cam = model.cam_pos[cam_id]
        forward = model.cam_mat0[cam_id].reshape(3, 3)[:, 2]  # x-axis
        up = model.cam_mat0[cam_id].reshape(3, 3)[:, 2]  # z-axis

        # Compute lookat = position + forward * distance
        distance = model.stat.extent  # or use your own value
        lookat = cam - forward * distance

        # Compute spherical coordinates from vectors
        diff = lookat - cam
        xy_dist = np.linalg.norm(diff[:2])
        azimuth = np.degrees(np.arctan2(diff[1], diff[0]))
        elevation = np.degrees(np.arctan2(diff[2], xy_dist))

        # print(f"Camera '{cam_name}' set to azimuth: {azimuth}, elevation: {elevation}, distance: {distance}")

        model.vis.global_.azimuth = 183.3
        model.vis.global_.elevation = elevation
        model.stat.center[:] = lookat
        model.stat.extent = distance  # optional: tweak as needed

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

    def spin(self, ss: SimSync) -> None:
        self.reset_sim()
        self.data.actuator("rh_FF").ctrl = 0
        # self.data.actuator("rh_FF").ctrl = 0.0
        self.data.actuator("rh_MF").ctrl = 1
        self.data.actuator("rh_RF").ctrl = 0
        self.data.actuator("rh_TH_clamp").ctrl = 0.5  # 0.45
        # print(get_names(self.model, ObjType.GEOM))

        # Time for simulator to settle
        while self.timestep <= 5000:
            ss.step()
            self.timestep += 1
            print("timestep: ", self.timestep)

        while True:
            #####################   TODO: Predict and execute actions. Handle observation #####################
            if self.timestep % 100 == 0:
                # if action queue isn't empty perform action
                if len(self.action_queue):
                    # Take the first action and pop it from the queue
                    action, self.action_queue = (
                        self.action_queue[0],
                        self.action_queue[:-1],
                    )
                    # Perform action
                    print("timestep: ", self.timestep, "action: ", action)
                    mocap_frame = self.mocap_left.T_world_base
                    mocap_frame_t = mocap_frame.t
                    t = (sm.SE3.Tz(action[1]) @ sm.SE3.Ty(action[0])).t
                    # print("t: ", t)
                    t[0] = mocap_frame.t[0]

                    # print("mocap_frame_t: ", mocap_frame_t)

                    # sm.SE3(
                    #     0, action[0], action[1]
                    # )
                    R = self.mocap_left.T_world_base.R

                    T = make_tf(pos=t, ori=R)

                    # Perform action
                    set_pose(self.model, self.data, "mocap_left", ObjType.BODY, T)
                    # set_pose(
                    #     self.model,
                    #     self.data,
                    #     "mocap_left",
                    #     ObjType.BODY,
                    #     sm.SE3.Tz(action[1])
                    #     @ sm.SE3.Ty(action[0])
                    #     @ self.mocap_left.T_world_base,
                    # )
                    # input("step..")

                    # Step in the simulator
                    ss.step()

                    # Get observation after action
                    obj_pose, pusher_pose, target_pose = self.get_obs()
                    # Convert array to string to fit any n-dim array into one cell in csv
                    current_state = np.concatenate(
                        (obj_pose, pusher_pose, target_pose)
                    )  # 2 (y, z), 3 (r,p,y) + 2 (y, z) + 2 (y, z), 3 (r,p,y)

                    # Add observation to deque
                    obs = {"image": "no image", "agent_pos": current_state}
                    self.obs_deque.append(obs)

                else:
                    # If the action queue is empty we predicted the next set of actions
                    actions = self.agent.predict_action(self.obs_deque)
                    self.action_queue = actions

                ss.step()

                # Increment timestep, not really used in our case
            self.timestep += 1

            ###############################################################################################
            # ss.step()

    def dp_action(self, ss: SimSync) -> None:
        # self.data.actuator("rh_FF").ctrl = 0
        # # self.data.actuator("rh_FF").ctrl = 0.0
        # self.data.actuator("rh_MF").ctrl = 1
        # self.data.actuator("rh_RF").ctrl = 0
        # self.data.actuator("rh_TH_clamp").ctrl = 0.5  # 0.45

        # _, action_prev, _ = self.get_obs()
        # hz = 5
        # t = time.time()

        # goal_latch = True

        while True:
            if self.check_goal():
                if goal_latch:
                    print(
                        "-----------------------------------------------------\n"
                        "-------------------- GOAL REACHED --------------------\n"
                        "-----------------------------------------------------"
                    )
                    # print("Goal reached!")
                    # time.sleep(1)  # Wait a bit before saving
                    goal_latch = False

    def check_goal(self, eps1: float = 0.005, eps2: float = 0.10) -> bool:
        T1 = get_pose(self.model, self.data, self.obj_name, ObjType.GEOM)
        rx1 = T1.rpy()[0]
        q1 = sm.UnitQuaternion.SE3(T1)
        # print(T1.t, T1.angvec())

        T2 = get_pose(self.model, self.data, "target", ObjType.GEOM)
        rx2 = T2.rpy()[0]
        q2 = sm.UnitQuaternion.SE3(T2)
        # print(q2)

        # print(T2.t, T2.angvec())
        pos_diff = T2.t - T1.t
        quat_diff = q2 * q1.inv()  # Quaternion difference
        # print(f"{np.linalg.norm(pos_diff)=}, {np.linalg.norm(r2q(quat_diff.R)[1:])=}")
        # print(f"{np.linalg.norm(pos_diff)=}, {abs(rx1 - rx2)=}")
        # if np.linalg.norm(pos_diff) < eps1 and np.linalg.norm(r2q(quat_diff.R)[1:]) < eps2:
        if np.linalg.norm(pos_diff) < eps1 and abs(rx1 - rx2) < eps2:
            # print("Position difference is within the threshold.")
            return True

        return False

    def check_start_pos(self, eps: float = 0.05) -> bool:
        return (
            np.linalg.norm(self.mocap_left.T_world_base.t - self.mocap_left_initial_T.t)
            < eps
        )

    def reset_sim(self):
        self.rand_y, self.rand_z = np.random.uniform(-0.012, 0.012, size=2)
        # rand_y, rand_z = 0,0
        self.rand_theta = np.random.uniform(-np.pi * 3 / 8, -np.pi * 5 / 8)
        rand_quat = sm.SE3.Rz(self.rand_theta).A[:3, :3]
        rand_quat = Rotation.from_matrix(rand_quat).as_quat()
        self.model.geom("target").pos = np.array([0.558, -0.41, 1.355]) - np.array(
            [0, self.rand_y, self.rand_z]
        )
        self.model.geom("target").quat = rand_quat

        # print(get_names(self.model,ObjType.GEOM))
        # print(get_names(self.model,ObjType.BODY))
        # -------------------------------- RESET HAND -------------------------------- #
        set_pose(
            self.model, self.data, "mocap_left", ObjType.BODY, self.mocap_left_initial_T
        )

        # -------------------------------- RESET PART -------------------------------- #

        set_pose(
            self.model,
            self.data,
            "han_eco_mod_6",
            ObjType.BODY,
            sm.SE3.Trans([0.558, -0.41, 1.355]) @ sm.SE3.RPY(0, -np.pi / 2, 0),
        )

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
        # print("pusher_pose (y,z): ", pusher_pose)
        # print("obj_pose 2 (y, z), 3 (r,p,y): ", obj_pose)

        target_pose = get_pose(
            model=self.model, data=self.data, identifier="target", obj_type=ObjType.GEOM
        )
        target_pose = np.concatenate(
            (np.array(target_pose.t[1:]), np.array(target_pose.rpy()))
        )  # 2 (y, z), 3 (r,p,y)

        return obj_pose, pusher_pose, target_pose

    def save_data(self):
        print("Saving recorded data")
        self.record = False  # Stop recording

        for directory in [
            "data",
            "data/train",
            "data/val",
        ]:  # I guess this isn't necessary
            if not os.path.exists(directory):
                os.makedirs(directory)

        # Create new recordings folder
        time_stamp = time.strftime("%Y-%m-%d-%H-%M-%S")

        split_folder = "train"
        # split_folder = input("train/val folder: ")
        folder_name = f"data/{split_folder}/recording-traj-" + time_stamp
        # folder_name = "data/val/recording-traj-"+ time_stamp
        # create folder if it doesn't exist
        if not os.path.exists(folder_name):
            os.makedirs(folder_name)
        if not os.path.exists(folder_name + "/images"):
            os.makedirs(folder_name + "/images")

        # Target pose save
        # target_pose = get_pose(self.model, self.data, "target", ObjType.GEOM)
        # target_pose_str = f"{target_pose.t[0]:.2f}, {target_pose.t[1]:.2f}, {target_pose.t[2]:.2f}, {target_pose.rpy()[0]:.2f}, {target_pose.rpy()[1]:.2f}, {target_pose.rpy()[2]:.2f}"
        # print(f"Target pose: {target_pose_str}")
        # with open(folder_name + "/target_pose.csv", "w") as f:
        #     f.write("x, y, z, roll, pitch, yaw\n")  # Header
        #     f.write(target_pose_str)

        filename = folder_name + "/" + "recordings.csv"
        # TODO: Save recording with correct name
        # save array into csv file
        with open(filename, "w", newline="") as f:
            writer = csv.writer(f)
            # writer.writerow(["image_filename", "step", "current_state", "action", "action_dt"])
            writer.writerow(
                ["image_filename", "step", "current_state", "action", "action_dt"]
            )

            for data_line in self.recorded_data:
                writer.writerow(data_line)

    @property
    def data(self) -> mj.MjData:
        return self._data

    @property
    def model(self) -> mj.MjModel:
        return self._model

    def keyboard_callback(self, key: int):
        if key is glfw.KEY_COMMA:
            T1 = get_pose(self.model, self.data, self.obj_name, ObjType.GEOM)
            q1 = sm.UnitQuaternion.SE3(T1)
            # print(T1.t, T1.angvec())

            T2 = get_pose(self.model, self.data, "target", ObjType.GEOM)
            q2 = sm.UnitQuaternion.SE3(T2)
            print(q2)

            # print(T2.t, T2.angvec())
            pos_diff = T2.t - T1.t
            quat_diff = q2 * q1.inv()  # Quaternion difference
            print(type(q2))
            print("Position difference:", pos_diff)
            print("Quaternion difference:", r2q(quat_diff.R))
            return
            pass

        # ------------------------------- RESET TARGET ------------------------------- #
        if key == glfw.KEY_KP_0:
            self.reset_sim()

        # ------------------------------ START RECORDING ----------------------------- #
        if key == glfw.KEY_KP_1:
            if not self.record:
                print("Start recording data")
                self.record = True
                self.recorded_data = []
                self.timestep = 0
        # --------------------------------- SAVE DATA -------------------------------- #
        if key == glfw.KEY_SPACE:
            self.save_data()
            self.reset_sim()
        # --------------------------------- DROP DATA -------------------------------- #
        if key == glfw.KEY_KP_2:
            print("Dropping recorded data")
            self.recorded_data = []
            self.timestep = 0
            self.record = False


# <camera pos="1.237 -0.308 1.343" xyaxes="-0.057 0.998 -0.000 0.022 0.001 1.000"/>


if __name__ == "__main__":
    sim = MjSim()
    sim.run(show_left_ui=False, show_right_ui=False)
