import datetime
import sys
from pathlib import Path
from pprint import pprint
from typing import List, Tuple
import pandas as pd

import cv2
import glfw
import mujoco as mj
import numpy as np
import spatialmath as sm
from spatialmath.base import r2q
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
import csv
import os
import time

"""
Script modified by Casper for data collection with the Inspire Hand pushing the Han Eco Mod 6 toward the red target.
"""


class MjSim(BaseSim):
    def __init__(self):
        super().__init__()

        # self.obj_name = "le_box"
        self.obj_name = "han_eco_mod_6"

        self._model, self._data = self.init()
        self.tasks = [self.spin] #

        self.time_index = 0


        file_path = r"./data/trackdlo/merged_data.csv"
        self.merged_data = pd.read_csv(file_path)
        self.optitrack_data = self.merged_data.iloc[:, :94]
        self.wire_data = self.merged_data.iloc[:, 94:]

        # file_path = r"./data/trackdlo/2025_06_09_18_06_59.csv"
        # self.optitrack_data = pd.read_csv(file_path)

        columns_to_drop = ["time", "rh_in_contact", "lh_in_contact"]
        self.optitrack_data.drop(columns=columns_to_drop, inplace=True, errors='ignore')

        
        # file_path = r"./data/trackdlo/marker_data_20250609_160536-part-1.csv"
        # file_path = r"./data/trackdlo/synced_marker_data.csv"
        # self.wire_data = pd.read_csv(file_path)

        class wire_data:
            def __init__(self, data):
                self.id = data[:,0]
                self.type = data[:,1]
                self.action = data[:,2]
                self.position = data[:,3:6]
                self.orientation = data[:,6:10] # x,y,z,w
                self.scale = data[:,10:13]
                self.color = data[:,13:17] # r,g,b,a

        offset = 4
        self.wires = [wire_data(self.wire_data.values[:,offset + 17*i:offset + 17*(i+1)]) for i in range(100)]


        cam_pos = sm.SE3(self.optitrack_data.iloc[0].values[7*2:7*2+3].astype(float))
        cam_rot = sm.SE3.RPY([np.pi, 0, np.pi])
        self.cam_T = cam_pos * cam_rot
        print(self.cam_T)
        set_pose(self.model, self.data, "camera", ObjType.BODY, self.cam_T)

        



    def init(self):
        # # Root path
        _MJ_SIM = Path(__file__).parent.parent

        # # Scene path
        # _XML_SCENE = Path(_MJ_SIM / "assets/props/string_scene.xml")

        # scene = mj.MjSpec().from_file(str(_MJ_SIM / "assets/props/string_scene.xml"))

        # string: mj.MjsBody = scene.body("string")

        # string.pos = [0.4, 0.3, 1.2]
        # # string.pos = [0.4, 0.6, 1.2]
        # # string.pos = [0.6, 0.6, 1.2]
        # rot = Rotation.from_euler("xyz", [0, 0, 0], degrees=False)
        # # rot = Rotation.from_euler("xyz", [0, 0, np.pi], degrees=False)
        # string.quat = rot.as_quat()


        # table = scene.worldbody.add_body(name="table", pos=[0.8, 0, 0.5])
        # table.add_geom(
        #     name="table",
        #     type=mj.mjtGeom.mjGEOM_BOX,
        #     size=[0.5, 1, 0.5],
        #     solref=[0.000001, 1],
        # )
        scene = mj.MjSpec().from_file(str(_MJ_SIM / "scenes/empty.xml"))

        scene.worldbody.add_camera(
            name="look",
            pos=[2.337, -0.808, 1.043], # pos=[1.237, -0.308, 1.343],
            xyaxes=[-0.057, 0.998, -0.000, 0.022, 0.001, 1.000],
        )

        # Spawn 10 tracking spheres
       
        for i in range(13):
            sphere_name = f"mocap_{i}"
            sphere = scene.worldbody.add_body(name=sphere_name, pos=[0, 0, 0], mocap=True)
            sphere.add_geom(
            name=sphere_name,
            type=mj.mjtGeom.mjGEOM_SPHERE,
            size=[0.01, 0.01, 0.01],  # radius of the sphere
            rgba=[0.2, 0.2, 0.2, 1],  # gray color
            )
            # sphere.add_freejoint()

        for i in range(100):
            sphere_name = f"wire_{i}"
            sphere = scene.worldbody.add_body(name=sphere_name, pos=[0, 0, 0], mocap=True)
            sphere.add_geom(
            name=sphere_name,
            type=mj.mjtGeom.mjGEOM_SPHERE,
            size=[0.01, 0.01, 0.01],  # radius of the sphere
            rgba=[0.5, 0.5, 0.5, 1],  # gray color
            )
            # sphere.add_freejoint()

        sphere_name = f"camera"
        sphere = scene.worldbody.add_body(name=sphere_name, pos=[0, 0, 0], mocap=True)
        sphere.add_geom(
        name=sphere_name,
        type=mj.mjtGeom.mjGEOM_SPHERE,
        size=[0.01, 0.01, 0.01],  # radius of the sphere
        rgba=[0.5, 0.5, 1, 1],  # gray color
        )


        

        # Create model and data
        m = scene.compile()


        self.set_camera_from_named(m, cam_name="look")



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
        up = model.cam_mat0[cam_id].reshape(3, 3)[:, 2]        # z-axis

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



    def spin(self, ss: SimSync) -> None:
        
        self.run_playback = False
        while True:

            # Get the current time index
            if self.time_index >= len(self.optitrack_data) and self.run_playback:
                print("Reached the end of the Optitrack data.")
                self.run_playback = False
            if self.run_playback:
                current_row = self.optitrack_data.iloc[self.time_index]

                # Extract the position and orientation data
                for i in range(13):
                    # print(current_row.values[7*i:7*i+3].astype(float))
                    pos = sm.SE3(current_row.values[7*i:7*i+3].astype(float))
                    # print(current_row.values[7*(i)+3], current_row.values[7*(i)+4:7*(i)+7])
                    quat = sm.UnitQuaternion(s = current_row.values[7*(i)+3], v = current_row.values[7*(i)+4:7*(i)+7]).SE3()
                    # print("here")
                    # print(pos * quat)
                    set_pose(self.model, self.data, f"mocap_{i}", ObjType.BODY, pos * quat)
                    # print(f"{self.time_index=}")

                if self.time_index < len(self.wire_data):
                    current_row = self.wire_data.iloc[self.time_index]
                    # Extract the position and orientation data
                    for i in range(100):
                        pos = sm.SE3(self.wires[i].position[self.time_index,:])
                        quat = sm.UnitQuaternion(s = self.wires[i].orientation[self.time_index,3], v = self.wires[i].orientation[self.time_index,:3]).SE3()
                        # quat = sm.UnitQuaternion(s = current_row.values[17*(i)+10], v = current_row.values[17*(i)+6:17*(i)+9]).SE3()
                        # print(pos * quat)
                        # set_pose(self.model, self.data, f"wire_{i}", ObjType.BODY, self.cam_T * pos * quat)
                        set_pose(self.model, self.data, f"wire_{i}", ObjType.BODY, pos * quat)
                
                # print(f"{self.time_index=}")
                # Increment the time index
                self.time_index += 1
                time.sleep(0.05)  # Adjust the sleep time as needed


            ss.step()
    

    def reset_sim(self):
        self.rand_y, self.rand_z = np.random.uniform(-0.012, 0.012, size=2)
        # rand_y, rand_z = 0,0
        self.rand_theta = np.random.uniform(-np.pi*3/8, -np.pi*5/8)
        rand_quat = sm.SE3.Rz(self.rand_theta).A[:3, :3]
        rand_quat = Rotation.from_matrix(rand_quat).as_quat()
        self.model.geom("target").pos =np.array([0.558,-0.41,1.355])- np.array([0, self.rand_y, self.rand_z])
        self.model.geom("target").quat = rand_quat

        # print(get_names(self.model,ObjType.GEOM))
        # print(get_names(self.model,ObjType.BODY))
        # -------------------------------- RESET HAND -------------------------------- #
        set_pose(self.model, self.data, "mocap_left", ObjType.BODY, self.mocap_left_initial_T )

        # -------------------------------- RESET PART -------------------------------- #
        
        set_pose(self.model, self.data, "han_eco_mod_6", ObjType.BODY, sm.SE3.Trans([0.558,-0.41,1.355]) @ sm.SE3.RPY(0,-np.pi/2,0) )
    

    @property
    def data(self) -> mj.MjData:
        return self._data

    @property
    def model(self) -> mj.MjModel:
        return self._model

    def keyboard_callback(self, key: int):
        
        if key == glfw.KEY_SPACE:
            # Toggle playback
            self.run_playback = True
            self.time_index = 0

        # ------------------------------- RESET TARGET ------------------------------- #
        if key == glfw.KEY_KP_0:
            self.reset_sim()



# <camera pos="1.237 -0.308 1.343" xyaxes="-0.057 0.998 -0.000 0.022 0.001 1.000"/>


if __name__ == "__main__":
    sim = MjSim()
    sim.run(show_left_ui = False, show_right_ui = False)
