import datetime
import json
import pickle
from pathlib import Path
from typing import List, Tuple

import cv2
import glfw
import mujoco as mj
import numpy as np
import spatialmath as sm
from dm_control import mjcf

from robots import ShadowHand
from sensors.camera.camera import Camera
from sims import BaseSim
from sims.base_sim import SimSync
from utils.mj import (
    ContactState,
    ObjType,
    get_bodies_in_contact,
    get_contact_states,
    get_pose,
)
from utils.sm import make_tf


class MjSim(BaseSim):
    def __init__(self):
        super().__init__()

        # self.prop_name = "prop"
        # self.prop = "obj_27"
        # self.prop = "obj_25"
        # self.prop = "obj_14"
        # self.prop = "obj_1"
        self.prop = "15_SBARB6200ZZ_30"
        self.prop_name = f"{self.prop}/{self.prop}"

        self._model, self._data = self.init()

        self.sh = ShadowHand(self.model, self.data)
        self.cam = Camera(self.model, self.data)
        self.ctrl = [
            0.0,
            0.0,
            0.17798999999999987,
            1.1242400000000001,
            0.07119600000000001,
            0.07679100000000005,
            0.0,
            0.0,
            0.938684,
            0.0,
            0.0,
            0.0,
            1.085308,
            0.0,
            0.0,
            0.0,
            1.085308,
            0.0,
            0.0,
            0.0,
            0.0,
            1.085308,
            0.0,
            0.0,
        ]
        self.ctrl = [
            -0.10474,
            -0.6981,
            0.17799,
            1.12424,
            0.09423,
            0.076791,
            0.0,
            -0.3491,
            1.268588,
            0.0,
            0.0,
            0.041892,
            1.076144,
            0.0,
            0.0,
            -0.230406,
            1.47936,
            0.0,
            0.0,
            0.11781,
            -0.3491,
            1.571,
            0.0,
            0.0,
        ]
        self.ctrl2 = [
            -0.10474,
            -0.6981,
            -0.59679,
            0.65377,
            -0.033504,
            0.278876,
            0.0,
            -0.3491,
            1.231932,
            0.617944,
            0.590452,
            -0.13964,
            0.874536,
            0.6546,
            1.011996,
            -0.10473,
            0.83788,
            0.755404,
            0.856208,
            0.223839,
            -0.3491,
            0.828716,
            1.20444,
            0.095596,
        ]
        self.q0 = [
            -1.04963289e-01,
            -6.98837833e-01,
            -3.49071825e-01,
            1.23209432e00,
            6.18007680e-01,
            5.90468252e-01,
            -1.39640258e-01,
            8.74626870e-01,
            6.54655190e-01,
            1.01201206e00,
            -1.04751869e-01,
            8.37961504e-01,
            7.55460316e-01,
            8.56224173e-01,
            2.23719582e-01,
            -3.49092714e-01,
            8.28824359e-01,
            1.20450611e00,
            9.56119961e-02,
            -5.96931947e-01,
            6.53821400e-01,
            -3.34895374e-02,
            2.78817621e-01,
            -1.29995739e-05,
        ]

        self.tasks = [self.spin]
        self.data.qpos = self.q0

        q = [
            -0.10491174679859466,
            -0.6987704119236748,
            -0.3490146326489567,
            1.2320752174818392,
            0.6180068136754042,
            0.5904688408621582,
            -0.13955686822524413,
            0.8745881372990925,
            0.6546522925211784,
            1.0120136376471742,
            -0.10483209343275067,
            0.8379124410655461,
            0.755456275430196,
            0.8562255564086222,
            0.22370029100318303,
            -0.3491528963083281,
            0.8288176281568536,
            1.204508097620699,
            0.09561256091444711,
            -0.5968324234079753,
            0.6538180896116013,
            -0.033492174606978925,
            0.2787176153600618,
            -8.757615165802371e-05,
        ]
        for i in range(self.model.nq):
            self.data.joint(i).qpos = q[i]



    def init(self):
        # root
        _MJ_SIM = Path(__file__).parent.parent

        # scene path
        _XML_SCENE = Path(_MJ_SIM / "scenes/empty.xml")
        scene = mjcf.from_path(_XML_SCENE)

        # get global solref
        scene.option.o_solref = [0.00000001, 4]

        # prop
        _XML_PROP = Path(_MJ_SIM / f"assets/wrs2018/{self.prop}.xml")
        _XML_PROP = Path(_MJ_SIM / f"assets/wrs2018/{self.prop}.xml")
        prop = mjcf.from_path(_XML_PROP)

        q, t = (
            [0.83959393, 0.30644555, -0.22198088, -0.38974049],
            np.array([-51.31002556, -0.46086993, 67.16340426]) / 1000,
        )
        T_prop_pose = make_tf(pos=t, ori=q)

        prop_base = prop.worldbody.find("body", f"{self.prop}")
        # prop_base.pos = T_prop_pose.t * 1000
        # prop_base.quat = smb.r2q(T_prop_pose.R)

        # prop_base.pos = [0.13, 0.01, 0.4]
        prop_base.pos = [0.08, 0.01, 0.4]
        # prop_base.euler = [0, 0, 0]
        prop_base.euler = [1.57 / 2, 0, 0]
        # prop_base.euler = [1.57, 0, 1.57 / 5]
        # prop_base.pos = [0.02165, -0.008, 0.4272]

        scene.attach(prop)

        # positive_points = np.load("data/in_hand_pose_estimation/20250221_173632/positive_points_5_w.npy")

        # for i, pp in enumerate(positive_points):
        #     pp_body = scene.worldbody.add("body", name=f"pp_{i}", mocap="true")
        #     pp_body.add(
        #         "geom",
        #         name=f"pp_{i}",
        #         rgba="0 1 0 2",
        #         # pos=pos_points[i],
        #         pos=pp,
        #         conaffinity="0",
        #         contype="0",
        #         size="0.001",
        #     )

        # shadow hand path
        _XML_SHADOW_HAND = Path(_MJ_SIM / "assets/shadow_hand/shadow_rh.xml")
        shadow_hand = mjcf.from_path(_XML_SHADOW_HAND)

        shadow_hand_base = shadow_hand.find("body", "rh_forearm_base")

        del shadow_hand_base.quat
        shadow_hand_base.axisangle = [0, 1, 0, 0]
        # shadow_hand_base.axisangle = [0, 1, 0, -1.57]
        shadow_hand_base.pos = [0, 0, 0.1]

        # add sites to finger tips
        for body in shadow_hand.find_all("body"):
            if "distal" in body.name:
                THUMB = True if "th" in body.name else False
                body.add(
                    "site", name=f"{body.name}_tip", pos="0 0 0.026", rgba="0 0 0 0"
                )
                body.add(
                    "geom",
                    name=f"{body.name}_tip_geom",
                    pos="0 0 0.026",
                    rgba="1 0 0 2",
                    size="0.003",
                    material="point",
                )
            body.add("geom", name=f"{body.name}_np", rgba="1 0 0 2", size="0.003")

        sha = scene.attach(shadow_hand)

        # camera
        scene.worldbody.add(
            "camera",
            name="cam",
            pos="0.4 0.4 0.4",
            mode="targetbody",
            target=f"{shadow_hand.model}/rh_palm",
        )

        m = mj.MjModel.from_xml_string(scene.to_xml_string(), scene.get_assets())
        d = mj.MjData(m)

        # step once to compute the poses of objects
        mj.mj_step(m, d)

        return m, d

    def spin(self, ss: SimSync):
        self.sh.set_ctrl(self.ctrl2)

        while True:
            in_contact, css = get_contact_states(
                self.data, self.model, f"{self.prop}/{self.prop}"
            )
            if in_contact:
                pass

            # a = get_bodies_in_contact(self.data, self.model)
            # print(a)
            ss.step()

    @property
    def data(self) -> mj.MjData:
        return self._data

    @property
    def model(self) -> mj.MjModel:
        return self._model

    def get_positive_points(
        self,
        css: List[ContactState],
        T_w_palm: sm.SE3,
        unit: str = "mm",
        correct_for_indent:bool = True
    ) -> dict:
        tip_names = ["th", "ff", "mf", "rf", "lf"]
        contact_and_site_positions = {}  # Dictionary to store (contact_position, site_position) by finger name

        T_palm_w = T_w_palm.inv()  # Inverse transformation (palm frame to world frame)

        # Get site positions for all fingers
        site_positions = {}
        for site_name in self.sh.info.site_names:
            # Extract finger name from site name (assuming site_name contains finger name, e.g., "th_site")
            for tip_name in tip_names:
                if tip_name in site_name:
                    # Get the site position in the world frame
                    tip_pos_world = get_pose(self.model, self.data, site_name, ObjType.SITE).t
                    # Transform site position to palm frame
                    tip_pos_palm = T_palm_w.R @ tip_pos_world + T_palm_w.t
                    # Convert to millimeters if required
                    if unit == "mm":
                        tip_pos_palm *= 1000
                    # Store the site position
                    site_positions[tip_name] = tip_pos_palm.tolist()
                    break

        # Get contact positions for all fingers
        for tip_name in tip_names:
            for cs in css:
                # Check if the contact state involves the current finger
                if tip_name in cs.geom2_name or tip_name in cs.geom1_name:
                    # Correct for indentation if required
                    if correct_for_indent:
                        cs.pos = cs.pos + cs.normal * cs.dist

                    # Transform contact position to palm frame
                    pos_palm = T_palm_w.R @ cs.pos + T_palm_w.t

                    # Convert to millimeters if required
                    if unit == "mm":
                        pos_palm *= 1000

                    # Store the contact position and site position in the dictionary
                    if tip_name in site_positions:
                        contact_and_site_positions[tip_name] = (pos_palm.tolist(), site_positions[tip_name])
                    # else:
                    #     # If no site position is found for the finger, store None for the site position
                    #     contact_and_site_positions[tip_name] = (pos_palm, None)

        print(contact_and_site_positions)
        # for k,v in contact_and_site_positions.items():
        #     print(np.linalg.norm( v[0]-v[1] ))

        return contact_and_site_positions

    def get_negative_points(
        self,
        T_w_palm: sm.SE3,
        unit: str = "mm",
    ) -> np.ndarray:
        Pts = []

        Pts.extend(
            [
                get_pose(self.model, self.data, jn, ObjType.JOINT).t
                for jn in self.sh.info.joint_names
            ]
        )

        T_palm_w = T_w_palm.inv()

        new_Pts = []

        for i, pt in enumerate(Pts):
            new_Pts.append(T_palm_w.R @ pt + T_palm_w.t)

        new_Pts = np.array(new_Pts, dtype=np.float32)


        return new_Pts if unit != "mm" else new_Pts * 1000

    def _sanetize_css(self, css: List[ContactState]) -> Tuple[List[ContactState], int]:
        unique_pairs = {}
        filtered_css = []

        for cs in css:
            geom_pair = tuple(sorted(cs.geom_names))
            if geom_pair not in unique_pairs:
                unique_pairs[geom_pair] = cs  # Store the first occurrence
                filtered_css.append(cs)  # Add it to the new list

        n_unique_contact_states = len(filtered_css)
        return filtered_css, n_unique_contact_states

    def _get_css(self) -> Tuple[bool, List[ContactState]]:
        tip_names = [
            "shadow_rh/rh_ff_tip",
            "shadow_rh/rh_mf_tip",
            "shadow_rh/rh_rf_tip",
            "shadow_rh/rh_lf_tip",
            "shadow_rh/rh_th_tip",
        ]
        return get_contact_states(
            self.data,
            self.model,
            tip_names,
        )

    def save_dataset(self):
        # 1) check for collisions
        in_contact, css = self._get_css()

        if not in_contact or len(css) < 2:
            print("Either not in contact or not enough contacts...")
            return
        
        save_folder = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        path = Path(f"data/in_hand_pose_estimation/{self.prop}/" + save_folder)
        path.mkdir(parents=True, exist_ok=True)

        css, n_contacts = self._sanetize_css(css)

        T_w_palm = get_pose(self.model, self.data, f"{self.sh.name}/rh_palm", ObjType.BODY)
        np.save(path / "T_w_palm.npy", T_w_palm.A)

        T_w_prop = get_pose(self.model, self.data, self.prop_name, ObjType.BODY)
        np.save(path / "T_w_prop.npy", T_w_prop.A)

        T_palm_prop = T_w_palm.inv() @ T_w_prop
        np.save(path / "T_palm_prop.npy", T_palm_prop.A)

        negative_points = self.get_negative_points(T_w_palm=T_w_palm)
        np.save(path / f"negative_points_{n_contacts}.npy", negative_points)

        positive_points = self.get_positive_points(css,T_w_palm)
        with open(path / f"positive_points_{n_contacts}.json", "w") as f:
            json.dump(positive_points, f, indent=4)
        # np.save(path / f"positive_points_{n_contacts}.npy", positive_points)

        img = self.cam.image
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        cv2.imwrite(path / f"img_{n_contacts}.png", img)
        print("saved data!")

    def keyboard_callback(self, key: int):
        if key is glfw.KEY_SPACE:
            print("You pressed space...")
            self.save_dataset()

        if key is glfw.KEY_PERIOD:

            positive_points = np.load("data/in_hand_pose_estimation/20250221_173632/positive_points_5.npy") / 1000

            T_w_palm = np.load("data/in_hand_pose_estimation/20250221_173632/T_w_palm.npy")

            positive_points = np.array([ T_w_palm[:3,:3] @ pi + T_w_palm[:3,3] for pi in positive_points ]) * 1000

            np.save(
                "data/in_hand_pose_estimation/20250221_173632/positive_points_5_w.npy", positive_points / 1000
            )


if __name__ == "__main__":
    sim = MjSim()
    sim.run()
