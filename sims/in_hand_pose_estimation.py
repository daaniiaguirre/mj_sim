import datetime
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
        self._model, self._data = self.init()

        self.sh = ShadowHand(self.model, self.data)
        self.cam = Camera(self.model, self.data)
        self.qpos = [
            0.0,
            7.033413485332669e-32,
            -0.05935246559089657,
            3.9031278209444625e-18,
            0.9212116472537081,
            -0.0005650339461185403,
            -0.00020562351403852056,
            3.252606517453087e-18,
            1.0710724062031518,
            -0.0005025990601616257,
            -0.00017011978592599154,
            -3.144186300204618e-18,
            1.0710724064624562,
            -0.0005025562453646165,
            -0.0001701188490553948,
            -0.0021637285597618347,
            -2.2738201352286554e-05,
            1.0710435372299434,
            -0.000504929234928258,
            -0.0001704925747774549,
            0.19835828598870608,
            1.1088343047197364,
            0.062135134734085704,
            0.07902132969085764,
            0.0007461537922578655,
        ]
        self.qvel = [
            0.0,
            -3.853685040888669e-30,
            -3.267971578875361e-15,
            7.842059756485943e-29,
            -5.247619503782905e-14,
            1.2225698843694835e-17,
            1.257555064027828e-17,
            7.899558737452703e-29,
            -4.774880927239625e-14,
            5.088277113421308e-17,
            1.2853322660997033e-17,
            -7.712283278363139e-29,
            5.965729817439593e-14,
            4.011296546425817e-17,
            9.79917958298559e-18,
            2.0275722011166863e-16,
            -1.6433950290122314e-18,
            1.0712216562707226e-13,
            4.393135372880134e-17,
            -3.8066454970704876e-18,
            1.2195928449550151e-14,
            1.0989595426593074e-13,
            2.9076428000639785e-15,
            6.3802744279090995e-15,
            -5.266543598518175e-17,
        ]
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

        # self.prop_name = "prop"
        self.prop_name = "15_SBARB6200ZZ_30/15_SBARB6200ZZ_30"

        print(self.sh.info)

        # T_w_palm = get_pose(self.model, self.data, "shadow_rh/rh_palm", ObjType.BODY)
        # T_w_prop = get_pose(
        #     self.model, self.data, "15_SBARB6200ZZ_30/15_SBARB6200ZZ_30", ObjType.BODY
        # )
        # T_w_palm_new = (
        #     T_w_palm
        #     @ sm.SE3.Rz(-np.pi / 2)
        #     @ sm.SE3.Trans(np.array([-52.60389602, 4.41462479, 72.00901807]) / 1000)
        # )

    def init(self):
        # root
        _MJ_SIM = Path(__file__).parent.parent

        # scene path
        _XML_SCENE = Path(_MJ_SIM / "scenes/empty.xml")
        scene = mjcf.from_path(_XML_SCENE)

        # get global solref
        scene.option.o_solref = [0.00000001, 4]

        # prop
        _XML_PROP = Path(_MJ_SIM / "assets/wrs2018/15_SBARB6200ZZ_30.xml")
        prop = mjcf.from_path(_XML_PROP)

        q, t = (
            [0.83959393, 0.30644555, -0.22198088, -0.38974049],
            np.array([-51.31002556, -0.46086993, 67.16340426]) / 1000,
        )
        T_prop_pose = make_tf(pos=t, ori=q)

        prop_base = prop.worldbody.find("body", "15_SBARB6200ZZ_30")
        # prop_base.pos = T_prop_pose.t * 1000
        # prop_base.quat = smb.r2q(T_prop_pose.R)

        prop_base.pos = [0.08, 0.01, 0.36]
        # prop_base.euler = [0, -1.57, 0]
        # prop_base.pos = [0.02165, -0.008, 0.4272]
        # print(np.linalg.det(R))

        scene.attach(prop)

        # create positive points and negative points
        # 5 positive points
        n_positive_points = 5

        for i in range(n_positive_points):
            pp_body = scene.worldbody.add("body", name=f"pp_{i}", mocap="true")
            pp_body.add(
                "geom",
                name=f"pp_{i}",
                rgba="0 1 0 2",
                conaffinity="0",
                contype="0",
                size="0.003",
            )
        #                                 <geom name="test" type="sphere" rgba="1 0 0 2" size="0.003" conaffinity="0" contype="0" />

        # scene.attach(prop)
        # prop_body = scene.worldbody.add(
        #     "body",
        #     name="prop",
        #     mocap="true",
        #     pos=[0.02165, -0.008, 0.4272],
        #     # pos=T_tmp.t,
        #     # quat=smb.r2q(T_tmp.R),
        # )
        # prop_body.add(
        #     "geom",
        #     type="cylinder",
        #     size=f"{0.054 / 2} {0.008 / 2}",
        #     # rgba="1 0 0 1",
        #     # contype="0",
        #     # conaffinity="0",
        # )
        # prop_body.add(
        #     "geom",
        #     type="cylinder",
        #     # rgba="1 0 0 1",
        #     size=f"{0.036 / 2} {(0.022 / 2)}",
        #     pos=f"0 0 {0.008 / 2 + 0.022 / 2}",
        #     # contype="0",
        #     # conaffinity="0",
        # )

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
            pos="0.4 0 0.4",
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
            a = get_bodies_in_contact(self.data, self.model)
            print(a)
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
        T_w_tips: List[Tuple[str, sm.SE3]],
        T_w_palm: sm.SE3,
        unit: str = "mm",
    ) -> np.ndarray:
        tip_names = ["th", "ff", "mf", "rf", "lf"]
        pts, Tfs = {}, {}

        for tip_name in tip_names:
            for cs in css:
                if tip_name in cs.geom2_name or tip_name in cs.geom1_name:
                    pts[f"{tip_name}"] = cs.pos
                    Tfs[f"{tip_name}"] = T_w_palm

        palm_pts = []
        T_palm_w = T_w_palm.inv()
        for name, pt in pts.items():
            palm_pts.append(T_palm_w.R @ pt + T_palm_w.t)

        palm_pts = np.array(palm_pts, dtype=np.float32)

        return palm_pts if unit != "mm" else palm_pts * 1000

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
        Pts.extend(
            [
                get_pose(self.model, self.data, sn, ObjType.SITE).t
                for sn in self.sh.info.site_names
            ]
        )

        T_palm_w = T_w_palm.inv()

        new_Pts = []

        for i, pt in enumerate(Pts):
            new_Pts.append(T_palm_w.R @ pt + T_palm_w.t)

        new_Pts = np.array(new_Pts, dtype=np.float32)

        # negative_points_joints = np.array(
        #     [
        #         get_pose(self.model, self.data, jn, ObjType.JOINT).t
        #         for jn in self.sh.info.joint_names
        #     ]
        # )
        # negative_points_tips = np.array(
        #     [
        #         get_pose(self.model, self.data, sn, ObjType.SITE).t
        #         for sn in self.sh.info.site_names
        #     ]
        # )
        # N1 = np.array(
        #     [np.dot(T_w_palm.R, (p - T_w_palm.t)) for p in negative_points_joints],
        #     dtype=np.float32,
        # )
        # N2 = np.array(
        #     [np.dot(T_w_palm.R, (p - T_w_palm.t)) for p in negative_points_tips],
        #     dtype=np.float32,
        # )

        # N = np.concatenate([N1, N2])

        return new_Pts if unit != "mm" else new_Pts * 1000

    def keyboard_callback(self, key: int):
        if key is glfw.KEY_SPACE:
            print("You pressed space...")
            print(self.sh.ff.info)
            img = self.cam.image
            tip_names = [
                "shadow_rh/rh_ff_tip",
                "shadow_rh/rh_mf_tip",
                "shadow_rh/rh_rf_tip",
                "shadow_rh/rh_lf_tip",
                "shadow_rh/rh_th_tip",
            ]
            print(f"{tip_names=}")
            in_contact, css = get_contact_states(
                self.data,
                self.model,
                tip_names,
                # self.data, self.model, tip_names, "prop"
            )
            T_w_palm = get_pose(
                self.model, self.data, f"{self.sh.name}/rh_palm", ObjType.BODY
            )
            T_w_base = get_pose(
                self.model, self.data, f"{self.sh.name}/rh_forearm_base", ObjType.BODY
            )
            T_w_tips = [
                (
                    tip_name,
                    get_pose(
                        self.model,
                        self.data,
                        tip_name,
                        ObjType.SITE,
                    ),
                )
                for tip_name in self.sh.info.site_names[1:]
            ]

            if in_contact:
                unique_pairs = {}
                filtered_css = []

                for cs in css:
                    geom_pair = tuple(sorted(cs.geom_names))
                    if geom_pair not in unique_pairs:
                        unique_pairs[geom_pair] = cs  # Store the first occurrence
                        filtered_css.append(cs)  # Add it to the new list

                css = filtered_css  # Overwrite the original css
                n_unique_contact_states = len(css)

            if in_contact and n_unique_contact_states > 1:
                pp = self.get_positive_points(css, T_w_tips, T_w_palm)
                print(pp)
                save_folder = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                path = Path("data/in_hand_pose_estimation/" + save_folder)
                path.mkdir(parents=True, exist_ok=True)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                cv2.imwrite(path / "img.png", img)

                T_w_prop = get_pose(self.model, self.data, self.prop_name, ObjType.BODY)
                with open(path / "css.pickle", "wb") as f:
                    pickle.dump(css, f)
                with open(path / "T_w_palm.pickle", "wb") as f:
                    pickle.dump(T_w_palm, f)
                with open(path / "T_w_base.pickle", "wb") as f:
                    pickle.dump(T_w_base, f)
                with open(path / "T_w_tips.pickle", "wb") as f:
                    pickle.dump(T_w_tips, f)
                with open(path / "T_w_prop.pickle", "wb") as f:
                    pickle.dump(T_w_prop, f)
                positive_points = self.get_positive_points(css, T_w_tips, T_w_palm)
                negative_points = self.get_negative_points(T_w_palm)
                print(f"{len(css)=}")
                np.save(
                    path / f"negative_points_{n_unique_contact_states}.npy",
                    # path / f"mesh_negative_points_{n_unique_contact_states}.npy",
                    negative_points,
                )
                np.save(
                    path / f"positive_points_{n_unique_contact_states}.npy",
                    # path / f"mesh_positive_points_{n_unique_contact_states}.npy",
                    positive_points,
                )
                print("saved data state!")
            else:
                print("no contact")
        if key is glfw.KEY_PERIOD:
            pass
            # print([f"{qi}," for qi in self.sh.q])
            T_w_palm = get_pose(
                self.model, self.data, "shadow_rh/rh_palm", ObjType.BODY
            )
            import spatialmath.base as smb

            print(T_w_palm.t, smb.r2q(T_w_palm.R))


if __name__ == "__main__":
    sim = MjSim()
    sim.run()
