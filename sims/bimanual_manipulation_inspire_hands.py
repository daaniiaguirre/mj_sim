from pathlib import Path
from typing import Dict, List, Tuple

import glfw
import mujoco as mj
import numpy as np
import pandas as pd
import spatialmath as sm
from dm_control import mjcf

from robots import InspireHand
from robots.mocap import Mocap
from sims import BaseSim
from sims.base_sim import SimSync, sleep
from utils.mj import (
    ObjType,
    get_bodies_in_contact,
    get_geoms_in_contact,
    get_pose,
    set_pose,
)
from utils.sm import make_tf


class MjSim(BaseSim):
    def __init__(self):
        super().__init__()

        self._model, self._data = self.init()

        self.ih_r = InspireHand(self.model, self.data, type=InspireHand.Type.RIGHT)
        self.ih_l = InspireHand(self.model, self.data, type=InspireHand.Type.LEFT)

        self.mocap_left = Mocap(self.model, self.data, name="left_mocap")
        self.mocap_right = Mocap(self.model, self.data, name="right_mocap")

        self.q_left = None
        self.q_right = None
        self.T_left = None
        self.T_right = None

        self.fill_db(path="data/nrc/one_hand_box_pickup.csv")

        self.i = 0
        self.step = False

        self.threads = [self.spin]

    def fill_db(self, path: str = "data/nrc/finger_tip_cali_data.csv") -> None:
        db = pd.read_csv(path)

        def get_pos(df: pd.DataFrame, side: str) -> np.ndarray:
            px = df[f"{side}_px"].to_numpy()
            py = df[f"{side}_py"].to_numpy()
            pz = df[f"{side}_pz"].to_numpy()
            return np.array([px, py, pz])

        def get_quat(df: pd.DataFrame, side: str) -> np.ndarray:
            rx = df[f"{side}_rx"].to_numpy()
            ry = df[f"{side}_ry"].to_numpy()
            rz = df[f"{side}_rz"].to_numpy()
            rw = df[f"{side}_rw"].to_numpy()
            return np.array([rw, rx, ry, rz])

        def get_poses(df: np.ndarray, side: str) -> List[sm.SE3]:
            T_w_lab = sm.SE3.Ry(-np.pi / 2) @ sm.SE3.Rz(-np.pi / 2)

            p = get_pos(df, side).T
            q = get_quat(df, side).T
            Ts = []
            for i in range(len(p)):
                Ts.append(T_w_lab @ make_tf(p[i], q[i]))
            return Ts

        def get_q(
            df: pd.DataFrame,
            finger_names: List[str] = ["FF", "MF", "RF", "LF", "TH"],
            hands: List[str] = ["L", "R"],
        ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
            """Extract finger joint angles from a DataFrame.

            Args:
                df: Input DataFrame containing finger joint angle data
                finger_names: List of finger abbreviations (default: ["FF", "MF", "RF", "LF", "TH"])
                hands: List of hand sides to process (default: ["L", "R"])

            Returns:
                A tuple of two dictionaries:
                - First dictionary contains joint angles for each finger of each hand
                - Second dictionary contains time values for each hand
            """
            joint_angles = {}

            for hand in hands:
                joint_angles[hand] = {}
                for finger_name in finger_names:
                    # Extract the four joint angles for this finger
                    q1 = df[f"{hand}_{finger_name}_1"].to_numpy()
                    q2 = df[f"{hand}_{finger_name}_2"].to_numpy()
                    q3 = df[f"{hand}_{finger_name}_3"].to_numpy()
                    q4 = df[f"{hand}_{finger_name}_4"].to_numpy()

                    # Store as a 2D array where each row represents a time step
                    joint_angles[hand][finger_name] = np.column_stack((q1, q2, q3, q4))
            return joint_angles

        self.q = get_q(db)
        self.q_left = self.q["L"]
        self.q_right = self.q["R"]
        # the opposite? check casper script
        self.T_left, self.T_right = get_poses(db, "R"), get_poses(db, "L")

        # self.T_left, self.T_right = get_poses(db, "L"), get_poses(db, "R")
        self.N = db.shape[0]

    def get_config(self, i: int) -> tuple[sm.SE3, np.ndarray, sm.SE3, np.ndarray]:
        """Get the hand poses and joint angles for both hands at a specific index.

        Args:
            i: Index of the data point to retrieve

        Returns:
            A tuple containing:
            - Left hand SE3 pose
            - Left hand joint angles (5x4 array: fingers x joints)
            - Right hand SE3 pose
            - Right hand joint angles (5x4 array: fingers x joints)
        """

        # Initialize joint angle arrays
        left_q = np.zeros((5, 4))  # 5 fingers, 4 joints each
        right_q = np.zeros((5, 4))

        finger_names = ["FF", "MF", "RF", "LF", "TH"]

        # Extract joint angles for this index from pre-loaded data
        for j, finger in enumerate(finger_names):
            left_q[j, :] = np.deg2rad(self.q_left[finger][i, :])
            right_q[j, :] = np.deg2rad(self.q_right[finger][i, :])

        self.i += 1

        # Return poses and joint angles for the requested index
        return self.T_left[i], left_q, self.T_right[i], right_q

    def init(self):
        # Root path
        _MJ_SIM = Path(__file__).parent.parent

        # Scene path
        _XML_SCENE = Path(_MJ_SIM / "scenes/empty.xml")
        scene = mjcf.from_path(_XML_SCENE)

        # Set solver parameters
        # scene.option.o_solref = [0.00000001, 4]

        # Load shadow hands
        _XML_INSPIRE_HAND_RIGHT = Path(_MJ_SIM / "assets/inspire_hand/rh.xml")
        _XML_INSPIRE_HAND_LEFT = Path(
            _MJ_SIM / "assets/inspire_hand/inspire_hand_left.xml"
        )

        inspire_hand_right = mjcf.from_path(_XML_INSPIRE_HAND_RIGHT)
        inspire_hand_left = mjcf.from_path(_XML_INSPIRE_HAND_LEFT)

        # Attach to scene
        right_hand = scene.attach(inspire_hand_right)
        left_hand = scene.attach(inspire_hand_left)

        # Get palm frames (now children of wrist)
        right_palm = inspire_hand_right.find("body", "rh_palm")
        left_palm = inspire_hand_left.find("body", "lh_palm")

        right_hand.pos = [-0.5, -0.3, 0.3]
        left_hand.pos = [-0.5, 0.3, 0.3]
        del right_hand.quat
        del left_hand.quat
        right_hand.euler = [-1.57, 0, -1.57]
        # right_hand.euler = [0, 0, -1.57]

        left_hand.euler = [-1.57, 3.14, 3.14]
        # left_hand.euler = [-1.57, 1.57, 3.14]

        # done
        # left_hand.euler = [-1.57, -1.57, 0]
        # right_hand.axisangle = [1, 0, 0, np.pi]
        # left_hand.axisangle = [1, 0, 0, np.pi]

        # Add free joints
        right_hand.add("freejoint")
        left_hand.add("freejoint")

        # Create mocap bodies
        right_mocap = scene.worldbody.add(
            "body",
            name="right_mocap",
            mocap="true",
            pos=right_hand.pos,
        ).add(
            "geom",
            name="right_mocap",
            type="box",
            size=f"{0.05 / 2} {0.05 / 2} {0.05 / 2}",
            contype="0",
            conaffinity="0",
        )

        left_mocap = scene.worldbody.add(
            "body",
            name="left_mocap",
            mocap="true",
            pos=left_hand.pos,
        ).add(
            "geom",
            name="left_mocap",
            type="box",
            size=f"{0.05 / 2} {0.05 / 2} {0.05 / 2}",
            contype="0",
            conaffinity="0",
        )

        # Add weld constraints
        scene.equality.add(
            "weld",
            name="weld_right_mocap",
            body1="right_mocap",
            body2=f"{inspire_hand_right.model}/R_hand_base_link",
            solref="0.00001 1",
            # solref="0.00000001 1",
        )

        scene.equality.add(
            "weld",
            name="weld_left_mocap",
            body1="left_mocap",
            body2=f"{inspire_hand_left.model}/L_hand_base_link",
            solref="0.00001 1",
            # solref="0.00000001 1",
        )

        # table - all measurements in m
        table_height = 0.865
        table_length = 1.20
        table_width = 0.80
        table_com_x = 2.10 - table_width / 2
        table_com_y = 1.64 - table_length / 2
        table_com_z = table_height / 2
        table = scene.worldbody.add(
            "body", name="table", pos=f"{table_com_x} {-table_com_y} {table_com_z}"
        )
        table.add(
            "geom",
            type="box",
            size=f"{table_width / 2} {table_length / 2} {table_height / 2}",
        )

        box = scene.worldbody.add(
            "body", name="box", pos=f"{1.43} {-0.57 - 0.33} {table_height + 0.025}"
        )
        # box = scene.worldbody.add("body", name="box", pos="-0.2 -0.15 0.1")
        box.add("geom", name="box_geom", type="box", size="0.025 0.025 0.025")
        box.add("freejoint")

        # base_com_x =

        base = scene.worldbody.add(
            "body", name="base", pos=f"{1.43} {-0.57} {table_height + 0.025}"
        )
        # base = scene.worldbody.add("body", name="base", pos="-0.2 0.15 0")
        base.add("freejoint")
        base.add("geom", type="box", size="0.075 0.075 0.005", pos="0 0 0.01")
        base.add("geom", type="box", size="0.00625 0.075 0.01", pos="-0.06875 0 0.025")
        base.add("geom", type="box", size="0.00625 0.075 0.01", pos="0.06875 0 0.025")
        base.add("geom", type="box", size="0.075 0.00625 0.01", pos="0 -0.06875 0.025")
        base.add("geom", type="box", size="0.075 0.00625 0.01", pos="0 0.06875 0.025")

        # Create model and data
        m = mj.MjModel.from_xml_string(scene.to_xml_string(), scene.get_assets())
        d = mj.MjData(m)

        # Step once to compute poses
        mj.mj_step(m, d)

        return m, d

    def is_close(self) -> bool:
        pass

    def spin(self, ss: SimSync):
        T_left, q_left, T_right, q_right = self.get_config(self.i)
        self.mocap_left.move_l(T_left, ss, velocity=2)
        self.mocap_right.move_l(T_right, ss, velocity=2)
        while True:
            if self.step:
                T_left, q_left, T_right, q_right = self.get_config(self.i)
                # self.mocap_left.move_l(T_left, ss)
                # self.mocap_right.move_l(T_right, ss)
                # set_pose(self.model, self.data, "left_mocap", ObjType.BODY, T_left)
                # set_pose(self.model, self.data, "right_mocap", ObjType.BODY, T_right)

                # self.mocap_left.move_l(T_left, ss)
                # self.mocap_right.move_l(T_right, ss)

                q_l = np.sum(q_left, axis=1)[:-1]
                q_l_th_1, q_l_th_2 = np.sum(q_left[-1][:1]), np.sum(q_left[-1][1:])
                q_l = np.concatenate([q_l, [q_l_th_1, q_l_th_2]])

                q_r = np.sum(q_right, axis=1)[:-1]
                q_r_th_1, q_r_th_2 = np.sum(q_right[-1][:1]), np.sum(q_right[-1][1:])
                q_r = np.concatenate([q_r, [q_r_th_1, q_r_th_2]])

                # print(f"{q_l=}")
                # print(f"{self.i}/{len(self.q_left)}")

                self.ih_l.set_ctrl(q_l)
                self.ih_r.set_ctrl(q_r)
                if self.i >= self.N:
                    self.step = False
                    break

                for i in range(200):
                    sleep(self.model.opt.timestep, ss, self.model)
                    set_pose(self.model, self.data, "left_mocap", ObjType.BODY, T_left)
                    set_pose(
                        self.model, self.data, "right_mocap", ObjType.BODY, T_right
                    )
                    # self.mocap_left.move_l(T_left, ss, velocity=2)
                    # self.mocap_right.move_l(T_right, ss, velocity=2)

            sleep(self.model.opt.timestep, ss, self.model)
            # ss.step()

    @property
    def data(self) -> mj.MjData:
        return self._data

    @property
    def model(self) -> mj.MjModel:
        return self._model

    def keyboard_callback(self, key: int):
        if key is glfw.KEY_SPACE:
            self.step = True


if __name__ == "__main__":
    sim = MjSim()
    sim.run()
