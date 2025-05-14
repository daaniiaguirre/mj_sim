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

from robots import ShadowHand
from sensors.camera.camera import Camera
from sims import BaseSim
from sims.base_sim import SimSync
from utils.mj import (
    ContactState,
    ObjType,
    get_contact_states,
    get_pose,
)
from utils.sm import make_tf


class MjSim(BaseSim):
    def __init__(self):
        super().__init__()

        self._model, self._data = self.init()

        self.sh_r = ShadowHand(self.model, self.data, type=ShadowHand.Type.RIGHT)
        self.sh_l = ShadowHand(self.model, self.data, type=ShadowHand.Type.LEFT)
        # self.cam = Camera(self.model, self.data)

        self.tasks = [self.spin]

    def init(self):
        # Root path
        _MJ_SIM = Path(__file__).parent.parent

        # Scene path
        _XML_SCENE = Path(_MJ_SIM / "scenes/empty.xml")
        _XML_SCENE = Path(_MJ_SIM / "assets/props/nrc.xml")
        scene = mjcf.from_path(_XML_SCENE)

        # Set solver parameters
        scene.option.o_solref = [0.00000001, 4]

        # Load shadow hands
        _XML_SHADOW_HAND_RIGHT = Path(_MJ_SIM / "assets/shadow_hand/right_hand.xml")
        _XML_SHADOW_HAND_LEFT = Path(_MJ_SIM / "assets/shadow_hand/left_hand.xml")

        shadow_hand_right = mjcf.from_path(_XML_SHADOW_HAND_RIGHT)
        shadow_hand_left = mjcf.from_path(_XML_SHADOW_HAND_LEFT)

        # Attach to scene
        right_hand = scene.attach(shadow_hand_right)
        left_hand = scene.attach(shadow_hand_left)

        # Get palm frames (now children of wrist)
        right_palm = shadow_hand_right.find("body", "rh_palm")
        left_palm = shadow_hand_left.find("body", "lh_palm")

        right_hand.pos = [-0.5, -0.3, 0.3]
        left_hand.pos = [-0.5, 0.3, 0.3]
        del right_hand.quat
        del left_hand.quat
        right_hand.axisangle = [1, 0, 0, np.pi]
        left_hand.axisangle = [1, 0, 0, np.pi]

        # Add free joints
        right_hand.add("freejoint")
        left_hand.add("freejoint")

        # Create mocap bodies
        right_mocap = scene.worldbody.add(
            "body",
            name="right_mocap",
            mocap="true",
            pos=right_hand.pos,
            # quat=left_hand.quat,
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
            body2=f"{shadow_hand_right.model}/rh_forearm",
            solref="0.00000001 1",
        )

        scene.equality.add(
            "weld",
            name="weld_left_mocap",
            body1="left_mocap",
            body2=f"{shadow_hand_left.model}/lh_forearm",
            solref="0.00000001 1",
        )

        # Create model and data
        m = mj.MjModel.from_xml_string(scene.to_xml_string(), scene.get_assets())
        d = mj.MjData(m)

        # Step once to compute poses
        mj.mj_step(m, d)

        return m, d

    def spin(self, ss: SimSync):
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
            print(get_pose(self.model, self.data, "left_mocap", ObjType.BODY))
            print(
                get_pose(
                    self.model, self.data, "left_shadow_hand/lh_palm", ObjType.BODY
                )
            )

        if key is glfw.KEY_PERIOD:
            pass


if __name__ == "__main__":
    sim = MjSim()
    sim.run()
