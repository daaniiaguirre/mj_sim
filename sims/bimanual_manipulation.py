import datetime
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
    get_contact_states,
    get_pose,
)
from utils.sm import make_tf


class MjSim(BaseSim):
    def __init__(self):
        super().__init__()

        self.prop = "15_SBARB6200ZZ_30"
        self.prop_name = f"{self.prop}/{self.prop}"

        self._model, self._data = self.init()

        self.sh_r = ShadowHand(self.model, self.data, type=ShadowHand.Type.RIGHT)
        self.sh_l = ShadowHand(self.model, self.data, type=ShadowHand.Type.LEFT)
        self.cam = Camera(self.model, self.data)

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

        scene.attach(prop)

        # shadow hand path
        _XML_SHADOW_HAND_RIGHT = Path(_MJ_SIM / "assets/shadow_hand/right_hand.xml")
        _XML_SHADOW_HAND_LEFT = Path(_MJ_SIM / "assets/shadow_hand/left_hand.xml")
        shadow_hand_right = mjcf.from_path(_XML_SHADOW_HAND_RIGHT)
        shadow_hand_left = mjcf.from_path(_XML_SHADOW_HAND_LEFT)

        shadow_hand_right_base = shadow_hand_right.find("body", "rh_forearm_base")
        shadow_hand_left_base = shadow_hand_left.find("body", "lh_forearm_base")

        shadow_hand_right_base.pos = [-0.1, 0, 0.1]
        shadow_hand_left_base.pos = [0.1, 0, 0.1]

        # add sites to finger tips
        for body in shadow_hand_right.find_all("body"):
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
        for body in shadow_hand_left.find_all("body"):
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

        scene.attach(shadow_hand_right)
        scene.attach(shadow_hand_left)

        m = mj.MjModel.from_xml_string(scene.to_xml_string(), scene.get_assets())
        d = mj.MjData(m)

        # step once to compute the poses of objects
        mj.mj_step(m, d)

        return m, d

    def spin(self, ss: SimSync):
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
            self.save_dataset()

        if key is glfw.KEY_PERIOD:
            pass


if __name__ == "__main__":
    sim = MjSim()
    sim.run()
