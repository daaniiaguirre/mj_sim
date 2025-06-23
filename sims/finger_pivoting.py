from pathlib import Path

import glfw
import mujoco as mj
import numpy as np
import spatialmath.base as smb
from dm_control import mjcf

from sims import BaseSim
from sims.base_sim import SimSync
from utils.mj import get_contact_states
from utils.sm import make_tf


class MjSim(BaseSim):
    def __init__(self):
        super().__init__()

        self._model, self._data = self.init()

        self.threads = [self.spin, self.log]

    def init(self):
        # root
        _HERE = Path(__file__).parent.parent
        # scene path
        _XML_SCENE = Path(_HERE / "scenes/empty.xml")
        scene = mjcf.from_path(_XML_SCENE)

        # look at the scene
        getattr(scene.visual, "global").azimuth = -178.64700780572414
        getattr(scene.visual, "global").elevation = -0.017346053772759384
        scene.statistic.center = [0.035, -0.04, 0.1]
        scene.statistic.extent = scene.statistic.extent * 0.5

        # Load finger asset
        _XML_FINGER = Path(_HERE / "assets/shadow_hand/finger.xml")
        finger = mjcf.from_path(_XML_FINGER)

        finger_base = finger.worldbody.find("body", "rh_mfknuckle")
        finger_base.pos = [0, 0, 0]

        scene.attach(finger)

        # prop
        prop = scene.worldbody.add(
            "body",
            name="prop",
            pos=" 0.015 -0.04 0.05",
            euler="0 1.57 0",
            # "body", name="prop", pos=" 0.015 -0.04 0.1", euler="0 1.57 0"
        )
        prop.add("geom", name="prop", type="cylinder", size="0.01 0.02")
        prop.add(
            "geom",
            name="prop_dir",
            type="cylinder",
            size="0.001 0.01",
            pos="0 0 0.02",
            euler="0 1.57 0",
            rgba="1 0 0 1",
            mass="0",
        )
        prop.add("joint", name="revolute", frictionloss="0.01")

        # m = mj.MjModel.from_xml_string(XML)
        m = mj.MjModel.from_xml_string(scene.to_xml_string(), scene.get_assets())
        d = mj.MjData(m)

        # step once to compute the poses of objects
        mj.mj_step(m, d)

        return m, d

    def spin(self, ss: SimSync):
        while True:
            ss.step()

    def log(self, ss: SimSync):
        while True:
            is_in_contact, css = get_contact_states(
                self.data,
                self.model,
                "finger/finger_tip",
            )
            # print(self.data.qfrc_passive)

            # if is_in_contact:
            #     F = np.linalg.norm(css[0].w_wrench)
            #     print(F)

            # print(css)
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


if __name__ == "__main__":
    sim = MjSim()
    sim.run()
