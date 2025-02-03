from pathlib import Path

import glfw
import mujoco as mj
from dm_control import mjcf

from robots import ShadowHand
from sims import BaseSim
from sims.base_sim import SimSync


class MjSim(BaseSim):
    def __init__(self):
        super().__init__()
        self._model, self._data = self.init()

        self.sh = ShadowHand(self.model, self.data)

        self.tasks = []
        # self.tasks = [self.spin]

        self.begin = False

    def init(self):
        # root
        _HERE = Path(__file__).parent.parent

        # scene path
        _XML_SCENE = Path(_HERE / "scenes/empty.xml")
        scene = mjcf.from_path(_XML_SCENE)

        # get global solref
        scene.option.o_solref = [0.00000001, 4]

        # prop
        cube = scene.worldbody.add("body", name="cube", pos="0.35 0 1.1")
        cube.add("geom", name="cube", type="box", size="0.02 0.02 0.02")

        # shadow hand path
        _XML_SHADOW_HAND = Path(_HERE / "assets/shadow_hand/shadow_rh.xml")
        shadow_hand = mjcf.from_path(_XML_SHADOW_HAND)

        shadow_hand_base = shadow_hand.find("body", "rh_forearm_base")
        del shadow_hand_base.quat
        # shadow_hand_base.axisangle = "0 1 0 1.57"

        # mocap_body = scene.worldbody.add(
        #     "body",
        #     name="mocap",
        #     pos="0 0 1",
        #     mocap="true",
        # )
        # mocap_geom = mocap_body.add(
        #     "geom", type="box", size="0.01 0.01 0.01", contype="0", conaffinity="0"
        # )
        # mocap_site = mocap_body.add("site")
        # mocap_site.attach(shadow_hand)

        scene.attach(shadow_hand)

        m = mj.MjModel.from_xml_string(scene.to_xml_string(), scene.get_assets())
        d = mj.MjData(m)

        # step once to compute the poses of objects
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


if __name__ == "__main__":
    sim = MjSim()
    sim.run()
