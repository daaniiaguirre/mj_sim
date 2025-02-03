from pathlib import Path

import glfw
import mujoco as mj
import spatialmath as sm
import spatialmath.base as smb
from dm_control import mjcf

from robots import Mocap, ShadowHand
from sims import BaseSim
from sims.base_sim import SimSync
from utils.sm import make_tf

class MjSim(BaseSim):
    def __init__(self):
        super().__init__()
        self._model, self._data = self.init()

        self.sh = ShadowHand(self.model, self.data)

        self.tasks = [self.spin]

        self.begin = False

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

        prop_base = prop.worldbody.find("body", "15_SBARB6200ZZ_30")

        prop_base.pos =  [0,0,0.5]

        scene.attach(prop)

        test = scene.worldbody.find("body","15_SBARB6200ZZ_30")
        test2 = scene.worldbody.find("body","15_SBARB6200ZZ_30/")

        print(scene.to_xml_string())
        print(test)
        print(test2)

        # shadow hand path
        _XML_SHADOW_HAND = Path(_MJ_SIM / "assets/shadow_hand/shadow_rh.xml")
        shadow_hand = mjcf.from_path(_XML_SHADOW_HAND)
        shadow_hand_base = shadow_hand.find("body", "rh_forearm_base")
        del shadow_hand_base.quat
        shadow_hand_base.axisangle = [0, 0, 1, 1.57]
        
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
            self.begin = True

    def control_loop(self):
        self.mocap.step()


if __name__ == "__main__":
    sim = MjSim()
    sim.run()
