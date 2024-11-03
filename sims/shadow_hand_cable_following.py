from pathlib import Path

import glfw
import mujoco as mj
import spatialmath as sm
from dm_control import mjcf

from robots import Mocap, ShadowHand
from sims import BaseSim
from sims.base_sim import SimSync


class MjSim(BaseSim):
    def __init__(self):
        super().__init__()
        self._model, self._data = self.init()

        self.sh = ShadowHand(self._data, self._model)

        self.mocap = Mocap(self.data, self.model)

        self.tasks = [self.script, self.log]

    def init(self):
        # root
        _HERE = Path(__file__).parent
        # scene path
        _XML_SCENE = Path("scene/empty.xml")

        scene_empty = mjcf.from_path(_XML_SCENE)

        # spawn shadow hand
        _SHADOW_HAND_XML = Path("")
        pass

    def script(self, ss: SimSync):
        print("Move to (0,0,1) in meters...")
        self.mocap.move_l(sm.SE3.Tz(1), ss)
        print("Move to (1,0,0) in meters...")
        self.mocap.move_l(sm.SE3.Tx(1), ss)

        # once moved, make sure that the target of the mocap is where it currently is
        self.mocap.T_target = self.mocap.T_world_base

    def log(self, ss: SimSync):
        for i in range(100):
            print(f"I logged {i}")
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

    def control_loop(self):
        self.mocap.step()


if __name__ == "__main__":
    sim = MjSim()
    sim.run()
