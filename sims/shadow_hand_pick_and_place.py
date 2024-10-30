import glfw
import mujoco as mj
import numpy as np
import spatialmath as sm

from robots import Mocap, ShadowHand
from sims import BaseSim
from sims.base_sim import SimSync
from utils.mj import (
    attach,
    get_mj_data,
    get_mj_model,
)


class MjSim(BaseSim):
    def __init__(self, scene_path: str = ""):
        super().__init__()
        self._model = get_mj_model(scene_path=scene_path)
        self._data = get_mj_data(self._model)

        self.sh = ShadowHand(self._data, self._model)

        attach(
            self._data,
            self._model,
            "attach",
            self.sh.name,
            self.sh.T_world_base,
            eq_solref=np.array([0.01, 2]),
        )

        self.mocap = Mocap(self.data, self.model)

        self.tasks = [self.script, self.log]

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
    scene_path = "scenes/shadow_hand_pick_and_place.xml"

    sim = MjSim(scene_path=scene_path)
    sim.run()
