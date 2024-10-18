import glfw
import mujoco as mj
import numpy as np
import spatialmath as sm

from robots import Mocap, ShadowHand
from sims import BaseSim
from utils.mj import (
    attach,
    get_geom_pose,
    get_mj_data,
)
from utils.sm import make_tf


class MjSim(BaseSim):
    def __init__(self, scene_path: str = ""):
        super().__init__()
        self._specs = mj.MjSpec.from_file(scene_path)
        self._model = self._specs.compile()
        # self._model = get_mj_model(scene_path=scene_path)
        self._data = get_mj_data(self._model)

        self.sh = ShadowHand(self._data, self._model)

        self.sh.info.print()

        attach(
            self._data,
            self._model,
            "attach",
            self.sh.name,
            self.sh.T_world_base,
            eq_solref=np.array([0.01, 2]),
        )

        self.mocap = Mocap(self.data, self.model)

        self.mocap.info.print()

    @property
    def data(self) -> mj.MjData:
        return self._data

    @property
    def model(self) -> mj.MjModel:
        return self._model

    def keyboard_callback(self, key: int):
        if key is glfw.KEY_SPACE:
            print("moving...")
            T_target = get_geom_pose(self._data, self._model, "prop") @ sm.SE3.Tz(0.3)
            T = make_tf(
                pos=T_target.t, ori=self.sh.get_ee_pose() @ sm.SE3.Rx(90, "deg")
            )
            self.mocap.move_l(T, velocity=0.2)

        if key is glfw.KEY_PERIOD:
            self.spawn()

    def control_loop(self):
        self.mocap.step()


if __name__ == "__main__":
    scene_path = "scenes/shadow_hand_pick_and_place.xml"

    sim = MjSim(scene_path=scene_path)

    sim.run()
