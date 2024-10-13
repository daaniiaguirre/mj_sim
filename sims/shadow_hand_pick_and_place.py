import glfw
import mujoco as mj

from ctrl.mocap import Mocap
from robots import ShadowHand
from sims import BaseSim
from utils.mj import attach, get_mj_data, get_mj_model


class MjSim(BaseSim):
    def __init__(self, scene_path: str = ""):
        super().__init__()
        self._model = get_mj_model(scene_path=scene_path)
        self._data = get_mj_data(self._model)

        self.sh = ShadowHand(self._data, self._model)

        attach(self._data, self._model, "attach", self.sh.name, self.sh.T_world_base)

        self.controller = Mocap(self.sh)

    @property
    def data(self) -> mj.MjData:
        return self._data

    @property
    def model(self) -> mj.MjModel:
        return self._model

    def keyboard_callback(self, key: int):
        if key is glfw.KEY_SPACE:
            print("moving...")

    def control_loop(self):
        self.controller.step()


if __name__ == "__main__":
    scene_path = "scenes/shadow_hand_pick_and_place.xml"

    sim = MjSim(scene_path=scene_path)

    sim.run()
