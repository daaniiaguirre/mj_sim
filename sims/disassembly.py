import glfw
import mujoco as mj

from robots import URRobot
from sims import BaseSim
from utils.mj import attach, get_mj_data, get_mj_model


class MjSim(BaseSim):
    def __init__(self, scene_path: str = ""):
        super().__init__()
        self._model = get_mj_model(scene_path=scene_path)
        self._data = get_mj_data(self._model)

        self.ur5e = URRobot(self._data, self._model)

        attach(
            self._data,
            self._model,
            "attach",
            "2f85",
            self.ur5e.T_world_base @ self.ur5e.get_ee_pose(),
        )

        print(self._model.body("BolzenGross"))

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
        print(self._data.body("BolzenGross").xpos)
        self.ur5e.step()


if __name__ == "__main__":
    scene_path = "scenes/disassembly.xml"

    sim = MjSim(scene_path=scene_path)

    sim.run()
