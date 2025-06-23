from pathlib import Path

import glfw
import mujoco as mj
from dm_control import mjcf

from sims import BaseSim
from sims.base_sim import SimSync
from utils.mj import (
    get_contact_states,
)


class MjSim(BaseSim):
    def __init__(self):
        super().__init__()

        self._model, self._data = self.init()

        self.threads = [self.spin]

        # https://github.com/aftersomemath/mujoco/blob/e1ba2e6e2220758539f034b5a5ddbcdfdb4c6e34/model/double_pendulum/double_pendulum.py

    def init(self):
        # root
        _HERE = Path(__file__).parent.parent
        # scene path
        _XML_SCENE = Path(_HERE / "scenes/debug.xml")
        scene = mjcf.from_path(_XML_SCENE)

        # cube = scene.worldbody.add("body", name="prop", pos="0 0 0.13")
        # cube.add("geom", name="prop", type="box", size="0.01 0.01 0.01")

        sphere = scene.worldbody.add("body", name="prop", pos="0 0.1 0.13")
        sphere.add("geom", name="prop", type="sphere", size="0.01")
        sphere.add("freejoint")

        m = mj.MjModel.from_xml_string(scene.to_xml_string(), scene.get_assets())
        d = mj.MjData(m)

        # step once to compute the poses of objects
        mj.mj_step(m, d)

        return m, d

    def spin(self, ss: SimSync):
        while True:
            css = get_contact_states(self._data, self._model, "prop")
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
