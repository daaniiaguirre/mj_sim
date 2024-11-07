from pathlib import Path

import glfw
import mujoco as mj
from dm_control import mjcf

from robots.twof85 import Twof85
from sims import BaseSim
from sims.base_sim import SimSync
from utils.mj import (
    get_contact_states,
)


class MjSim(BaseSim):
    def __init__(self):
        super().__init__()

        self._model, self._data = self.init()

        self.twof85 = Twof85(self._model, self._data)

        self.tasks = [self.spin]

    def init(self):
        # root
        _HERE = Path(__file__).parent.parent
        # scene path
        _XML_SCENE = Path(_HERE / "scenes/empty.xml")
        scene = mjcf.from_path(_XML_SCENE)

        # shadow hand path
        _XML_2F85 = Path(_HERE / "assets/robotiq_2f85/2f85-gs.xml")
        twof85 = mjcf.from_path(_XML_2F85)

        cube = scene.worldbody.add("body", name="test", pos="0 0 0.16")
        cube.add("geom", name="test", type="box", size="0.01 0.01 0.01")

        _XML_GS_MINI = Path(_HERE / "assets/gelsight_mini/gelsight_mini.xml")
        gs_left = mjcf.from_path(_XML_GS_MINI)
        gs_right = mjcf.from_path(_XML_GS_MINI)

        twof85_left_attach_site = twof85.find("site", "left_attachment_site")
        twof85_right_attach_site = twof85.find("site", "right_attachment_site")

        twof85_left_attach_site.attach(gs_left)
        twof85_right_attach_site.attach(gs_right)

        scene.attach(twof85)

        m = mj.MjModel.from_xml_string(scene.to_xml_string(), scene.get_assets())
        d = mj.MjData(m)

        # step once to compute the poses of objects
        mj.mj_step(m, d)

        return m, d

    def spin(self, ss: SimSync):
        while True:
            css = get_contact_states(self._data, self._model, "test")
            print(css)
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
