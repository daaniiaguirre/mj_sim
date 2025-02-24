from pathlib import Path

import glfw
import mujoco as mj
from dm_control import mjcf

from robots.base_robot import BaseRobot
from sims import BaseSim
from sims.base_sim import SimSync
from utils.mj import (
    RobotInfo,
    get_contact_states,
)


class HandE(BaseRobot):
    def __init__(self, model: mj.MjModel, data: mj.MjData):
        super().__init__()
        self._model = model
        self._data = data
        self._name = "hande"
        self._info = RobotInfo(self._model, self._name)

    @property
    def name(self) -> str:
        return self._name

    @property
    def model(self) -> mj.MjModel:
        return self._model

    @property
    def data(self) -> mj.MjData:
        return self._data

    @property
    def info(self) -> RobotInfo:
        return self._info

    @property
    def step(self) -> None:
        return


class MjSim(BaseSim):
    def __init__(self):
        super().__init__()

        self._model, self._data = self.init()

        self.hande = HandE(self._model, self._data)

        self.tasks = [self.spin]

        print(self.data.joint(0))

    def init(self):
        # root
        _HERE = Path(__file__).parent.parent
        # scene path
        _XML_SCENE = Path(_HERE / "scenes/debug.xml")
        scene = mjcf.from_path(_XML_SCENE)

        prop = scene.worldbody.add("body", name="prop", pos="0 0 0.13")
        prop.add("freejoint")
        prop.add("geom", name="prop", type="sphere", size="0.1")

        m = mj.MjModel.from_xml_string(scene.to_xml_string(), scene.get_assets())
        d = mj.MjData(m)

        # step once to compute the poses of objects
        mj.mj_step(m, d)

        return m, d

    def spin(self, ss: SimSync):
        while True:
            in_contact, css = get_contact_states(self._data, self._model, "prop")
            if in_contact:
                p = css[0].pos
                n = css[0].normal
                d = css[0].dist
                print(n, n * d, p, (p - n * d), (p + n * d))
                p -= n * d
                print("{:.5f}".format(p[2]), "{:.5f}".format(css[0].pos[2]), "{:.5f}".format(css[0].dist),len(css))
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
