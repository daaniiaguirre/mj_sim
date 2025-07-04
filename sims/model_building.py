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


class MjSim(BaseSim):
    def __init__(self):
        super().__init__()

        self._model, self._data = self.init()

        self.threads = [self.spin]

        # print(self.data.joint(0))

    def init(self):
        # root
        _HERE = Path(__file__).parent.parent
        # scene path
        _XML_SCENE = Path(_HERE / "scenes/empty.xml")
        scene = mj.MjSpec().from_file(_XML_SCENE.as_posix())

        print(_HERE)

        obj = mj.MjSpec().from_file(
            str(_HERE / "assets/HARTING/han_200A_crimp_module_big.xml")
        )

        b: mj.MjsBody = obj.worldbody.first_body()

        f = scene.worldbody.add_frame(pos=[0, 0, 0.05])
        b.add_freejoint()
        f.attach_body(b)

        scene.worldbody.add_body(name="dummy_cable", pos=[0.03, 0, 0.01]).add_geom(
            name="dummy_cable",
            type=mj.mjtGeom.mjGEOM_CAPSULE,
            size=[0.012, 0.012, 0.012],
            rgba=[0.2, 0.2, 0.2, 1],
            mass=0.001,
            friction=[0.3, 0.3, 0.3],
            solref=[0.0000001, 1],
            condim=4,
        )

        m = scene.compile()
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
