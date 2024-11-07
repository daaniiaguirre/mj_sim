from pathlib import Path

import glfw
import mujoco as mj
import spatialmath as sm
from dm_control import mjcf

from robots.base_robot import BaseRobot
from sims import BaseSim
from sims.base_sim import SimSync
from utils.mj import (
    RobotInfo,
    get_bodies_in_contact,
    get_contact_states,
    get_geoms_in_contact,
)


class HandE(BaseRobot):
    def __init__(self, model: mj.MjModel, data: mj.MjData):
        super().__init__()
        self._model = model
        self._data = data
        self._name = "hande"
        self._info = RobotInfo(self._model, self._data, self._name)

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

        gs = get_geoms_in_contact(self._data, self._model)
        bs = get_bodies_in_contact(self._data, self._model)

        print(gs)
        print(bs)

        self.tasks = [self.spin]
        # self.tasks = [self.script, self.spin]
        # self.tasks = [self.script, self.log, self.spin]

    def init(self):
        # root
        _HERE = Path(__file__).parent.parent
        # scene path
        _XML_SCENE = Path(_HERE / "scenes/empty.xml")
        scene = mjcf.from_path(_XML_SCENE)

        # shadow hand path
        _XML_HANDE = Path(_HERE / "assets/robotiq_hande/hande.xml")
        hande = mjcf.from_path(_XML_HANDE)

        cube = scene.worldbody.add("body", name="test", pos="0 0 0.13")
        cube.add("geom", name="test", type="box", size="0.01 0.01 0.01")

        scene.attach(hande)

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


if __name__ == "__main__":
    sim = MjSim()
    sim.run()
