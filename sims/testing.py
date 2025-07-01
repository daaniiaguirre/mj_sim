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

    def build_body(self, spec: mj.MjSpec) -> mj.MjSpec:
        body = spec.worldbody.add_body(name="testing", pos=[0, 0, 0.5])
        body.add_geom(
            name="box", type=mj.mjtGeom.mjGEOM_BOX, size=[0.025, 0.035, 0.015]
        )
        body.add_geom(
            name="arm",
            pos=[0, 0.1 + 0.035, 0],
            euler=[1.57, 0, 0],
            type=mj.mjtGeom.mjGEOM_CYLINDER,
            size=[0.003, 0.1, 0.1],
        )
        body.add_joint(name="ball", type=mj.mjtJoint.mjJNT_BALL, pos=[0, 0.1, 0])
        b = body.add_body(
            name="test",
            pos=[0, 0.1 + 0.035 + 0.035, 0],
            euler=[1.57, 0, 0],
        )
        b.add_geom(
            name="test2",
            type=mj.mjtGeom.mjGEOM_CYLINDER,
            size=[0.003, 0.1, 0.1],
        )
        b.add_joint(name="slide", type=mj.mjtJoint.mjJNT_SLIDE)

        print(spec.to_xml())

        # body.add_joint(
        #     name="slide",
        #     type=mj.mjtJoint.mjJNT_SLIDE,
        #     pos=[0, 0.1, 0],
        #     axis=[1, 0, 0],
        #     range=[-0.1, 0.1],
        # )

        # body.add_freejoint()
        return spec

    def init(self):
        # root
        _HERE = Path(__file__).parent.parent
        # scene path
        _XML_SCENE = Path(_HERE / "scenes/empty.xml")
        scene = mj.MjSpec().from_file(str(_XML_SCENE))

        scene = self.build_body(scene)

        m = scene.compile()
        # m = mj.MjModel.from_xml_string(scene.to_xml_string(), scene.get_assets())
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
