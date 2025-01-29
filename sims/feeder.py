from pathlib import Path

import glfw
import mujoco as mj
from dm_control import mjcf

from sims import BaseSim
from sims.base_sim import SimSync


class MjSim(BaseSim):
    def __init__(self):
        super().__init__()

        self._model, self._data = self.init()

        self.tasks = [self.spin]

    def init(self):
        # root
        _HERE = Path(__file__).parent.parent
        # scene path
        _XML_SCENE = Path(_HERE / "scenes/empty.xml")
        scene = mjcf.from_path(_XML_SCENE)

        _XML_FEEDER = Path(_HERE / "assets/props/feeder.xml")
        feeder = mjcf.from_path(_XML_FEEDER)

        feeder_body = feeder.worldbody.find("body", "feeder")
        feeder_body.pos = [0, 0, 0.1]

        scene.attach(feeder)

        particles_composite = scene.worldbody.add(
            "composite",
            type="particle",
            count="2 2 2",
            spacing="0.07",
            offset="0 0 0.3",
        )

        particles_composite.all_children()[0].size = "0.01"

        # m = mj.MjModel.from_xml_string(XML)
        m = mj.MjModel.from_xml_string(scene.to_xml_string(), scene.get_assets())
        d = mj.MjData(m)

        # step once to compute the poses of objects
        mj.mj_step(m, d)

        return m, d

    def spin(self, ss: SimSync):
        # reset

        # i = 0
        while True:
            # if i % interval == 0:
            #     self.data.actuator("x").ctrl = 0.01
            #     self.data.actuator("z").ctrl = 0.01
            # if i % reset_interval == 0:
            #     self.data.actuator("x").ctrl = 0.0
            #     self.data.actuator("z").ctrl = 0.0
            ss.step()
        #     i += 1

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
