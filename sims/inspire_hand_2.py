from enum import Enum
from pathlib import Path
from typing import Tuple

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
)


class InspireHand2(BaseRobot):
    class Type(Enum):
        LEFT = "left"
        RIGHT = "right"

    def __init__(
        self, model: mj.MjModel, data: mj.MjData, type: Type = Type.LEFT
    ) -> None:
        self._data = data
        self._model = model
        self._type = type.value

        self._info = RobotInfo(self._model, self.name)

    @property
    def info(self) -> RobotInfo:
        return self._info

    @property
    def data(self) -> mj.MjData:
        return self._data

    @property
    def model(self) -> mj.MjModel:
        return self._model

    @property
    def name(self) -> str:
        return f"inspire_hand_{self._type}"

    if __name__ == "__main__":

        class MjSim(BaseSim):
            def __init__(self):
                super().__init__()

                self._model, self._data = self.init()

                inspire_hand = InspireHand2(self._model, self._data)

                print(inspire_hand.info)

                self.threads = [self.spin]

            def init(self) -> Tuple[mj.MjModel, mj.MjData]:
                # root
                _HERE = Path(__file__).parent.parent
                # scene path
                _XML_SCENE = Path(_HERE / "scenes/empty.xml")
                scene = mjcf.from_path(_XML_SCENE)

                # shadow hand path
                _XML_INSPIRE_HAND = Path(
                    # _HERE / "assets/inspire_hand/rh.xml"
                    _HERE / "assets/4ne1_g-10000_primitiv-kinematic_rev.C/out_left.xml"
                )
                inspire_hand = mjcf.from_path(_XML_INSPIRE_HAND)

                attachment_inspire_hand = scene.attach(inspire_hand)
                attachment_inspire_hand.pos = [0, 0, 0.2]
                attachment_inspire_hand.add("freejoint")

                m = mj.MjModel.from_xml_string(
                    scene.to_xml_string(), scene.get_assets()
                )
                d = mj.MjData(m)

                # step once to compute the poses of objects
                mj.mj_step(m, d)

                return m, d

            def spin(self, ss: SimSync):
                while True:
                    ss.step()

            @property
            def data(self):
                return self._data

            @property
            def model(self):
                return self._model

        sim = MjSim()

        sim.run()
