import enum
from collections import deque
from pathlib import Path

import mujoco as mj
from dm_control import mjcf

from robots import BaseRobot
from sims import BaseSim
from utils.mj import RobotInfo


class ShadowHand(BaseRobot):
    class Type(enum.Enum):
        RIGHT = "right"
        LEFT = "left"

    def __init__(
        self, model: mj.MjModel, data: mj.MjData, type: Type = Type.RIGHT, args=None
    ) -> None:
        self._args = args
        self._data = data
        self._model = model
        self._name = f"{type.value}_shadow_hand"

        self._info = RobotInfo(self._model, self._data, self.name)

        self._task_queue = deque()

    @property
    def data(self) -> mj.MjData:
        return self._data

    @property
    def model(self) -> mj.MjModel:
        return self._model

    @property
    def name(self) -> str:
        return self._name

    @property
    def info(self) -> RobotInfo:
        return self._info

    def step(self) -> None:
        if self._task_queue:
            ctrl_target = self._task_queue.popleft()
            self.set_ctrl(ctrl_target)


if __name__ == "__main__":
    scene_path = "assets/shadow_hand/scene_right.xml"

    class MjSim(BaseSim):
        def __init__(self, scene_path: str):
            super().__init__()

            self._model, self._data = self.init()

            sh = ShadowHand(self._data, self._model)

        def init(self) -> tuple[mj.MjModel, mj.MjData]:
            # root
            _HERE = Path(__file__).parent.parent
            # scene path
            _XML_SCENE = Path(_HERE / "scenes/empty.xml")
            scene = mjcf.from_path(_XML_SCENE)

            # shadow hand path
            _XML_SHADOW_HAND = Path(_HERE / "assets/shadow_hand/right_hand.xml")
            shadow_hand = mjcf.from_path(_XML_SHADOW_HAND)

            m = mj.MjModel.from_xml_string(scene.to_xml_string(), scene.get_assets())
            d = mj.MjData(m)

            # step once to compute the poses of objects
            mj.mj_step(m, d)

            return m, d

        @property
        def data(self):
            return self._data

        @property
        def model(self):
            return self._model

    sim = MjSim(scene_path=scene_path)

    sim.run()
