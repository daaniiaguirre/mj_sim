import enum
from collections import deque

import mujoco as mj
import spatialmath as sm

from robots import BaseRobot
from sims import BaseSim
from utils.mj import RobotInfo, get_mj_data, get_mj_model, get_site_pose, site_name2id


class ShadowHand(BaseRobot):
    class Type(enum.Enum):
        RIGHT = "rh"
        LEFT = "lh"

    def __init__(
        self, data: mj.MjData, model: mj.MjModel, type: Type = Type.RIGHT, args=None
    ) -> None:
        self._args = args
        self._data = data
        self._model = model
        self._name = type.value

        self._info = RobotInfo(self._data, self._model, self.name)

        self._task_queue = deque()

        self.tcp_id = site_name2id(self._model, "tcp")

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

    def get_ee_pose(self) -> sm.SE3:
        return get_site_pose(self._data, self._model, "tcp")


if __name__ == "__main__":
    scene_path = "assets/shadow_hand/scene_right.xml"

    class MjSim(BaseSim):
        def __init__(self, scene_path: str):
            super().__init__()

            self._model = get_mj_model(scene_path=scene_path)
            self._data = get_mj_data(self._model)

            sh = ShadowHand(self._data, self._model)

        @property
        def data(self):
            return self._data

        @property
        def model(self):
            return self._model

    sim = MjSim(scene_path=scene_path)

    sim.run()
