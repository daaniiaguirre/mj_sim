from collections import deque
from enum import Enum
from pathlib import Path
from typing import Tuple, Union

import mujoco as mj
import mujoco.viewer
import numpy as np
import spatialmath as sm
from dm_control import mjcf

from robots import BaseRobot
from sims.base_sim import BaseSim, SimSync
from utils.mj import ObjType, RobotInfo, get_geoms_in_contact, get_pose


class InspireHand(BaseRobot):
    class Type(Enum):
        LEFT = "left"
        RIGHT = "right"

    def __init__(
        self,
        model: mj.MjModel,
        data: mj.MjData,
        type: Type = Type.LEFT,
        name: str = "inspire_hand",
    ) -> None:
        self._name = name
        self._data = data
        self._model = model
        self._type = type.value

        # print("-----------")
        # print(self.name)
        # print(model.nu)
        # print([data.actuator(i).name for i in range(model.nu)])
        self._info = RobotInfo(self._model, self.name)

        # print("-----------")
        # print(self.info)
        # quit()

        self._task_queue = deque()

        # self.tcp_name = [sn for sn in self._info.site_names if "tcp" in sn][0]

    def step(self) -> None:
        if self._task_queue:
            ctrl_target = self._task_queue.popleft()
            self.set_ctrl(ctrl_target)

    @property
    def info(self) -> RobotInfo:
        return self._info

    @property
    def data(self) -> mj.MjData:
        """
        Get the MuJoCo data object.

        This property returns the MuJoCo data object associated with the robot. The `mj.MjData`
        object contains the dynamic state of the simulation, including positions, velocities, forces,
        and other simulation-specific data for the robot.

        Returns
        -------
        mj.MjData
            The MuJoCo data object containing the dynamic state of the simulation.
        """
        return self._data

    @property
    def model(self) -> mj.MjModel:
        """
        Get the MuJoCo model object.

        This property returns the MuJoCo model object associated with the robot. The `mj.MjModel`
        object represents the static model of the simulation, including the robot's physical
        structure, joint configurations, and other model-specific parameters.

        Returns
        -------
        mj.MjModel
            The MuJoCo model object representing the robot's static configuration.
        """
        return self._model

    @property
    def name(self) -> str:
        return self._name

    def get_ee_pose(self) -> sm.SE3:
        """
        Get the end-effector pose.

        This method retrieves the pose of the robot's end-effector, specifically the TCP (Tool Center
        Point). The pose is returned as an instance of `sm.SE3`, representing the position and
        orientation of the end-effector in 3D space.

        Returns
        -------
        sm.SE3
            The pose of the robot's end-effector (TCP) in 3D space.
        """
        return get_pose(self.model, self.data, self.tcp_name, ObjType.SITE)

    def move_ctrl(
        self,
        x: Union[list, int, float, np.ndarray],
        ss: SimSync,
        sleep_time: float = 1.0,
    ):
        if isinstance(x, (float, int)):
            x = [x]

        self.set_ctrl(x)
        t_step = int(sleep_time / self.model.opt.timestep)
        t = np.linspace(0, sleep_time, t_step)
        for _ in t:
            ss.step()
            # sleep(self.model.opt.timestep, ss, self.model)


if __name__ == "__main__":

    class MjSim(BaseSim):
        def __init__(self):
            super().__init__()

            self._model, self._data = self.init()

            inspire_hand = InspireHand(self._model, self._data)

            # print(inspire_hand.info)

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
                _HERE / "assets/inspire_hand/inspire_hand_left.xml"
            )
            inspire_hand = mjcf.from_path(_XML_INSPIRE_HAND)

            attachment_inspire_hand = scene.attach(inspire_hand)
            attachment_inspire_hand.pos = [0, 0, 0.2]
            # attachment_inspire_hand.add("freejoint")

            m = mj.MjModel.from_xml_string(scene.to_xml_string(), scene.get_assets())
            d = mj.MjData(m)

            # step once to compute the poses of objects
            mj.mj_step(m, d)

            return m, d

        def spin(self, ss: SimSync):
            while True:
                # input()
                css = get_geoms_in_contact(self.data, self.model)
                # print(css, len(css))
                ss.step()

        @property
        def data(self):
            return self._data

        @property
        def model(self):
            return self._model

    sim = MjSim()

    sim.run()
