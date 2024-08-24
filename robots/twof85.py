from collections import deque
from typing import Union

import mujoco as mj
import mujoco.viewer
import numpy as np
import spatialmath as sm

from robots import BaseRobot
from utils.mj import (
    get_site_pose,
    set_actuator_ctrl,
    RobotInfo,
    get_geoms_in_contact
)


class Twof85(BaseRobot):
    def __init__(self, args, data, model) -> None:
        self._args = args
        self._data = data
        self._model = model
        self.dt = self._model.opt.timestep

        self._info = RobotInfo(self._data, self._model, self.name)

        self.tcp_id = model.site("tcp").id

        # Task queue
        self._task_queue = deque()

    def step(self):
        """
        Perform a step in the controller.

        This method calls the `step()` method of the controller object.
        """
        if self._task_queue:
            ctrl_target = self._task_queue.popleft()
            self.set_ctrl(ctrl_target)
            

    @property
    def info(self) -> RobotInfo:
        return self._info

    @property
    def args(self):
        """
        Get the arguments for the UR5e robot.

        Returns:
                Arguments for the UR5e robot.
        """
        return self._args

    @property
    def data(self) -> mj.MjData:
        """
        Get the MuJoCo data object.

        Returns:
                MuJoCo data object.
        """
        return self._data

    @property
    def model(self) -> mj.MjModel:
        """
        Get the MuJoCo model object.

        Returns:
                MuJoCo model object.
        """
        return self._model

    @property
    def name(self) -> str:
        """
        Get the name of the UR5e robot.

        Returns:
                Name of the UR5e robot.
        """
        return "2f85"

    def get_ee_pose(self) -> sm.SE3:
        return get_site_pose(self._data, "tcp")

    def set_ctrl(self, x: Union[list, np.ndarray]) -> None:
        set_actuator_ctrl(self._data, self.info.actuator_names[0], x[0])
        # self._data.ctrl[self._actuator_ids] = x[self._actuator_ids]
