from typing import List

import spatialmath as sm

from ctrl.base_ctrl import BaseController
from utils.mj import get_mocap_pose, set_mocap_pose
from utils.rtb import make_tf


class Mocap(BaseController):
    """
    A controller class for handling motion capture (Mocap) data and robot transformations.
    """

    def __init__(self, args: dict, robot) -> None:
        """
        Initialize the Mocap controller.

        Parameters
        ----------
        args : Namespace
            Arguments for the controller.
        robot : Robot
            Robot instance with model and data attributes.
        """
        self._args = args
        self._data = robot._data
        self._model = robot._model
        self.robot = robot

        self.tcp_id = self.robot.tcp_id
        self.T_target: List[sm.SE3] = []

        self._T_mocap_tcp = self._T_world_mocap.inv() @ self._T_world_tcp

    def step(self) -> None:
        """
        Perform a single step of the Mocap controller, updating the robot pose based on mocap data.
        """
        if len(self.T_target) > 0:
            T_mocap = self.T_target.pop(0) @ self._T_mocap_tcp.inv()
            set_mocap_pose(self._data, T_mocap)

    @property
    def _T_world_tcp(self) -> sm.SE3:
        """
        Get the transformation matrix from the world frame to the TCP (Tool Center Point).

        Returns
        -------
        sm.SE3
            Transformation matrix from world to TCP.
        """
        return make_tf(pos=self._data.site("tcp").xpos, ori=self._data.site("tcp").xmat)

    @property
    def _T_world_mocap(self) -> sm.SE3:
        """
        Get the transformation matrix from the world frame to the mocap system.

        Returns
        -------
        sm.SE3
            Transformation matrix from world to mocap system.
        """
        return get_mocap_pose(self._data)
