from collections import deque
from typing import Union

import numpy as np
import spatialmath as sm

from ctrl.base_ctrl import BaseController
from robots import BaseRobot
from utils.mj import get_mocap_pose, get_site_pose, set_mocap_pose, site_name2id
from utils.sm import ctraj


class Mocap(BaseController):
    """
    A controller class for handling motion capture (Mocap) data and robot transformations.
    """

    def __init__(self, robot: BaseRobot, mocap_name: str = "mocap") -> None:
        """
        Initialize the Mocap controller.

        Parameters
        ----------
        args : Namespace
            Arguments for the controller.
        robot : Robot
            Robot instance with model and data attributes.
        """
        self._data = robot.data
        self._model = robot.model
        self.robot = robot
        self._name = mocap_name

        if "tcp" in self.robot.info.site_names:
            self.tcp_id = [
                site_name2id(self._model, sn)
                for sn in self.robot.info.site_names
                if "tcp" in sn.lower()
            ][0]
            self.T_target = get_site_pose(self._data, self._model, self.tcp_id)
            self._T_mocap_tcp = self._T_world_mocap.inv() @ self._T_world_tcp
        else:
            self.T_target = get_mocap_pose(self._data, self._model, self._name)
            self._T_mocap_tcp = sm.SE3(np.eye(4))

        self._task_queue = deque()
        self.T_w_mocap = sm.SE3.Trans(0, 0, 0.1)

        self.test = True
        self.revalibrate_T_mocap_tcp = False

    @property
    def name(self) -> str:
        return self._name

    def step(self) -> None:
        """
        Perform a single step of the Mocap controller, updating the robot pose based on mocap data.
        """
        # T_w_mocap = self.T_target
        if self._task_queue:
            if self.revalibrate_T_mocap_tcp:
                self._T_mocap_tcp = self._T_world_mocap.inv() @ self._T_world_tcp
                self.revalibrate_T_mocap_tcp = False
            self.T_target = self._task_queue.popleft()
            self.T_w_mocap = self.T_target @ self._T_mocap_tcp.inv()
        else:
            self.revalibrate_T_mocap_tcp = True
        set_mocap_pose(self._data, self._model, self._name, self.T_w_mocap)

    @property
    def _T_world_tcp(self) -> sm.SE3:
        """
        Get the transformation matrix from the world frame to the TCP (Tool Center Point).

        Returns
        -------
        sm.SE3
            Transformation matrix from world to TCP.
        """
        return get_site_pose(self._data, self._model, self.tcp_id)

    @property
    def _T_world_mocap(self) -> sm.SE3:
        """
        Get the transformation matrix from the world frame to the mocap system.

        Returns
        -------
        sm.SE3
            Transformation matrix from world to mocap system.
        """
        return get_mocap_pose(self._data, self._model, self._name)

    def move_l(
        self,
        T: sm.SE3,
        velocity: Union[list, np.ndarray] = 0.25,
        acceleration: Union[list, np.ndarray] = 1.2,
    ):
        """
        Move to a given position in task-space (or cartesian space)

        The robot guides the TCP at a defined velocity along a straight path to the end point defined by T.

        Args:
                T (sm.SE3): The desired end-effector pose in the base frame.
                velocity (Union[list, np.ndarray]): tool velocity [m/s]
                acceleration (Union[list, np.ndarray]): tool acceleration [m/s^2]

        Returns:
                success (bool): True if the move succeeds and False otherwise.
        """
        success = True

        # get the tcp pose in base frame
        T0 = self.robot.get_ee_pose()
        # T0 = self._T_world_mocap
        T1 = T

        # check if current and target is identical within some tolerance and abort if so.
        if T0 == T1:
            success = False
            return success

        # calculate trajectory duration based on provided velocity and difference of SE(3) matrices as differential motion.
        delta = T0.delta(T1)
        duration = np.linalg.norm(delta) / velocity

        with np.printoptions(precision=3, suppress=True):
            print(
                "> performing move_l:\n  from:\n"
                + str(T0)
                + "\n  to:\n"
                + str(T1)
                + "\n  duration:\t"
                + str("{:.3f}".format(duration))
                + " s"
            )

        trajectory_samples = int(duration * int(1 / self._model.opt.timestep))
        t_array = np.linspace(0.0, duration, num=trajectory_samples)

        c_traj = ctraj(T0, T1, t_array)

        # add task poses to the robot task queue
        for task_pose in c_traj:
            self._task_queue.append(task_pose)

        return success
