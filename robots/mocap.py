from collections import deque
from typing import Union

import mujoco as mj
import numpy as np
import spatialmath as sm

from robots import BaseRobot
from utils.mj import RobotInfo, get_mocap_pose, set_mocap_pose
from utils.sm import ctraj


class Mocap(BaseRobot):
    """
    A controller class for handling motion capture (Mocap) data and robot transformations.
    """

    def __init__(
        self, data: mj.MjData, model: mj.MjModel, mocap_name: str = "mocap_base"
    ) -> None:
        """
        Initialize the Mocap controller.

        Parameters
        ----------
        args : Namespace
            Arguments for the controller.
        robot : Robot
            Robot instance with model and data attributes.
        """
        self._data = data
        self._model = model
        self._name = mocap_name

        self._info = RobotInfo(self._data, self._model, self._name)

        self._task_queue = deque()

        self.T_target = self._T_world_mocap

    @property
    def name(self) -> str:
        return self._name

    @property
    def data(self) -> mj.MjData:
        self._data

    @property
    def model(self) -> mj.MjModel:
        self._model

    @property
    def info(self) -> RobotInfo:
        return self._info

    def step(self) -> None:
        """
        Perform a single step of the Mocap controller, updating the robot pose based on mocap data.
        """
        if self._task_queue:
            self.T_target = self._task_queue.popleft()
        set_mocap_pose(self._data, self._model, self._name, self.T_target)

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
        T0 = self._T_world_mocap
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
