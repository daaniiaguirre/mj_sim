import math
from collections import deque
from typing import List, Union

import mujoco as mj
import mujoco.viewer
import numpy as np
import spatialmath as sm

from ctrl.diffik.diffik import DiffIk
from ctrl.opspace.opspace import OpSpace

# from ctrl.dmp_position import DMPPosition
from robots.base_robot import BaseRobot
from sims.base_sim import SimSync, sleep
from utils.mj import (
    ObjType,
    RobotInfo,
    name2id,
)
from utils.sm import ctraj, jtraj


class FrankaPanda(BaseRobot):
    def __init__(self, model: mj.MjModel, data: mj.MjData) -> None:
        self._data = data
        self._model = model
        self.dt = self._model.opt.timestep

        self.home_qpos = [2.8, -1.5708, 1.5708, -1.5708, -1.5708, 0]
        self._task_queue = deque()

        self._info = RobotInfo(self._model, self.name)

        self.tcp_id = name2id(self._model, f"{self.name}/attachment_site", ObjType.SITE)
        self.controller = OpSpace(self)
        self.controller = DiffIk(self)

    def step(self):
        """
        Perform a step in the controller.

        This method calls the `step()` method of the controller object and
        before doing so it checks if there are any tasks to be performed in
        the robot task queue (URRobot._task_queue)
        """
        if self._task_queue:
            task_pose = self._task_queue.popleft()
            self.set_ee_pose(T=task_pose)

        x = self.controller.step()
        self.set_ctrl(x)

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
        return "panda"

    @property
    def actuator_values(self) -> List[float]:
        """
        Get the values of the actuators.

        Returns
        ----------
                List of actuator values.
        """
        return [self.data.actuator(an).ctrl[0] for an in self.info.actuator_names]

    def get_ee_pose(self) -> sm.SE3:
        """
        Get the end-effector pose for the UR robot.

        Returns
        ----------
                T (sm.SE3): The end-effector pose in the base frame.
        """
        return self.fk(self.q)

    def set_ee_pose(self, T: sm.SE3):
        """
        Set the desired end-effector pose for the UR robot.

        Args
        ----------
                T (sm.SE3): The desired end-effector pose in the base frame.
        """
        self.controller.T_target = T

    def move_l(
        self,
        T: sm.SE3,
        ss: SimSync,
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
        T_base_tcp: sm.SE3 = self.fk(self.q)
        T0 = T_base_tcp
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

        trajectory_samples = int(duration * int(1 / self.dt))
        t_array = np.linspace(0.0, duration, num=trajectory_samples)

        c_traj = ctraj(T0, T1, t_array)

        # Add task poses to the task queue
        for task_pose in c_traj:
            self.controller.T_target = task_pose
            x = self.controller.step()
            self.set_ctrl(x)
            sleep(self.model.opt.timestep, ss, self.model)
        return success

    def move_j(
        self,
        q: Union[list, np.ndarray],
        ss: SimSync,
        velocity: Union[list, np.ndarray] = 1.05,
        acceleration: Union[list, np.ndarray] = 1.4,
    ):
        """
        Move to a given joint position in joint-space.

        The robot moves the joints to achieve the fastest path to the end point. The fastest
        path is generally not the shortest path and is thus not a straight line. As the
        motions of the robot axes are rotational, curved paths can be executed faster than
        straight paths. The exact path of the motion cannot be predicted.

        Args:
                q (Union[list, np.ndarray]): q specifies joint positions of the robot axes [radians].
                velocity (Union[list, np.ndarray]): joint velocity [rad/s]
                acceleration (Union[list, np.ndarray]): joint acceleration [rad/s^2]

        Returns:
                success (bool): True if the move succeeds and False otherwise.
        """
        success = True

        current_q = self.q
        target_q = np.array(q)

        # check if current and target is identical within some tolerance and abort if so.
        if np.allclose(current_q, target_q):
            success = False
            return success

        # calculate trajectory duration based on provided velocity and leading axis movement.
        max_dist = 0.0
        for i in range(0, 6):
            max_dist = max(max_dist, math.fabs(current_q[i] - target_q[i]))
        duration = max_dist / velocity
        with np.printoptions(precision=3, suppress=True):
            print(
                "> performing move_j:\n\tfrom\t\t:\t"
                + str(current_q)
                + "\n\tto\t\t:\t"
                + str(target_q)
                + "\n\tduration\t:\t"
                + str("{:.3f}".format(duration))
                + " s"
            )
        trajectory_samples = int(duration * int(1 / self.dt))
        t_array = np.linspace(0.0, duration, num=trajectory_samples)
        j_traj = jtraj(current_q, target_q, t_array).q

        for joint_q in j_traj:
            task_pose = self.fk(joint_q)
            self.controller.T_target = task_pose
            sleep(self.model.opt.timestep, ss, self.model)
        return success

    def move_traj(self, T: Union[sm.SE3, List], ss: SimSync) -> None:
        """
        Move the robot along a given trajectory.

        This function enqueues a series of task poses for the robot to follow sequentially.

        Args
        ----------
                T (Union[sm.SE3, List]): List of desired end-effector poses in the base frame.
        """
        # add task poses to the robot task queue
        for task_pose in T:
            self.controller.T_target = task_pose
            sleep(self.model.opt.timestep, ss, self.model)
