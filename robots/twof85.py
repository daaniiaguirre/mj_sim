from collections import deque
from typing import List, Union

import mujoco as mj
import mujoco.viewer
import numpy as np
import spatialmath as sm

from robots import BaseRobot
from utils.mj import (
    get_actuator_ctrl,
    get_actuator_id,
    get_actuator_range,
    get_base_body_name,
    get_body_id,
    get_joint_ddq,
    get_joint_dq,
    get_joint_q,
    get_joint_range,
    get_model_actuator_names,
    get_model_body_names,
    get_model_geom_names,
    get_model_joint_names,
    get_site_pose,
    set_actuator_ctrl,
)


class Twof85(BaseRobot):
    def __init__(self, args, data, model) -> None:
        self._args = args
        self._data = data
        self._model = model
        self.dt = self._model.opt.timestep

        self._actuator_names = get_model_actuator_names(self._model, self.name)
        self._joint_names = get_model_joint_names(self._model, self.name)
        self._geom_names = get_model_geom_names(self._model, self.name)
        self._body_names = get_model_body_names(self._model, self.name)
        self._base_body_name = get_base_body_name(self._data, self._model, self.name)[1]

        self._actuator_ids = [
            get_actuator_id(self._model, an) for an in self._actuator_names
        ]

        self._body_ids = [get_body_id(self._model, bn) for bn in self._body_names]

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

    @property
    def n_actuators(self) -> int:
        """
        Get the number of actuators.

        Returns:
                Number of actuators.
        """
        return len(self._actuator_names)

    @property
    def n_joints(self) -> int:
        """
        Get the number of joints.

        Returns:
                Number of joints.
        """
        return len(self._joint_names)

    @property
    def actuator_values(self) -> List[float]:
        """
        Get the values of the actuators.

        Returns:
                List of actuator values.
        """
        return [get_actuator_ctrl(self._data, an) for an in self._actuator_names]

    @property
    def joint_names(self) -> List[str]:
        """
        Get the names of the joints.

        Returns:
                List of joint names.
        """
        return self._joint_names

    @property
    def actuator_names(self) -> List[str]:
        """
        Get the names of the actuators.

        Returns:
                List of actuator names.
        """
        return self._actuator_names

    @property
    def body_names(self) -> List[str]:
        """
        Get the names of the bodies.

        Returns:
                List of body names.
        """
        return self._body_names

    @property
    def joint_limits(self) -> np.ndarray:
        """
        Get the joint limits.

        Returns:
                Joint limits as a numpy array.
        """
        return np.array([get_joint_range(self.model, jn) for jn in self.joint_names]).T

    @property
    def actuator_limits(self) -> np.ndarray:
        """
        Get the actuator limits.

        Returns:
                Actuator limits as a numpy array.
        """
        return np.array(
            [get_actuator_range(self.model, an) for an in self.actuator_names]
        ).T

    @property
    def q(self) -> np.ndarray:
        """
        Get the joint positions.

        Returns:
                Joint positions as a numpy array.
        """
        return np.array([get_joint_q(self._data, jn) for jn in self.joint_names])

    @property
    def dq(self) -> np.ndarray:
        """
        Get the joint velocities.

        Returns:
                Joint velocities as a numpy array.
        """
        return np.array([get_joint_dq(self._data, jn) for jn in self.joint_names])

    @property
    def ddq(self) -> np.ndarray:
        """
        Get the joint accelerations.

        Returns:
                Joint accelerations as a numpy array.
        """
        return np.array([get_joint_ddq(self._data, jn) for jn in self.joint_names])

    def get_ee_pose(self) -> sm.SE3:
        return get_site_pose(self._data, "tcp")

    def set_ctrl(self, x: Union[list, np.ndarray]) -> None:
        print(self._actuator_names, x)
        set_actuator_ctrl(self._data, self._actuator_names[0], x[0])
        # self._data.ctrl[self._actuator_ids] = x[self._actuator_ids]

    @property
    def ctrl(self):
        return 0
