from abc import ABC, abstractmethod
from typing import List, Union

import mujoco as mj
import numpy as np
import spatialmath as sm

from utils.mj import get_body_pose, get_site_id


class BaseRobot(ABC):
    pass

    @property
    @abstractmethod
    def name(self) -> str:
        """
        Name of the robot.
        """
        raise NotImplementedError("property 'name' must be implemented in robot.")

    @property
    @abstractmethod
    def q(self) -> List[float]:
        """
        The joint positions of the robot.
        """
        raise NotImplementedError("property 'q' must be implemented in robot.")

    @property
    @abstractmethod
    def dq(self) -> List[float]:
        """
        The joint velocities of the robot.
        """
        raise NotImplementedError("property 'dq' must be implemented in robot.")

    @property
    @abstractmethod
    def ddq(self) -> List[float]:
        """
        The joint accelerations of the robot.
        """
        raise NotImplementedError("property 'ddq' must be implemented in robot.")

    @property
    def T_world_base(self) -> sm.SE3:
        return get_body_pose(self._data, self._base_body_name)

    @property
    # @abstractmethod
    def ctrl(self) -> List[float]:
        """
        The control signal sent to the robot's actuator(s).
        """
        raise NotImplementedError("property 'ctrl' must be implemented in robot.")

    @property
    def Jp(self) -> np.ndarray:
        """
        Get the position Jacobian in base frame.

        Returns
        ----------
                Position Jacobian as a numpy array.
        """
        sys_J = np.zeros((6, self._model.nv))
        mj.mj_jacSite(
            self._model,
            self._data,
            sys_J[:3],
            sys_J[3:],
            get_site_id(self._data, "tcp"),
            # self._data.site("tcp").id,
        )
        self._Jp = self.T_world_base.R @ sys_J[:3]
        return self._Jp[:, self._joint_ids]

    @property
    def Jo(self) -> np.ndarray:
        """
        Get the orientation Jacobian in base frame.

        Returns
        ----------
                Orientation Jacobian as a numpy array.
        """
        # Jacobian.
        sys_J = np.zeros((6, self._model.nv))
        mj.mj_jacSite(
            self._model,
            self._data,
            sys_J[:3],
            sys_J[3:],
            get_site_id(self._data, "tcp"),
        )
        # transform into base frame
        self._Jo = self.T_world_base.R @ sys_J[3:]
        return self._Jo[:, self._joint_ids]

    @property
    def J(self) -> np.ndarray:
        """
        Get the full Jacobian in base frame.

        Returns
        ----------
                Full Jacobian as a numpy array.
        """
        return np.vstack((self.Jp, self.Jo))

    @property
    def c(self) -> np.ndarray:
        """
        bias force: Coriolis, centrifugal, gravitational
        """
        return self._data.qfrc_bias[self._joint_ids]

    @property
    def Mq(self) -> np.ndarray:
        """
        Getter property for the inertia matrix M(q) in joint space.

        Returns
        ----------
        - numpy.ndarray: Symmetric inertia matrix in joint space.
        """
        sys_Mq_inv = np.zeros((self._model.nv, self._model.nv))

        mj.mj_solveM(self._model, self._data, sys_Mq_inv, np.eye(self._model.nv))

        Mq_inv = sys_Mq_inv[np.ix_(self._joint_ids, self._joint_ids)]

        if abs(np.linalg.det(Mq_inv)) >= 1e-2:
            self._Mq = np.linalg.inv(Mq_inv)
        else:
            self._Mq = np.linalg.pinv(Mq_inv, rcond=1e-2)
        return self._Mq

    @property
    def Mx(self) -> np.ndarray:
        """
        Getter property for the inertia matrix M(q) in task space.

        Returns
        ----------
        - numpy.ndarray: Symmetric inertia matrix in task space.
        """
        Mx_inv = self.J @ np.linalg.inv(self.Mq) @ self.J.T

        if abs(np.linalg.det(Mx_inv)) >= 1e-2:
            self._Mx = np.linalg.inv(Mx_inv)
        else:
            self._Mx = np.linalg.pinv(Mx_inv, rcond=1e-2)

        return self._Mx

    @abstractmethod
    def set_ctrl(self, x: Union[list, np.ndarray]) -> None:
        """
        This function sends the control signal to the simulated robot.

        Args
        ----------
                x (Union[list, np.ndarray]): control signal
        """
        raise NotImplementedError("method 'set_ctrl' must be implemented in robot.")

    @abstractmethod
    def step(self) -> None:
        """
        Perform a step in the controller.

        This method calls the `step()` method of the controller object and
        before doing so it checks if there are any tasks to be performed in
        the robot task queue
        """
        raise NotImplementedError("method 'step' must be implemented in robot.")
