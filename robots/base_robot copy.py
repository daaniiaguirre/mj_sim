from abc import ABC, abstractmethod
from typing import List, Union

import numpy as np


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
    @abstractmethod
    def ctrl(self) -> List[float]:
        """
        The control signal sent to the robot's actuator(s).
        """
        raise NotImplementedError("property 'ctrl' must be implemented in robot.")

    @property
    @abstractmethod
    def J(self) -> np.ndarray:
        """
        Full Jacobian of the robot.
        """
        raise NotImplementedError("property 'J' must be implemented in robot.")

    @property
    @abstractmethod
    def Jp(self) -> np.ndarray:
        """
        Position Jacobian of the robot.
        """
        raise NotImplementedError("property 'Jp' must be implemented in robot.")

    @property
    @abstractmethod
    def Jo(self) -> np.ndarray:
        """
        Orientation Jacobian of the robot.
        """
        raise NotImplementedError("property 'Jo' must be implemented in robot.")

    @property
    @abstractmethod
    def c(self) -> np.ndarray:
        """
        bias force: Coriolis, centrifugal, gravitational
        """
        raise NotImplementedError("property 'c' must be implemented in robot.")

    @property
    @abstractmethod
    def Mx(self) -> np.ndarray:
        """
        Mass-Inertia matrix of the robot in task space.
        """
        raise NotImplementedError("property 'Mx' must be implemented in robot.")

    @property
    @abstractmethod
    def Mq(self) -> np.ndarray:
        """
        Mass-Inertia matrix of the robot in configuration space.
        """
        raise NotImplementedError("property 'Mq' must be implemented in robot.")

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
