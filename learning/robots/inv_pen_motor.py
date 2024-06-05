from typing import Union

import mujoco as mj
import mujoco.viewer
import numpy as np

from robots.base_robot import BaseRobot
from utils.mj import (
    get_actuator_ctrl,
    get_actuator_id,
    get_joint_ddq,
    get_joint_dq,
    get_joint_q,
)


class InvPenMotor(BaseRobot):
    def __init__(self, args, data, model) -> None:
        self._args = args
        self._data = data
        self._model = model
        self.dt = self._model.opt.timestep
        self._actuator_ids = [get_actuator_id(self._model, "motor")]

    def step(self):
        """
        Perform a step in the controller.

        This method calls the `step()` method of the controller object.
        """
        self.set_ctrl()

    @property
    def args(self):
        return self._args

    @property
    def data(self) -> mj.MjData:
        return self._data

    @property
    def model(self) -> mj.MjModel:
        return self._model

    @property
    def q(self) -> np.ndarray:
        return [get_joint_q(self._data, "pivot")]

    @property
    def dq(self) -> np.ndarray:
        return [get_joint_dq(self._data, "pivot")]

    @property
    def ddq(self) -> np.ndarray:
        return [get_joint_ddq(self._data, "pivot")]

    @property
    def J(self) -> np.ndarray:
        return None

    @property
    def Jo(self) -> np.ndarray:
        return None

    @property
    def Jp(self) -> np.ndarray:
        return None

    @property
    def Mx(self) -> np.ndarray:
        return None

    @property
    def Mq(self) -> np.ndarray:
        return None

    @property
    def name(self) -> np.ndarray:
        return "inverted_pendulum"

    @property
    def c(self) -> np.ndarray:
        return None

    @property
    def ctrl(self) -> np.ndarray:
        return [get_actuator_ctrl(self._data, "motor")]

    def set_ctrl(self, x: Union[list, np.ndarray]) -> None:
        self._data.ctrl[self._actuator_ids] = x[self._actuator_ids]


# J, Jo, Jp, Mq, Mx, c, ctrl, ddq, dq, name
