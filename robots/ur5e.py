from typing import List, Union

import mujoco as mj
import mujoco.viewer
import numpy as np
import spatialmath as sm

from ctrl.diffik.diffik import DiffIk
from ctrl.dmp_position import DMPPosition

# from ctrl.opspace.opspace import OpSpace
from utils.mj import (
    actuator_id2name,
    get_actuator_ctrl,
    get_actuator_range,
    get_body_pose,
    get_joint_ddq,
    get_joint_dq,
    get_joint_q,
    get_joint_range,
    get_model_actuator_ids,
    get_model_body_ids,
    get_model_body_names,
    get_model_joint_ids,
    get_model_joint_names,
    get_sensor_data,
    get_site_id,
    set_actuator_ctrl,
    set_joint_q,
)
from utils.rtb import make_tf


class UR5e:
    def __init__(self, args, data, model) -> None:
        self._args = args
        self._data = data
        self._model = model
        self.dt = self._model.opt.timestep

        self.home_qpos = [2.8, -1.5708, 1.5708, -1.5708, -1.5708, 0]
        self.home_ctrl = [2.8, -1.5708, 1.5708, -1.5708, -1.5708, 0]

        self._body_ids = get_model_body_ids(self._model, self.name)
        self._body_names = get_model_body_names(self._model, self.name)

        self._actuator_ids = get_model_actuator_ids(self._model, self.name)
        self._actuator_names = [
            actuator_id2name(self._model, aid) for aid in self._actuator_ids
        ]

        self._joint_ids = get_model_joint_ids(self._model, self.name)
        self._joint_names = get_model_joint_names(self._model, self.name)
        self.init()

        self.tcp_id = data.site("tcp").id
        self.controller = DiffIk(args, self)
        # self.controller = OpSpace(args, self)
        self.dmp = DMPPosition()

        self.R0 = self.fk(self.q).R

        self._J = np.zeros((self.n_actuators, self.n_actuators))
        self._Jp = np.zeros((3, self.n_actuators))
        self._Jo = np.zeros((3, self.n_actuators))
        self._Mq = np.zeros((self.n_joints, self.n_joints))
        self._Mx = np.zeros((self.n_joints, self.n_joints))

    def init(self):
        [
            set_joint_q(self._data, jn, self.home_qpos[i])
            for i, jn in enumerate(self.joint_names)
        ]
        [
            set_actuator_ctrl(self._data, an, self.home_ctrl[i])
            for i, an in enumerate(self.actuator_names)
        ]

    def step(self):
        """
        Perform a step in the controller.

        This method calls the `step()` method of the controller object.
        """
        # if self.dmp.is_trained():
        #     print(np.linalg.norm(self.controller.T_target.t - self.fk(self.q).t))
        #     if np.linalg.norm(self.controller.T_target.t - self.fk(self.q).t) < 10e-3:
        #         x = self.dmp.cs.step(self.dmp.dt, self.dmp.tau)
        #         print(1 - x, x)
        #         print(f"{self.controller.T_target.t} {self.fk(self.q).t}")

        #         p, dp, ddp = self.dmp.step(x=x, dt=self.dmp.dt, tau=self.dmp.tau)
        #         self.controller.T_target = sm.SE3.Rz(np.pi) @ make_tf(
        #             pos=p, ori=self.R0
        # )
        # print(self.controller.T_target)
        x = self.controller.step()
        self.set_ctrl(x)

    @property
    def args(self):
        """
        Get the arguments for the UR5e robot.

        Returns
        ----------
                Arguments for the UR5e robot.
        """
        return self._args

    @property
    def data(self) -> mj.MjData:
        """
        Get the MuJoCo data object.

        Returns
        ----------
                MuJoCo data object.
        """
        return self._data

    @property
    def model(self) -> mj.MjModel:
        """
        Get the MuJoCo model object.

        Returns
        ----------
                MuJoCo model object.
        """
        return self._model

    @property
    def name(self) -> str:
        """
        Get the name of the UR5e robot.

        Returns
        ----------
                Name of the UR5e robot.
        """
        return "ur5e"

    @property
    def n_actuators(self) -> int:
        """
        Get the number of actuators.

        Returns
        ----------
                Number of actuators.
        """
        return len(self._actuator_names)

    @property
    def n_joints(self) -> int:
        """
        Get the number of joints.

        Returns
        ----------
                Number of joints.
        """
        return len(self._joint_names)

    @property
    def actuator_values(self) -> List[float]:
        """
        Get the values of the actuators.

        Returns
        ----------
                List of actuator values.
        """
        return [get_actuator_ctrl(self._data, an) for an in self._actuator_names]

    @property
    def joint_names(self) -> List[str]:
        """
        Get the names of the joints.

        Returns
        ----------
                List of joint names.
        """
        return self._joint_names

    @property
    def actuator_names(self) -> List[str]:
        """
        Get the names of the actuators.

        Returns
        ----------
                List of actuator names.
        """
        return self._actuator_names

    @property
    def body_names(self) -> List[str]:
        """
        Get the names of the bodies.

        Returns
        ----------
                List of body names.
        """
        return self._body_names

    @property
    def joint_limits(self) -> np.ndarray:
        """
        Get the joint limits.

        Returns
        ----------
                Joint limits as a numpy array.
        """
        return np.array([get_joint_range(self.model, jn) for jn in self.joint_names]).T

    @property
    def actuator_limits(self) -> np.ndarray:
        """
        Get the actuator limits.

        Returns
        ----------
                Actuator limits as a numpy array.
        """
        return np.array(
            [get_actuator_range(self.model, an) for an in self.actuator_names]
        ).T

    @property
    def q(self) -> np.ndarray:
        """
        Get the joint positions.

        Returns
        ----------
                Joint positions as a numpy array.
        """
        return np.array([get_joint_q(self._data, jn) for jn in self.joint_names])

    @property
    def dq(self) -> np.ndarray:
        """
        Get the joint velocities.

        Returns
        ----------
                Joint velocities as a numpy array.
        """
        return np.array([get_joint_dq(self._data, jn) for jn in self.joint_names])

    @property
    def ddq(self) -> np.ndarray:
        """
        Get the joint accelerations.

        Returns
        ----------
                Joint accelerations as a numpy array.
        """
        return np.array([get_joint_ddq(self._data, jn) for jn in self.joint_names])

    @property
    def ctrl(self) -> np.ndarray:
        return np.array(
            [get_actuator_ctrl(self._data, an) for an in self.actuator_names]
        )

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
            # self._data.site("tcp").id,
        )
        self._Jo = self.T_world_base.R @ sys_J[3:]
        return self._Jo[:, self._joint_ids]
        # return np.vstack((self.Jp, self.Jo))
        # # the jacobian is computed wrt. world frame
        # system_Jp = np.zeros((3, self._model.nv))
        # system_Jo = np.zeros((3, self._model.nv))
        # mj.mj_jacSite(self._model, self._data, system_Jp, system_Jo, self.tcp_id)
        # self._Jp = system_Jp[:, self._joint_ids]
        # self._Jo = system_Jp[:, self._joint_ids]
        # # transform the jacobian into base frame
        # # return self.T_world_base.R @ self._Jo
        # return self.T_world_base.R.T @ self._Jo

    @property
    def J(self) -> np.ndarray:
        """
        Get the full Jacobian in base frame.

        Returns
        ----------
                Full Jacobian as a numpy array.
        """
        # Jacobian.
        # sys_J = np.zeros((6, self._model.nv))
        # mj.mj_jacSite(
        #     self._model,
        #     self._data,
        #     sys_J[:3],
        #     sys_J[3:],
        #     get_site_id(self._data, "tcp"),
        #     # self._data.site("tcp").id,
        # )

        # self._Jp[:3] = self.T_world_base.R @ sys_J[:3]
        # self._Jo[3:] = self.T_world_base.R @ sys_J[3:]

        # return self._J[:, self._joint_ids]
        return np.vstack((self.Jp, self.Jo))

    @property
    def T_world_base(self) -> sm.SE3:
        """
        Get the transformation matrix from world frame to base frame.

        Returns
        ----------
                Transformation matrix as an SE3 object.
        """
        return get_body_pose(self._data, "ur5e_base")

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

    @property
    def w(self) -> np.ndarray:
        """
        Get the sensor wrench (force,torque) data from the force and toque sensor.

        Returns
        ----------
                np.ndarray: The sensor data as a NumPy array.
        """
        return get_sensor_data(self._data)

    @property
    def c(self) -> np.ndarray:
        """
        bias force: Coriolis, centrifugal, gravitational
        """
        return self._data.qfrc_bias[self._joint_ids]

    def fk(self, q: Union[list, np.ndarray]) -> sm.SE3:
        """
        Compute the forward kinematics of the UR5e robot given joint positions.

        Args
        ----------
                q (Union[list, np.ndarray]): Joint positions.

        Returns
        ----------
                sm.SE3: The pose of the end-effector in the base frame.

        Raises:
                ValueError: If the length of `q` does not match the number of actuators.
        """
        if len(q) != self.n_actuators:
            raise ValueError(
                f"Length of q should be {self.n_actuators}, q had length {len(q)}"
            )

        # save the original state before performing forward kinematics
        q0 = self.q

        self._data.qpos[self._joint_ids] = q

        # compute forward kinematics
        mj.mj_kinematics(self._model, self._data)

        # build tcp pose in base frame
        T_world_tcp = make_tf(
            pos=self._data.site("tcp").xpos, ori=self._data.site("tcp").xmat
        )
        T_base_tcp = self.T_world_base.inv() @ T_world_tcp

        # return to pre- forward kinematics state
        self._data.qpos[self._joint_ids] = q0

        return T_base_tcp

    def set_ee_pose(self, T: sm.SE3):
        """
        Set the desired end-effector pose for the UR5e robot.

        Args
        ----------
                T (sm.SE3): The desired end-effector pose in the base frame.
        """
        self.controller.T_target = T

    def set_ctrl(self, x: Union[list, np.ndarray]) -> None:
        """This function is not means to be called from anywhere else than in the manipulators controller.

        Args
        ----------
                x (Union[list, np.ndarray]): _description_
        """
        self._data.ctrl[self._actuator_ids] = x[self._actuator_ids]
