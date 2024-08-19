from dataclasses import dataclass, field
from enum import Enum
from threading import Lock
from typing import List, Tuple, Union

import mujoco as mj
import numpy as np
import spatialmath as sm
import spatialmath.base as smb
from mujoco.viewer import Handle

from utils.rtb import make_tf


@dataclass
class ContactState:
    """
    A class to represent the state of a contact in a MuJoCo simulation.

    Attributes
    ----------
    H : np.ndarray
        A 36-element cone Hessian, set by `mj_updateConstraint`.
    dim : int
        The contact space dimensionality: 1, 3, 4, or 6.
    dist : float
        The distance between the nearest points; negative values indicate penetration.
    efc_address : int
        The address in the constraint force Jacobian.
    elem : np.ndarray
        A 2-element array of integers representing element IDs; -1 for geom or flex vertex.
    exclude : int
        Exclusion flag for the contact: 0 (include), 1 (in gap), 2 (fused), 3 (no dofs).
    flex : np.ndarray
        A 2-element array of integers representing flex IDs; -1 for geom.
    frame : np.ndarray
        A 9-element array representing the contact frame. The normal is in [0-2] and points from geom[0] to geom[1].
    friction : np.ndarray
        A 5-element array representing friction parameters: tangent1, 2, spin, roll1, roll2.
    geom : np.ndarray
        A 2-element array of integers representing the IDs of the geometries in contact; -1 for flex.
    geom1 : int
        The first geometry index.
    geom2 : int
        The second geometry index.
    includemargin : float
        The inclusion margin for the contact; includes if dist < includemargin = margin - gap.
    mu : float
        The coefficient of friction.
    pos : np.ndarray
        A 3-element array representing the position of the contact point, typically the midpoint between geometries.
    solimp : np.ndarray
        A 5-element array for solver impedance parameters.
    solref : np.ndarray
        A 2-element array for solver reference parameters for the normal direction.
    solreffriction : np.ndarray
        A 2-element array for solver reference parameters related to friction directions.
    vert : np.ndarray
        A 2-element array of integers representing vertex IDs; -1 for geom or flex element.
    index : int
        The index of the contact in the simulation.
    model : mj.MjModel
        The MuJoCo model object.
    data : mj.MjData
        The MuJoCo data object.
    wrench : np.ndarray
        A 6-element array representing the wrench (force and torque) at the contact.

    Methods
    -------
    _compute_wrench():
        Computes the wrench for the contact based on the model, data, and contact index.

    from_mjcontact(cls, mjcontact, model, data, index=-1):
        Creates a ContactState instance from a given MjContact object.
    """

    H: np.ndarray = field(default_factory=lambda: np.zeros(36))
    dim: int = 0
    dist: float = 0.0
    efc_address: int = 0
    elem: np.ndarray = field(default_factory=lambda: np.array([-1, -1], dtype=int))
    exclude: int = 0
    flex: np.ndarray = field(default_factory=lambda: np.array([-1, -1], dtype=int))
    frame: np.ndarray = field(default_factory=lambda: np.zeros(9))
    friction: np.ndarray = field(default_factory=lambda: np.zeros(5))
    geom: np.ndarray = field(default_factory=lambda: np.array([-1, -1], dtype=int))
    geom1: int = 0
    geom2: int = 0
    includemargin: float = 0.0
    mu: float = 0.0
    pos: np.ndarray = field(default_factory=lambda: np.zeros(3))
    solimp: np.ndarray = field(default_factory=lambda: np.zeros(5))
    solref: np.ndarray = field(default_factory=lambda: np.zeros(2))
    solreffriction: np.ndarray = field(default_factory=lambda: np.zeros(2))
    vert: np.ndarray = field(default_factory=lambda: np.array([-1, -1], dtype=int))
    index: int = -1
    data: mj.MjData = None
    model: mj.MjModel = None
    wrench: np.ndarray = field(init=False)

    def __post_init__(self):
        self.wrench = self._compute_wrench()

    def _compute_wrench(self):
        c_array = np.zeros(6, dtype=np.float64)
        if self.index >= 0 and self.model is not None and self.data is not None:
            mj.mj_contactForce(self.model, self.data, self.index, c_array)
        return c_array

    @classmethod
    def from_mjcontact(
        cls, mjcontact, data: mj.MjData, model: mj.MjModel, index: int = -1
    ):
        return cls(
            H=mjcontact.H,
            dim=mjcontact.dim,
            dist=mjcontact.dist,
            efc_address=mjcontact.efc_address,
            elem=mjcontact.elem,
            exclude=mjcontact.exclude,
            flex=mjcontact.flex,
            frame=mjcontact.frame,
            friction=mjcontact.friction,
            geom=mjcontact.geom,
            geom1=mjcontact.geom1,
            geom2=mjcontact.geom2,
            includemargin=mjcontact.includemargin,
            mu=mjcontact.mu,
            pos=mjcontact.pos,
            solimp=mjcontact.solimp,
            solref=mjcontact.solref,
            solreffriction=mjcontact.solreffriction,
            vert=mjcontact.vert,
            index=index,
            data=data,
            model=model,
        )


class JointType(Enum):
    FREE: int = 0
    BALL: int = 1
    SLIDE: int = 2
    HINGE: int = 3


def get_number_of_generalized_coordinates(model: mj.MjModel) -> int:
    """
    Retrieves the number of generalized coordinates (qpos) in the Mujoco simulation.

    Parameters:
            model (mj.MjModel): The Mujoco model associated with the simulation.

    Returns:
            int: The number of generalized coordinates (nq).
    """
    return model.nq


def get_number_of_dof(model: mj.MjModel) -> int:
    """
    Retrieves the number of degrees of freedom (DOF) in the Mujoco simulation.

    Parameters:
            model (mj.MjModel): The Mujoco model associated with the simulation.

    Returns:
            int: The number of degrees of freedom (nv).
    """
    return model.nv


def get_number_of_actuators(model: mj.MjModel) -> int:
    """
    Retrieves the number of actuators in the Mujoco simulation.

    Parameters:
            model (mj.MjModel): The Mujoco model associated with the simulation.

    Returns:
            int: The number of actuators (nu).
    """
    return model.nu


def get_number_of_activation_states(model: mj.MjModel) -> int:
    """
    Retrieves the number of activation states in the Mujoco simulation.

    Parameters:
            model (mj.MjModel): The Mujoco model associated with the simulation.

    Returns:
            int: The number of activation states (na).
    """
    return model.na


def get_number_of_bodies(model: mj.MjModel) -> int:
    """
    Retrieves the number of bodies in the Mujoco simulation.

    Parameters:
            model (mj.MjModel): The Mujoco model associated with the simulation.

    Returns:
            int: The number of bodies (nbody).
    """
    return model.nbody


def get_number_of_joints(model: mj.MjModel) -> int:
    """
    Retrieves the number of joints in the Mujoco simulation.

    Parameters:
            model (mj.MjModel): The Mujoco model associated with the simulation.

    Returns:
            int: The number of joints (njnt).
    """
    return model.njnt


def get_number_of_geoms(model: mj.MjModel) -> int:
    """
    Retrieves the number of geometries (geoms) in the Mujoco simulation.

    Parameters:
            model (mj.MjModel): The Mujoco model associated with the simulation.

    Returns:
            int: The number of geometries (ngeom).
    """
    return model.ngeom


def get_number_of_sites(model: mj.MjModel) -> int:
    """
    Retrieves the number of sites in the Mujoco simulation.

    Parameters:
            model (mj.MjModel): The Mujoco model associated with the simulation.

    Returns:
            int: The number of sites (nsite).
    """
    return model.nsite


def get_number_of_cameras(model: mj.MjModel) -> int:
    """
    Retrieves the number of cameras in the Mujoco simulation.

    Parameters:
            model (mj.MjModel): The Mujoco model associated with the simulation.

    Returns:
            int: The number of cameras (ncam).
    """
    return model.ncam


def get_number_of_equalities(model: mj.MjModel) -> int:
    """
    Retrieves the number of equality constraints in the Mujoco simulation.

    Parameters:
            model (mj.MjModel): The Mujoco model associated with the simulation.

    Returns:
            int: The number of equality constraints (neq).
    """
    return model.neq


def get_actuator_names(model: mj.MjModel) -> List[str]:
    """
    Get a list of actuator names from the MuJoCo model.

    Returns:
    - List[str]: A list containing the names of all actuators in the MuJoCo model.
    """
    return [model.actuator(i).name for i in range(model.nu)]


def get_actuator_ctrl(data: mj.MjData, actuator_name: str) -> float:
    """
    Retrieve the control value for a specific joint in the MuJoCo simulation.

    Parameters:
    - actuator_name (str): The name of the joint for which the control value is to be retrieved.

    Returns:
    - float: The control value of the specified joint.
    """
    return data.actuator(actuator_name).ctrl[0]


def set_actuator_ctrl(
    data: mj.MjData, actuator_name: str, ctrl: Union[np.ndarray, float]
) -> None:
    """
    Set the control value for a specific joint in the MuJoCo simulation.

    Parameters:
    - ctrl (float, np.ndarray): The control value(s) to be set for the joint.
    - actuator_name (str): The name of the joint for which the control value is to be set.
    """
    data.actuator(actuator_name).ctrl = ctrl


def get_actuator_range(model, actuator_name: str) -> List[float]:
    """
    Get the control range of a specific actuator in the MuJoCo model.

    Parameters:
    - model: MuJoCo model object.
    - actuator_name (str): The name of the actuator.

    Returns:
    - List[float]: A list containing the control range for the specified actuator.
    """
    return model.actuator(actuator_name).ctrlrange


def get_joint_names(model: mj.MjModel) -> List[str]:
    """
    Get a list of joint names from the MuJoCo model.

    Parameters:
    - model (mj.MjModel): The MuJoCo model.

    Returns:
    - List[str]: A list containing the names of all joints in the MuJoCo model.
    """
    return [model.joint(i).name for i in range(model.njnt)]


def get_joint_value(data: mj.MjData, joint_name: str, rad: bool = True) -> float:
    """
    Retrieve the value of a specific joint in the MuJoCo simulation.

    Parameters:
    - data (mj.MjData): MuJoCo data object.
    - joint_name (str): The name of the joint for which the value is to be retrieved.
    - rad (bool, optional): If True, return the joint value in radians; if False, return in degrees (default is True).

    Returns:
    - float: The value of the specified joint.
    """
    if joint_name == "":
        return 0
    return (
        data.joint(joint_name).qpos[0]
        if rad
        else np.rad2deg(data.joint(joint_name).qpos[0])
    )


def get_joint_range(model, joint_name: str) -> np.ndarray:
    """
    Get the range of a specific joint in the MuJoCo model.

    Parameters:
    - model: MuJoCo model object.
    - joint_name (str): The name of the joint.

    Returns:
    - List[float]: A list containing the range for the specified joint.
    """
    if joint_name == "":
        return [0, 0]
    return model.joint(joint_name).range


def is_done_actuator(
    data: mj.MjData, joint_name: str, actuator_name: str, epsilon: float = 8e-06
) -> bool:
    """
    Check if the joint and actuator values are within a specified epsilon difference.

    Parameters:
    - data (mj.MjData): MuJoCo data object.
    - joint_name (str): The name of the joint.
    - actuator_name (str): The name of the actuator.
    - epsilon (float, optional): The acceptable difference between joint and actuator values (default is 1e-1).

    Returns:
    - bool: True if the difference is within the specified epsilon, False otherwise.
    """
    q_joint = get_joint_value(data, joint_name)
    q_actuator = get_actuator_ctrl(data, actuator_name)
    return abs(q_joint - q_actuator) < epsilon


def get_joint_actuator_diff(
    data: mj.MjData, joint_name: str, actuator_name: str
) -> List[float]:
    """
    Get the difference between the joint and actuator values.

    Parameters:
    - data (mj.MjData): MuJoCo data object.
    - joint_name (str): The name of the joint.
    - actuator_name (str): The name of the actuator.

    Returns:
    - List[float]: A list containing the difference between the joint and actuator values.
    """
    q_joint = get_joint_value(data, joint_name)
    q_actuator = get_actuator_ctrl(data, actuator_name)
    return q_joint - q_actuator


def get_object_pose(data: mj.MjData, object_name: str) -> sm.SE3:
    """
    Get the current pose of an object in the MuJoCo simulation.

    Parameters:
    - data (mj.MjData): MuJoCo data object.
    - object_name (str): Name of the object whose pose needs to be retrieved.

    Returns:
    - smb.SE3: The current pose of the object as a spatialmath SE3 object.
    """
    # Retrieve the current position and quaternion orientation of the object
    xpos = data.body(object_name).xpos[:3]
    xquat = data.body(object_name).xquat

    # Convert quaternion to rotation matrix
    rotation_matrix = smb.q2r(xquat)

    # Create spatialmath SE3 object
    current_pose = make_tf(pos=xpos, ori=rotation_matrix)

    return current_pose


def set_freejoint_pose(
    data: mj.MjData, model: mj.MjModel, joint_name: str, T: sm.SE3
) -> None:
    """
    Set the pose of a free joint in the MuJoCo model.

    This function updates the position and orientation of a specified free joint
    in the MuJoCo model to the given transformation matrix. The transformation
    matrix T is split into its translational (t) and rotational (R) components,
    with the rotation being converted to a quaternion format. These values are
    then used to update the joint's position and orientation.

    Args:
    ----------
    data : mj.MjData
        The MuJoCo data object.
    joint_name : str
        The name of the free joint to set the pose for.
    T : sm.SE3
        The desired transformation matrix for the joint. This includes the
        translational and rotational components.

    Returns:
    ----------
    None

    Notes:
    ----------
    Ensure that the specified joint_name corresponds to a free joint in the
    MuJoCo model.
    """
    t = T.t
    q = smb.r2q(T.R).data
    T_new = np.append(t, q)
    set_joint_q(data, model, joint_name, T_new)


def get_freejoint_pose(data: mj.MjData, joint_name: str) -> sm.SE3:
    """
    Get the pose of a free joint in the MuJoCo model.

    This function retrieves the current position and orientation of a specified
    free joint in the MuJoCo model. The joint's position and orientation are
    extracted from the MuJoCo data object and converted into a transformation
    matrix (SE3). The orientation is converted from quaternion format to a
    rotation matrix.

    Args:
    ----------
    data : mj.MjData
        The MuJoCo data object.
    joint_name : str
        The name of the free joint to get the pose of.

    Returns:
    ----------
    sm.SE3
        The current transformation matrix of the joint, which includes both
        the translational and rotational components.

    Notes:
    ----------
    Ensure that the specified joint_name corresponds to a free joint in the
    MuJoCo model.
    """
    q_free = data.joint(joint_name).qpos
    T = make_tf(pos=q_free[:3], ori=q_free[3:])
    return T


def get_body_names(model: mj.MjModel) -> List[str]:
    """
    Retrieves the names of all bodies in the given Mujoco model.

    Parameters:
            model (mj.MjModel): The Mujoco model.

    Returns:
            List[str]: A list containing the names of all bodies in the model.
    """
    return [model.body(i).name for i in range(model.nbody)]


def get_body_id(model: mj.MjModel, body_name: str) -> int:
    """
    Retrieves the id of a body in the given Mujoco model.

    Parameters:
            model (mj.MjModel): The Mujoco model.

    Returns:
            int: Body id of body_name
    """
    return model.body(body_name).id


def get_body_ids(model: mj.MjModel) -> int:
    """
    Retrieves the ids of all bodies in the given Mujoco model.

    Parameters:
            model (mj.MjModel): The Mujoco model.

    Returns:
            List[str]: A list containing the ids of all bodies in the model.
    """
    return [model.body(i).id for i in range(model.nbody)]


def get_geom_names(model: mj.MjModel) -> List[str]:
    """
    Retrieves the names of all geoms (geometries) in the given Mujoco model.

    Parameters:
            model (mj.MjModel): The Mujoco model.

    Returns:
            List[str]: A list containing the names of all geoms in the model.
    """
    return [model.geom(i).name for i in range(model.ngeom)]


def get_geom_ids(model: mj.MjModel) -> List[str]:
    """
    Retrieves the ids of all geoms (geometries) in the given Mujoco model.

    Parameters:
            model (mj.MjModel): The Mujoco model.

    Returns:
            List[str]: A list containing the ids of all geoms in the model.
    """
    return [model.geom(i).id for i in range(model.ngeom)]


def get_body_pose(data: mj.MjData, body_name: str) -> sm.SE3:
    """
    Retrieves the pose (position and orientation) of a specific body in the Mujoco simulation.

    Parameters:
            body_name (str): The name of the body.
            data (mj.MjData): The Mujoco data associated with the simulation.

    Returns:
            SE3: The pose (position and orientation) of the specified body.
    """

    t = data.body(body_name).xpos[:3]
    q = data.body(body_name).xquat
    return make_tf(pos=t, ori=q)


def get_geom_pose(data: mj.MjData, geom_name: str) -> sm.SE3:
    """
    Retrieves the pose (position and orientation) of a specific geom (geometry) in the Mujoco simulation.

    Parameters:
            data (mj.MjData): The Mujoco data associated with the simulation.
            geom_name (str): The name of the geom.

    Returns:
            SE3: The pose (position and orientation) of the specified geom.
    """
    t = data.geom(geom_name).xpos[:3]
    R = np.array(data.geom(geom_name).xmat).reshape((3, 3))
    return make_tf(pos=t, ori=R)


def get_geom_id(data: mj.MjData, geom_name: str) -> int:
    """
    Retrieves the ID of a specific geom (geometry) in the Mujoco simulation.

    Parameters:
            data (mj.MjData): The Mujoco data associated with the simulation.
            geom_name (str): The name of the geom.

    Returns:
            int: The ID of the specified geom.
    """
    return data.geom(geom_name).id


def get_cam_pose(data: mj.MjData, identifier: Union[str, int]) -> sm.SE3:
    """
    Retrieve the pose of a camera in the Mujoco model.

    Parameters:
            data (mj.MjData): The Mujoco data structure containing the simulation state.
            identifier (Union[str, int]): The identifier of the camera, either its name (str) or its ID (int).

    Returns:
            sm.SE3: The pose of the camera as a transformation matrix.
    """
    if isinstance(identifier, int):
        identifier = cam_id2name(data.model, identifier)
    t = data.cam(identifier).xpos
    R = np.array(data.cam(identifier).xmat).reshape((3, 3))
    return make_tf(pos=t, ori=R)


def set_joint_qpos0(
    model: mj.MjModel, joint_name: str, qpos0: Union[np.ndarray, float]
) -> None:
    """
    Sets the default position of a joint in the Mujoco model.

    Parameters:
            model (mj.MjModel): The Mujoco model.
            joint_name (str): The name of the joint.
            qpos0 (float, np.ndarray): The default position to be set for the joint.
    """
    model.joint(joint_name).qpos0 = qpos0


def get_joint_qpos_addr(model, joint_name: Union[str, int]):
    joint_id = (
        joint_name if isinstance(joint_name, int) else joint_name2id(model, joint_name)
    )

    return model.jnt_qposadr[joint_id]


def set_joint_q(
    data: mj.MjData,
    model: mj.MjModel,
    joint_name: Union[int, str],
    q: Union[np.ndarray, float],
    unit: str = "rad",
) -> None:
    """
    Sets the position(s) (angle(s)) of a joint in the Mujoco simulation.

    Parameters:
            data (mj.MjData): The Mujoco data associated with the simulation.
                model : mj.MjModel The MuJoCo model object containing the simulation model.
            joint_name (str, int): The name or ID of the joint.
            q (float, np.ndarray): The position(s) (angle(s)) to be set for the joint.
            unit (str, optional): Unit of the position value, either "rad" (radians) or "deg" (degrees).
                    Defaults to "rad".
    """
    # Convert q to degrees if the unit is not radians
    if unit != "rad":
        q = np.rad2deg(q)

    q_indxs = get_joint_indxs(data, model, joint_name)

    # Ensure q is a numpy array
    if isinstance(q, (int, float)):
        q = np.array([q])
    if isinstance(q, list):
        q = np.array(q)

    # Validate the dimensions of q
    if q.shape[0] != len(q_indxs):
        raise ValueError(
            f"Dimension mismatch: Expected dimension {q_indxs}, "
            f"but got {q.shape[0]} for joint '{joint_name}'."
        )

    data.qpos[q_indxs] = q


def set_joint_dq(data: mj.MjData, joint_name: str, dq: float) -> None:
    """
    Sets the velocity of a joint in the Mujoco simulation.

    Parameters:
            data (mj.MjData): The Mujoco data associated with the simulation.
            joint_name (str): The name of the joint.
            dq (float): The velocity to be set for the joint.
    """
    data.joint(joint_name).qvel = dq


def set_joint_ddq(data: mj.MjData, joint_name: str, ddq: float) -> None:
    """
    Sets the acceleration of a joint in the Mujoco simulation.

    Parameters:
            data (mj.MjData): The Mujoco data associated with the simulation.
            joint_name (str): The name of the joint.
            ddq (float): The acceleration to be set for the joint.
    """
    data.joint(joint_name).qacc = ddq


def get_joint_q(data: mj.MjData, model: mj.MjModel, joint_name: str) -> List[float]:
    """
    Retrieves the position (angle) of a joint in the Mujoco simulation.

    Parameters:
            data (mj.MjData): The Mujoco data associated with the simulation.
            joint_name (str): The name of the joint.

    Returns:
            List[float]: The position (angle) of the specified joint.
    """
    # Convert q to degrees if the unit is not radians
    q_indxs = get_joint_indxs(data, model, joint_name)
    return data.qpos[q_indxs]


def get_joint_type(model: mj.MjModel, joint_name: Union[int, str]) -> JointType:
    """
    Retrieves the type of a joint in the Mujoco simulation.

    Parameters:
            data (mj.MjData): The Mujoco data associated with the simulation.
            joint_name (str, int): The name or id of the joint.

    Returns:
            JointType: The type of the specified joint.
    """
    return JointType(model.joint(joint_name).type[0])


def get_joint_id(data: mj.MjData, joint_name: Union[int, str]) -> int:
    """
    Retrieves the ID of a joint in the Mujoco simulation.

    Parameters:
            data (mj.MjData): The Mujoco data associated with the simulation.
            joint_name (str): The name or ID of the joint.

    Returns:
            int: The ID of the specified joint.
    """
    return data.joint(joint_name).id


def get_joint_ids(data: mj.MjData) -> List[int]:
    """
    Retrieves the IDs of all joints in the Mujoco simulation.

    Parameters:
            data (mj.MjData): The Mujoco data associated with the simulation.

    Returns:
            int: The IDs of the joints in the simulation.
    """
    return [get_joint_id(data, jid) for jid in range(get_number_of_joints(data))]


def get_joint_indxs(
    data: mj.MjModel, model: mj.MjModel, joint_name: Union[int, str]
) -> np.ndarray:
    """
    Retrieves the indices in the qpos array corresponding to the specified joint in the Mujoco simulation.

    Parameters:
            data (mj.MjData): The Mujoco data associated with the simulation.
            joint_name (Union[int, str]): The name or ID of the joint.

    Returns:
            np.ndarray: The indices in the qpos array corresponding to the specified joint.
    """
    addr = get_joint_qpos_addr(model, joint_name)
    joint_dim = get_joint_dim(data, joint_name)
    return list(range(addr, addr + joint_dim))


def get_joint_dof_indxs(model: mj.MjModel, joint_name: Union[int, str]) -> np.ndarray:
    joint_id = (
        joint_name if isinstance(joint_name, int) else joint_name2id(model, joint_name)
    )

    return model.jnt_dofadr[joint_id]


def get_model_joint_dof_indxs(model: mj.MjModel, model_name: str) -> np.ndarray:
    joint_ids = get_model_joint_ids(model, model_name)
    return np.array([get_joint_dof_indxs(model, jid) for jid in joint_ids])


def get_joint_dim(data: mj.MjData, joint_name: Union[str, int]) -> Union[int, Tuple]:
    """
    Retrieves the dimensionality (number of qpos elements) of the specified joint in the Mujoco simulation.

    Parameters:
            data (mj.MjData): The Mujoco data associated with the simulation.
            joint_name (Union[str, int]): The name or ID of the joint.

    Returns:
            int: The dimensionality of the specified joint.
    """
    return len(data.joint(joint_name).qpos)


def get_joint_dq(data: mj.MjData, model: mj.MjModel, joint_name: str) -> List[float]:
    """
    Retrieves the velocity of a joint in the Mujoco simulation.

    Parameters:
            data (mj.MjData): The Mujoco data associated with the simulation.
            joint_name (str): The name of the joint.

    Returns:
            List[float]: The velocity of the specified joint.
    """
    q_indxs = get_joint_dof_indxs(model, joint_name)
    return data.qvel[q_indxs]


def get_joint_ddq(data: mj.MjData, model: mj.MjModel, joint_name: str) -> List[float]:
    """
    Retrieves the acceleration of a joint in the Mujoco simulation.

    Parameters:
            data (mj.MjData): The Mujoco data associated with the simulation.
            joint_name (str): The name of the joint.

    Returns:
            List[float]: The acceleration of the specified joint.
    """
    q_indxs = get_joint_indxs(data, model, joint_name)
    return data.qacc[q_indxs]


def get_mj_model(scene_path: str) -> mj.MjModel:
    """
    Load a MuJoCo model from an XML file.

    Args:
            scene_path (str): The file path to the XML scene file.

    Returns:
            mj.MjModel: The MuJoCo model loaded from the XML file.

    Raises:
            FileNotFoundError: If the specified XML file does not exist.
            ValueError: If the XML file is invalid or cannot be parsed.
    """
    return mj.MjModel.from_xml_path(filename=scene_path)


def get_mj_data(model: mj.MjModel) -> mj.MjData:
    """
    Initialize a MuJoCo data structure from a given model.

    Args:
            model (mj.MjModel): The MuJoCo model object for which to create the data structure.

    Returns:
            mj.MjData: The MuJoCo data structure initialized from the given model.

    Raises:
            ValueError: If the provided model object is invalid or cannot be processed.
    """
    return mj.MjData(model)


def get_mj_camera() -> mj.MjvCamera:
    """
    Internal method to get the MuJoCo camera instance.

    Returns:
    - mj.MjvCamera: MuJoCo camera instance.
    """
    return mj.MjvCamera()


def get_mj_options() -> mj.MjvOption:
    """
    Internal method to get the MuJoCo viewer options.

    Returns:
    - mj.MjvOption: MuJoCo viewer options.
    """
    return mj.MjvOption()


def get_mj_window(model: mj.MjModel, data: mj.MjData, keyboard_callback) -> Handle:
    """
    Internal method to get the MuJoCo viewer window.

    Returns:
    - Handle: MuJoCo viewer window.
    """
    return mj.viewer.launch_passive(model, data, key_callback=keyboard_callback)


def get_mj_scene(model: mj.MjModel, maxgeom: int = 10000) -> mj.MjvScene:
    """
    Internal method to get the MuJoCo scene instance.

    Parameters:
    - maxgeom (int): Maximum number of geometries in the scene.

    Returns:
    - mj.MjvScene: MuJoCo scene instance.
    """
    return mj.MjvScene(model, maxgeom=maxgeom)


def get_mj_perturbation() -> mj.MjvPerturb:
    """
    Internal method to get the MuJoCo perturbation instance.

    Returns:
    - mj.MjvPerturb: MuJoCo perturbation instance.
    """
    return mj.MjvPerturb()


def get_mj_context(
    model: mj.MjModel = None, font_code: int = mj.mjtFontScale.mjFONTSCALE_150
) -> mj.MjrContext:
    """
    Internal method to get the MuJoCo context instance.

    Parameters:
    - model (mj.MjModel): MuJoCo model instance.
    - font_code (int): Font code for rendering.

    Returns:
    - mj.MjrContext: MuJoCo context instance.
    """
    if model is not None:
        return mj.MjrContext(model, font_code)
    return mj.MjrContext()


def get_sensor_data(data: mj.MjData, sensor_name: Union[str, int]) -> np.ndarray:
    """
    Get sensor data from MuJoCo data object.

    Args:
            data (mj.MjData): MuJoCo data object.

    Returns:
            np.ndarray: Sensor data.
    """
    return data.sensor(sensor_name).data


def get_actuator_id(model: mj.MjModel, actuator_name: str) -> List[str]:
    """
    Get the ID of the specified actuator in the MuJoCo model.

    Args:
            model (mj.MjModel): MuJoCo model object.
            actuator_name (str): Name of the actuator.

    Returns:
            List[str]: ID of the actuator.
    """
    return model.actuator(actuator_name).id


def get_body_parent_id(model: mj.MjModel, body_name: str):
    """
    Get the parent ID of the specified body in the MuJoCo model.

    Args:
            model (mj.MjModel): MuJoCo model object.
            body_name (str): Name of the body.

    Returns:
            int: Parent ID of the body.
    """
    return model.body(body_name).parentid[0]


def get_body_parent_name(model: mj.MjModel, body_name: str):
    """
    Get the parent name of the specified body in the MuJoCo model.

    Args:
            model (mj.MjModel): MuJoCo model object.
            body_name (str): Name of the body.

    Returns:
            str: Name of the parent body.
    """
    parent_id = model.body(body_name).parentid[0]
    return body_id2name(model, parent_id)


def body_id2name(model: mj.MjModel, id: int) -> str:
    """
    Convert a body ID to its corresponding name in the Mujoco model.

    Parameters:
            model (mj.MjModel): The Mujoco model.
            id (int): The ID of the body.

    Returns:
            str: The name of the body corresponding to the given ID.
    """
    return mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, id)


def body_name2id(model: mj.MjModel, name: str) -> int:
    """
    Convert a body name to its corresponding ID in the Mujoco model.

    Parameters:
            model (mj.MjModel): The Mujoco model.
            name (str): The name of the body.

    Returns:
            int: The ID of the body corresponding to the given name.
    """
    return mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, name)


def geom_id2name(model: mj.MjModel, id: int) -> str:
    """
    Convert a geom ID to its corresponding name in the Mujoco model.

    Parameters:
            model (mj.MjModel): The Mujoco model.
            id (int): The ID of the geom.

    Returns:
            str: The name of the geom corresponding to the given ID.
    """
    return mj.mj_id2name(model, mj.mjtObj.mjOBJ_GEOM, id)


def eq_id2name(model: mj.MjModel, id: int) -> str:
    """
    Convert an equality ID to its corresponding name in the Mujoco model.

    Parameters:
            model (mj.MjModel): The Mujoco model.
            id (int): The ID of the equality.

    Returns:
            str: The name of the equality corresponding to the given ID.
    """
    return mj.mj_id2name(model, mj.mjtObj.mjOBJ_EQUALITY, id)


def eq_name2id(model: mj.MjModel, equality_name: str) -> int:
    """
    Convert an equality name to its corresponding ID in the Mujoco model.

    Parameters:
            model (mj.MjModel): The Mujoco model.
            name (str): The name of the equality.

    Returns:
            int: The ID of the equality corresponding to the given name.
    """
    return mj.mj_name2id(model, mj.mjtObj.mjOBJ_EQUALITY, equality_name)


def get_equality_id(model: mj.MjModel, equality_name: str):
    return model.equality(equality_name).id


def cam_id2name(model: mj.MjModel, id: int) -> str:
    """
    Convert a camera ID to its corresponding name in the Mujoco model.

    Parameters:
            model (mj.MjModel): The Mujoco model.
            id (int): The ID of the camera.

    Returns:
            str: The name of the camera corresponding to the given ID.
    """
    return mj.mj_id2name(model, mj.mjtObj.mjOBJ_CAMERA, id)


def cam_name2id(model: mj.MjModel, name: str) -> int:
    """
    Convert a camera name to its corresponding ID in the Mujoco model.

    Parameters:
            model (mj.MjModel): The Mujoco model.
            name (str): The name of the camera.

    Returns:
            int: The ID of the camera corresponding to the given name.
    """
    return mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, name)


def geom_name2id(model: mj.MjModel, name: str) -> int:
    """
    Convert a geom name to its corresponding ID in the Mujoco model.

    Parameters:
            model (mj.MjModel): The Mujoco model.
            name (str): The name of the geom.

    Returns:
            int: The ID of the geom corresponding to the given name.
    """
    return mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, name)


def site_id2name(model: mj.MjModel, id: int) -> str:
    """
    Convert a site ID to its corresponding name in the Mujoco model.

    Parameters:
            model (mj.MjModel): The Mujoco model.
            id (int): The ID of the site.

    Returns:
            str: The name of the site corresponding to the given ID.
    """
    return mj.mj_id2name(model, mj.mjtObj.mjOBJ_SITE, id)


def site_name2id(model: mj.MjModel, name: str) -> int:
    """
    Convert a site name to its corresponding ID in the Mujoco model.

    Parameters:
            model (mj.MjModel): The Mujoco model.
            name (str): The name of the site.

    Returns:
            int: The ID of the site corresponding to the given name.
    """
    return mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, name)


def joint_id2name(model: mj.MjModel, id: int) -> str:
    """
    Get the name of a joint in the Mujoco model by its ID.

    Args:
            model (mj.MjModel): The Mujoco model object.
            id (int): The ID of the joint.

    Returns:
            str: The name of the joint.

    """
    return mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, id)


def joint_name2id(model: mj.MjModel, name: str) -> int:
    """
    Get the ID of a joint in the Mujoco model by its name.

    Args:
            model (mj.MjModel): The Mujoco model object.
            name (str): The name of the joint.

    Returns:
            int: The ID of the joint.

    """
    return mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, name)


def actuator_id2name(model: mj.MjModel, id: int) -> str:
    """
    Get the name of a actuator in the Mujoco model by its ID.

    Args:
            model (mj.MjModel): The Mujoco model object.
            id (int): The ID of the actuator.

    Returns:
            str: The name of the actuator.

    """
    return mj.mj_id2name(model, mj.mjtObj.mjOBJ_ACTUATOR, id)


def actuator_name2id(model: mj.MjModel, name: str) -> int:
    """
    Get the ID of a actuator in the Mujoco model by its name.

    Args:
            model (mj.MjModel): The Mujoco model object.
            name (str): The name of the actuator.

    Returns:
            int: The ID of the actuator.

    """
    return mj.mj_name2id(model, mj.mjtObj.mjOBJ_ACTUATOR, name)


def load_mj_state(
    model: mj.MjModel, data: mj.MjData, state_name: str, lock: Lock, log: bool = True
) -> None:
    """
    Loads a Mujoco simulation state from a Mujoco XML include file.

    Parameters:
    - model (mj.MjModel): Mujoco model object.
    - data (mj.MjData): Mujoco data object to load the state into.
    - state_name (str): Name of the state to load.

    Returns:
    - None
    """
    with lock:
        state_id = model.keyframe(state_name).id
        mj.mj_resetDataKeyframe(model, data, state_id)
        if log:
            print(f'Loaded : "{state_name}" keyframe')


def save_mj_state(
    data: mj.MjData, state_name: str, save_path: str = "states/states.xml"
) -> None:
    """
    Save the state of a Mujoco simulation to an XML file.

    Args:
            data (mj.MjData): Mujoco data object containing the state to be saved.
            state_name (str): Name of the state to be saved.
            save_path (str, optional): File path where the XML file will be saved. Defaults to "states/states.xml".

    Returns:
            None
    """
    import os
    import xml.etree.ElementTree as ET
    from xml.dom import minidom

    # Function to replace illegal characters in XML with appropriate representations
    def replace_illegal_chars(text: str) -> str:
        return text.replace("&#10;", "")

    # Check if the file exists or is empty
    if not os.path.exists(save_path) or os.stat(save_path).st_size == 0:
        # Create a new XML file with a root element
        root = ET.Element("mujocoinclude")
        keyframe_element = ET.SubElement(root, "keyframe")

        # Create the directory if it doesn't exist
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
    else:
        tree = ET.parse(save_path)
        root = tree.getroot()

        # Find all keyframe elements or create one if none exists
        keyframe_elements = root.findall(".//keyframe")
        if not keyframe_elements:
            keyframe_element = ET.SubElement(root, "keyframe")
        else:
            keyframe_element = keyframe_elements[0]

        # Check if a key with the same name already exists and update it
        existing_keys = keyframe_element.findall(f"./key[@name='{state_name}']")
        if existing_keys:
            existing_key = existing_keys[0]
            existing_key.set("time", replace_illegal_chars(str(data.time)))
            existing_key.set("qpos", replace_illegal_chars(str(data.qpos)[1:-1]))
            existing_key.set("qvel", replace_illegal_chars(str(data.qvel)[1:-1]))
            existing_key.set("ctrl", replace_illegal_chars(str(data.ctrl)[1:-1]))
            existing_key.set("mpos", replace_illegal_chars(str(data.mocap_pos)[2:-2]))
            existing_key.set("mquat", replace_illegal_chars(str(data.mocap_quat)[2:-2]))
            tree.write(save_path)
            print(f"Overwrote state {state_name} to {save_path}")
            return

    # Create a new key element
    new_key = ET.Element("key")
    new_key.set("name", state_name)
    new_key.set("time", replace_illegal_chars(str(data.time)))
    new_key.set("qpos", replace_illegal_chars(str(data.qpos)[1:-1]))
    new_key.set("qvel", replace_illegal_chars(str(data.qvel)[1:-1]))
    new_key.set("ctrl", replace_illegal_chars(str(data.ctrl)[1:-1]))
    new_key.set("mpos", replace_illegal_chars(str(data.mocap_pos)[2:-2]))
    new_key.set("mquat", replace_illegal_chars(str(data.mocap_quat)[2:-2]))

    # Append the new key to the keyframe element
    keyframe_element.append(new_key)

    # Save the modified XML back to the file with proper indentation
    xml_str = ET.tostring(root, encoding="utf-16")
    parsed_xml = minidom.parseString(xml_str)
    with open(save_path, "w") as file:
        file.write(parsed_xml.toprettyxml(indent="    "))

    print(f"Saved state {state_name} to {save_path}")


def get_model_body_ids(model: mj.MjModel, model_name: str) -> List[int]:
    """
    Retrieve the IDs of the bodies belonging to a specified model in a Mujoco simulation.

    Args:
            model (mj.MjModel): The Mujoco model object.
            model_name (str): The name of the model whose bodies are to be retrieved.

    Returns:
            List[int]: A list of body IDs belonging to the specified model.
    """
    # Get all body names that are not "world"
    body_names = [bn for bn in get_body_names(model) if "world" not in bn]

    # Function to recursively get children of a body
    def get_children(parent_id: int, body_names: List[str], visited: set) -> List[int]:
        children = [
            i
            for i, name in enumerate(body_names)
            if model.body_parentid[i] == parent_id and i not in visited
        ]
        visited.update(children)
        for child in children:
            children.extend(get_children(child, body_names, visited))
        return children

    # Function to recursively get descendants of a body
    def get_descendants(body_id: int, body_names: List[str], visited: set) -> List[int]:
        descendants = [body_id]
        children = get_children(body_id, body_names, visited)
        for child in children:
            descendants.extend(get_descendants(child, body_names, visited))
        return descendants

    # Get IDs of children of "world" body
    children_of_world = [
        i for i, name in enumerate(body_names) if model.body_parentid[i] == 0
    ]

    # Generate tree structures for each child of "world"
    trees = [[child_id] for child_id in children_of_world]

    visited = set(children_of_world)

    for i, tree in enumerate(trees):
        children = get_children(tree[-1], body_names, visited)
        for child in children:
            trees[i].extend(get_descendants(child, body_names, visited))

    # Find the tree representing the model_name
    for tree in trees:
        for body_id in tree:
            if model_name in body_id2name(model, body_id):
                return tree

    # If model_name not found, return an empty list
    return []


def get_model_geom_ids(model: mj.MjModel, model_name: str) -> List[int]:
    """
    Retrieve the IDs of the geometries associated with a specified model in a Mujoco simulation.

    Args:
        model (mj.MjModel): The Mujoco model object.
        model_name (str): The name of the model whose geometries are to be retrieved.

    Returns:
        List[int]: A list of geometry IDs associated with the specified model.
    """
    # Get body IDs belonging to the specified model
    body_ids = get_model_body_ids(model, model_name)

    # List to store geometry IDs
    geom_ids = []

    # Iterate through all geometries in the model
    for geom_id in range(model.ngeom):
        # Check if the geometry's bodyid matches any of the body IDs
        if model.geom_bodyid[geom_id] in body_ids:
            # If matched, add the geometry ID to the list
            geom_ids.append(geom_id)

    return geom_ids


def get_model_joint_ids(
    model: mj.MjModel, model_name: str, filter_freejoints: bool = True
) -> List[int]:
    """
    Retrieve the IDs of the joints associated with a specified model in a Mujoco simulation.

    Args:
        model (mj.MjModel): The Mujoco model object.
        model_name (str): The name of the model whose joints are to be retrieved.

    Returns:
        List[int]: A list of joint IDs associated with the specified model.
    """
    # Get body IDs belonging to the specified model
    body_ids = get_model_body_ids(model, model_name)

    # List to store joint IDs
    joint_ids = []

    # Iterate through all joints in the model
    for jnt_id in range(model.njnt):
        # Check if the joint's bodyid matches any of the body IDs
        if model.jnt_bodyid[jnt_id] in body_ids:
            # If matched, add the joint ID to the list
            joint_ids.append(jnt_id)

    if filter_freejoints:
        joint_ids = [
            jid
            for jid in joint_ids
            if JointType(model.joint(jid).type[0]) is not JointType.FREE
        ]
    return joint_ids


def get_model_joint_indxs(
    data: mj.MjData, model: mj.MjModel, model_name: str, filter_freejoints: bool = True
) -> List[int]:
    """
    Retrieve the IDs of the joints associated with a specified model in a Mujoco simulation.

    Args:
        model (mj.MjModel): The Mujoco model object.
        model_name (str): The name of the model whose joints are to be retrieved.

    Returns:
        List[int]: A list of joint IDs associated with the specified model.
    """
    # Get body IDs belonging to the specified model
    joint_ids = get_model_joint_ids(model, model_name)

    if filter_freejoints:
        joint_ids = [
            jid
            for jid in joint_ids
            if JointType(model.joint(jid).type[0]) is not JointType.FREE
        ]
    model_joint_indxs = np.array(
        [get_joint_indxs(data, model, jid) for jid in joint_ids]
    ).flatten()

    return model_joint_indxs


def get_model_actuator_ids(model: mj.MjModel, model_name: str) -> List[int]:
    """
    Retrieve the IDs of the actuators associated with a specified model in a Mujoco simulation.

    Args:
        model (mj.MjModel): The Mujoco model object.
        model_name (str): The name of the model whose actuators are to be retrieved.

    Returns:
        List[int]: A list of actuator IDs associated with the specified model.
    """
    return [
        model.actuator(an).id for an in get_actuator_names(model) if model_name in an
    ]


def get_model_body_names(model: mj.MjModel, model_name: str) -> List[str]:
    """
    Retrieve the names of the bodies belonging to a specified model in a Mujoco simulation.

    Args:
        model (mj.MjModel): The Mujoco model object.
        model_name (str): The name of the model whose bodies are to be retrieved.

    Returns:
        List[int]: A list of body IDs belonging to the specified model.
    """
    return [body_id2name(model, bid) for bid in get_model_body_ids(model, model_name)]


def get_model_geom_names(model: mj.MjModel, model_name: str) -> List[str]:
    """
    Retrieve the names of the geometries associated with a specified model in a Mujoco simulation.

    Args:
        model (mj.MjModel): The Mujoco model object.
        model_name (str): The name of the model whose geometries are to be retrieved.

    Returns:
        List[int]: A list of geometry IDs associated with the specified model.
    """
    return [geom_id2name(model, gid) for gid in get_model_geom_ids(model, model_name)]


def get_model_joint_names(model: mj.MjModel, model_name: str) -> List[str]:
    """
    Retrieve the names of the joints associated with a specified model in a Mujoco simulation.

    Args:
            model (mj.MjModel): The Mujoco model object.
            model_name (str): The name of the model whose joints are to be retrieved.

    Returns:
            List[str]: A list of joint names associated with the specified model.
    """
    return [joint_id2name(model, jid) for jid in get_model_joint_ids(model, model_name)]


def get_model_actuator_names(model: mj.MjModel, model_name: str) -> List[str]:
    """
    Retrieve the names of the actuators associated with a specified model in a Mujoco simulation.

    Args:
        model (mj.MjModel): The Mujoco model object.
        model_name (str): The name of the model whose actuators are to be retrieved.

    Returns:
        List[str]: A list of actuator names associated with the specified model.
    """
    return [
        model.actuator(an).name for an in get_actuator_names(model) if model_name in an
    ]


def set_actuator_forcerange(
    model: mj.MjModel, actuator_name: str, force_range: Union[List, tuple]
) -> None:
    """
    Set the force range of the specified actuator in a Mujoco simulation model.

    Args:
        model (mj.MjModel): The Mujoco model object.
        actuator_name (str): The name of the actuator whose force range is to be set.
        force_range (Union[List, tuple]): The force range to be set for the actuator.
            Should be a list or tuple containing two elements representing the minimum and maximum force values.

    Returns:
        None
    """
    if (
        isinstance(actuator_name, list)
        or isinstance(actuator_name, np.ndarray)
        or isinstance(actuator_name, tuple)
    ):
        actuator_name = actuator_name[0]
    model.actuator(actuator_name).forcerange = force_range


def get_actuator_forcerange(model: mj.MjModel, actuator_name: str) -> List[float]:
    """
    Retrieve the force range of the specified actuator in a Mujoco simulation model.

    Args:
        model (mj.MjModel): The Mujoco model object.
        actuator_name (str): The name of the actuator whose force range is to be retrieved.

    Returns:
        List[float]: Force range of the specified actuator.
    """
    return model.actuator(actuator_name).forcerange


def set_mocap_pose(data: mj.MjData, T: sm.SE3) -> None:
    """
    Set the pose of the mocap object in the MuJoCo simulation.

    Parameters:
    - data (mj.MjData): The MuJoCo data structure.
    - T (sm.SE3): The pose (position and orientation) of the mocap object represented as an SE3 object.

    Returns:
    - None
    """
    data.mocap_pos[0] = T.t
    data.mocap_quat[0] = smb.r2q(T.R)


def get_mocap_pose(data: mj.MjData) -> sm.SE3:
    """
    Get the pose of the mocap object in the MuJoCo simulation.

    Parameters:
    - data (mj.MjData): The MuJoCo data structure.

    Returns:
    - sm.SE3: The pose (position and orientation) of the mocap object represented as an SE3 object.
    """
    return make_tf(pos=data.mocap_pos[0], ori=data.mocap_quat[0])


def get_site_pose(data: mj.MjData, site_name: str) -> sm.SE3:
    """
    Get the pose of a site in the MuJoCo simulation.

    Parameters:
    - data (mj.MjData): The MuJoCo data structure.
    - site_name (str): The name of the site whose pose is to be retrieved.

    Returns:
    - sm.SE3: The pose (position and orientation) of the specified site represented as an SE3 object.
    """
    return make_tf(pos=data.site(site_name).xpos, ori=data.site(site_name).xmat)


def get_site_id(data: mj.MjData, site_name: str) -> int:
    return data.site(site_name).id


def get_contact_state(
    data: mj.MjData, model: mj.MjModel, geom_name: str
) -> Tuple[bool, List[ContactState]]:
    """
    Retrieves the contact states for a specified geometry in the MuJoCo simulation.

    Parameters
    ----------
    data : mj.MjData
        The MuJoCo data object containing the current state of the simulation.
    model : mj.MjModel
        The MuJoCo model object containing the simulation model.
    geom_name : str
        The name of the geometry to check for contact.

    Returns
    -------
    Tuple[bool, List[ContactState]]
        A tuple where the first element is a boolean indicating whether the specified geometry is in contact,
        and the second element is a list of ContactState objects representing the states of the contacts if they exist.
    """
    contact_states = []
    for i in range(data.ncon):
        contact = data.contact[i]
        if is_geom_in_contact(data, contact, geom_name):
            cs = ContactState.from_mjcontact(contact, data, model, i)
            contact_states.append(cs)
    return (len(contact_states) > 0, contact_states)


def apply_wrench(
    data: mj.MjData, body_name: str, wrench: Union[np.ndarray, List, Tuple]
) -> None:
    """
    Applies a wrench (force and torque) to a specific body in the Mujoco simulation.

    Parameters:
            data (mj.MjData): The Mujoco data associated with the simulation.
            body_name (str): The name of the body to which the wrench is applied.
            wrench (Union[np.ndarray, List, Tuple]): The wrench to be applied, consisting of force and torque.
                                                     It can be provided as a numpy array, list, or tuple.

    Returns:
            None
    """
    if isinstance(wrench, (list, tuple)):
        wrench = np.array(wrench)
    target_id = get_body_id(data, body_name)
    data.xfrc_applied[target_id, :] = wrench


def get_base_body_name(
    data: mj.MjData, model: mj.MjModel, robot_name: str
) -> Tuple[bool, str]:
    """
    Retrieve the name of the base body for a given robot in the MuJoCo model.

    This function searches through the body names in the MuJoCo model to find a body name
    that contains both "base" and the specified robot name. If such a body name is found,
    it is returned along with a boolean indicating success. If no such body name is found,
    a warning is printed, and a tuple containing False and an empty string is returned.

    Args:
    ----------
    data : mj.MjData
        The MuJoCo data object.
    model : mj.MjModel
        The MuJoCo model object.
    robot_name : str
        The name of the robot to search for.

    Returns:
    ----------
    Tuple[bool, str]:
        A tuple where the first element is a boolean indicating whether a base body name
        containing both "base" and the specified robot name was found, and the second
        element is the base body name if found, otherwise an empty string.

    Notes:
    ----------
    Ensure that your model XML files include a body with a name containing both
    "base" and the specified robot name.
    """
    bns = get_body_names(model)

    # Check if "base" and robot_name are in each body name
    exists_conditions = [("base" in bn) and (robot_name in bn) for bn in bns]

    # Check if any of the conditions are True
    does_exist = np.any(exists_conditions)

    # Find the index where the condition is True
    indx = np.where(exists_conditions)[0]

    if not does_exist:
        yellow = "\033[93m"
        reset = "\033[0m"
        print(
            yellow
            + f'[WARN]: body with name containing robot name "{robot_name}" and "base" could not be found. Make sure to add this to your xml files.'
            + reset
        )
        return (does_exist, "")

    # If you need to return the base body name
    return (does_exist, bns[indx[0]])


def get_contact_state_between(
    data: mj.MjData, model: mj.MjModel, geom_name_1: str, geom_name_2: str
) -> Tuple[bool, List[ContactState]]:
    """
    Retrieve the contact states between two specified geometries in the MuJoCo model.

    This function searches through all contacts in the MuJoCo simulation data to find
    contacts between the specified geometries. If such contacts are found, the function
    returns a list of `ContactState` objects representing the contact states. If no such
    contacts are found, an empty list is returned.

    Args:
    ----------
    data : mj.MjData
        The MuJoCo data object containing simulation data.
    model : mj.MjModel
        The MuJoCo model object.
    geom_name_1 : str
        The name of the first geometry.
    geom_name_2 : str
        The name of the second geometry.

    Returns:
    ----------
    Tuple[bool, List[ContactState]]:
        A tuple where the first element is a boolean indicating whether any contact states
        between the specified geometries were found, and the second element is a list of
        `ContactState` objects representing the contact states if found, otherwise an empty list.

    Notes:
    ----------
    Ensure that the specified geometry names exist in the MuJoCo model.
    """
    contact_states = []
    for i in range(data.ncon):
        contact = data.contact[i]
        if contact.geom == [geom_name_1, geom_name_2]:
            contact_states.append(ContactState.from_mjcontact(contact, data, model, i))
    return contact_states


def is_geom_in_contact(data: mj.MjData, contact_state, geom_name: str) -> bool:
    """
    Checks if a specified geometry is involved in a contact state.

    Parameters
    ----------
    data : mj.MjData
        The MuJoCo data object containing the current state of the simulation.
    contact_state : mj.MjContact
        The contact state object representing a contact in the simulation.
    geom_name : str
        The name of the geometry to check for contact.

    Returns
    -------
    bool
        True if the specified geometry is involved in the contact, False otherwise.
    """
    cs_ids = [contact_state.geom1, contact_state.geom2]
    geom_id = data.geom(geom_name).id
    return geom_id in cs_ids


def get_geoms_in_contact(data: mj.MjData, model: mj.MjModel) -> List[Tuple[str, str]]:
    """
    Retrieve a list of geometry pairs currently in contact in the MuJoCo simulation.

    This function iterates through all contacts in the MuJoCo simulation data and
    collects the names of geometries that are in contact. It returns a list of tuples,
    where each tuple contains the names of two geometries that are in contact.

    Args:
    ----------
    data : mj.MjData
        The MuJoCo data object containing simulation data.
    model : mj.MjModel
        The MuJoCo model object.

    Returns:
    ----------
    List[Tuple[str, str]]:
        A list of tuples, where each tuple contains the names of two geometries in contact.

    Notes:
    ----------
    Ensure that the MuJoCo model and data are correctly initialized before calling this function.
    """
    contact_states = []
    for i in range(data.ncon):
        contact = data.contact[i]
        contact_states.append(
            (geom_id2name(model, contact.geom[0]), geom_id2name(model, contact.geom[1]))
        )
    return contact_states


def get_joint_pos(data: mj.MjData, joint_name: str) -> np.ndarray:
    """
    Retrieve the position of a specified joint in the MuJoCo simulation.

    This function returns the anchor position of the specified joint.

    Args:
    ----------
    data : mj.MjData
        The MuJoCo data object containing simulation data.
    joint_name : str
        The name of the joint whose position is to be retrieved.

    Returns:
    ----------
    np.ndarray:
        The anchor position of the specified joint as a NumPy array.

    Notes:
    ----------
    Ensure that the specified joint name exists in the MuJoCo model.
    """
    return data.joint(joint_name).xanchor


def attach(
    data: mj.MjData,
    model: mj.MjModel,
    equality_name: str,
    gripper_freejoint_name: str,
    T_w_ee: sm.SE3,
):
    """
    Attaches a gripper to a robot's end-effector by setting up an equality constraint in the MuJoCo model.

    This function finds the specified equality constraint, disables it, moves the gripper's free joint
    to the robot's tool center point (TCP), sets the equality data, and then activates the constraint.

    Args:
    ----------
    data : mj.MjData
        The MuJoCo data object.
    model : mj.MjModel
        The MuJoCo model object.
    eq_name : str
        The name of the equality constraint to attach.
    gripper_freejoint_name : str
        The name of the free joint associated with the gripper.
    T_w_ee : sm.SE3
        The pose of the robot's end-effector in the world frame.

    Returns:
    ----------
    None

    Notes:
    ----------
    The equality constraint specified by eq_name must exist in the model.
    The gripper free joint should be properly defined in the model for the attachment to work correctly.
    """
    # iterate over all eqs and find the one you are looking for
    # eq_i = -1
    # for i in range(model.neq):
    #     eq_name_i = eq_id2name(model, i)
    #     if eq_name_i != eq_name:
    #         continue
    #     eq_i = i
    # data.eq_active[eq_i] = 0

    eq_id = get_equality_id(model, equality_name)

    # ensure equality is disabled
    data.eq_active[eq_id] = 0

    # move gripper free joint to robot tcp
    set_freejoint_pose(data, model, gripper_freejoint_name, T_w_ee)

    # set equality data (pos, ori, etc)
    eq_data = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
    model.equality(equality_name).data = eq_data

    # set solref and solimp for equality constraint
    eq_solimp = np.array([[0.99, 0.99, 0.001, 0.5, 1]])
    eq_solref = np.array([0.0001, 1])
    model.equality(equality_name).solimp = eq_solimp
    model.equality(equality_name).solref = eq_solref

    # activate equality
    data.eq_active[eq_id] = 1


def detach(data, model, eq_name: str):
    """
    Detaches a gripper from a robot by disabling the specified equality constraint in the MuJoCo model.

    This function finds the specified equality constraint and disables it, effectively detaching the gripper.

    Args:
    ----------
    data : mj.MjData
        The MuJoCo data object.
    model : mj.MjModel
        The MuJoCo model object.
    eq_name : str
        The name of the equality constraint to detach.

    Returns:
    ----------
    None

    Notes:
    ----------
    The equality constraint specified by eq_name must exist in the model.
    """
    # iterate over all eqs and find the one you are looking for
    eq_i = -1
    for i in range(model.neq):
        eq_name_i = eq_id2name(model, i)
        if eq_name_i != eq_name:
            continue
        eq_i = i
    # disable equality
    data.eq_active[eq_i] = 0


def get_geom_distance(
    data: mj.MjData,
    model: mj.MjModel,
    geom1: Union[int, str],
    geom2: Union[int, str],
    distmax: float = 10.0,
) -> Tuple[float, np.ndarray]:
    """
    Calculate the smallest signed distance between two geoms and the segment from one geom to another.

    Parameters:
    - model (mj.MjModel): MuJoCo model object.
    - data (mj.MjData): MuJoCo data object.
    - geom_name1 (str): Name of the first geom.
    - geom_name2 (str): Name of the second geom.
    - distmax (float): Maximum distance for calculating the distance. Defaults to 10.0.

    Returns:
    - Tuple[float, np.ndarray]: Smallest signed distance between the two geoms and the segment from geom1 to geom2.
    """
    geom1 = geom_name2id(model, geom1) if isinstance(geom1, str) else geom1
    geom2 = geom_name2id(model, geom2) if isinstance(geom2, str) else geom2
    from_to = np.zeros(6)
    distance = mj.mj_geomDistance(model, data, geom1, geom2, distmax, from_to)
    return distance, from_to
