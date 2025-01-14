from dataclasses import dataclass, field
from typing import List, Tuple, Union

import brax.base as base
import jaxlie as jaxl
import mujoco as mj
import mujoco.mjx as mjx
import numpy as np
from jax import numpy as jp
from scipy.spatial.transform import Rotation

from utils.mj import ContactState, ObjType, id2name, name2id


def get_pose(
    model: mjx.Model, data: mjx.Data, identifier: Union[str, int], obj_type: ObjType
) -> jaxl.SE3:
    pose_mapping = {
        # ObjType.ACTUATOR: data.actuator,
        # ObjType.BODY: data.body,
        # ObjType.JOINT: data.joint,
        ObjType.GEOM: (data.geom_xpos, data.geom_xmat),
        ObjType.SITE: (data.site_xpos, data.site_xmat),
        # ObjType.CAMERA: data.cam,
        # ObjType.LIGHT: data.light,
    }

    # Check if type has a pose; raise an error if it does not
    if obj_type not in pose_mapping:
        raise ValueError(f"obj_type {obj_type.name} cannot provide a pose in mjx...")

    if isinstance(identifier, str):
        identifier: int = name2id(model, identifier, obj_type)

    T = make_tf(
        pos=pose_mapping[obj_type][0][identifier],
        ori=pose_mapping[obj_type][1][identifier],
    )

    return T


def make_tf(pos: jp.ndarray, ori: jp.ndarray) -> jaxl.SE3:
    """
    Creates a jaxlie SE3 transformation from position and orientation.

    Orientation (ori) can be:
    - A rotation matrix (1x9 or 3x3)
    - A quaternion (1x4, [x, y, z, w])
    - Euler angles (1x3, [roll, pitch, yaw])
    """
    if ori.shape == (9,) or ori.shape == (3, 3):
        R = ori.reshape(3, 3)
    elif ori.shape == (4,):
        R = Rotation.from_quat(ori).as_matrix()
    elif ori.shape == (3,):
        R = Rotation.from_euler("xyz", ori).as_matrix()
    else:
        raise ValueError(
            "Invalid orientation shape. Expected (9,), (3,3), (4,), or (3,)."
        )

    T = jp.eye(4)
    T = T.at[:3, :3].set(R)
    T = T.at[:3, 3].set(pos)

    return jaxl.SE3.from_matrix(T)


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
    geom_names : np.ndarray
        A 2-element array of strings representing the names of the geometries in contact.
    geom1_name : str
        The name of the first geometry.
    geom2_name : str
        The name of the second geometry.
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
    c_wrench : np.ndarray
        A 6-element array representing the wrench (force and torque) at the contact in the contact frame.
    w_wrench : np.ndarray
        A 6-element array representing the wrench (force and torque) at the contact in the world frame.

    Methods
    -------
    _compute_wrench():
        Computes the wrench for the contact based on the model, data, and contact index.

    _transform_wrench_to_global(wrench: np.ndarray):
        Transforms the contact wrench from the contact frame to the world frame.

    from_mjcontact(cls, mjcontact, model, data, index=-1):
        Creates a ContactState instance from a given MjContact object.
    """

    data: mjx.Data = None
    model: mjx.Model = None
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
    geom_names: np.ndarray = field(
        default_factory=lambda: np.array([-1, -1], dtype=int)
    )
    geom1_name: str = None
    geom2_name: str = None
    includemargin: float = 0.0
    mu: float = 0.0
    pos: np.ndarray = field(default_factory=lambda: np.zeros(3))
    solimp: np.ndarray = field(default_factory=lambda: np.zeros(5))
    solref: np.ndarray = field(default_factory=lambda: np.zeros(2))
    solreffriction: np.ndarray = field(default_factory=lambda: np.zeros(2))
    vert: np.ndarray = field(default_factory=lambda: np.array([-1, -1], dtype=int))
    index: int = -1
    c_wrench: np.ndarray = field(init=False)
    w_wrench: np.ndarray = field(init=False)

    def __repr__(self):
        s = f"{type(self).__name__}(\n\t{self.pos=},\n\t{self.c_wrench=},\n\t{self.w_wrench=},\n\t{self.geom=},\n\t{self.geom_names=}\n)"
        return s

    def __post_init__(self):
        self.c_wrench = self._compute_wrench()
        self.w_wrench = self._transform_wrench_to_global(self.c_wrench)
        self.geom1_name = id2name(self.model, self.geom1, ObjType.GEOM)
        self.geom2_name = id2name(self.model, self.geom2, ObjType.GEOM)
        self.geom_names = np.array([self.geom1_name, self.geom2_name])

    def _compute_wrench(self):
        c_array = np.zeros(6, dtype=np.float64)
        if self.index >= 0 and self.model is not None and self.data is not None:
            mj.mj_contactForce(self.model, self.data, self.index, c_array)
        return c_array

    def _transform_wrench_to_global(self, wrench: np.ndarray):
        # Contact frame as 3x3 matrix
        contact_frame = self.frame.reshape(3, 3)
        w_wrench = np.ones_like(wrench)
        # Transform force (first 3 elements of wrench)
        w_wrench[:3] = contact_frame.T @ wrench[:3]
        w_wrench[3:] = contact_frame.T @ wrench[3:]
        return w_wrench

    @classmethod
    def from_mjcontact(
        cls, mjcontact, data: mjx.Data, model: mjx.Model, index: int = -1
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


def get_contact_states(
    data: mjx.Data,
    model: mjx.Model,
    geom_names1: Union[int, str, List[Union[int, str]], np.ndarray] = None,
    geom_names2: Union[int, str, List[Union[int, str]], np.ndarray] = None,
) -> Tuple[bool, List[ContactState]]:
    """
    Retrieves the contact states for specified geometries in the MuJoCo simulation.

    Parameters
    ----------
    data : mj.MjData
        The MuJoCo data object containing the current state of the simulation, including contact information.
    model : mj.MjModel
        The MuJoCo model object, which defines the structure of the simulation including geometries.
    geom_names1 : Union[int, str, List[int], List[str], np.ndarray], optional
        The name or ID of the first geometry (or a list/array of them) to check for contact.
        If provided, the function filters the contact states to include only those involving this geometry.
        Default is None.
    geom_names2 : Union[int, str, List[int], List[str], np.ndarray], optional
        The name or ID of the second geometry (or a list/array of them) to check for contact.
        If provided, the function filters the contact states to include only those involving both specified geometries.
        Default is None.

    Returns
    -------
    Tuple[bool, List[ContactState]]
        - A boolean indicating whether any contact was found (`True` if there are contact states, `False` otherwise).
        - A list of ContactState objects representing the states of the contacts in the simulation.

    Notes
    -----
    - If both `geom_names1` and `geom_names2` are provided, the function returns only the contacts involving both geometries.
    - If only one geometry (either name or ID or list of them) is provided, the function returns all contacts involving that geometry.
    - If no geometry names or IDs are provided, the function returns all contact states in the simulation.

    Examples
    --------
    # Example 1: Get all contact states in the simulation
    in_contact, contact_states = get_contact_states(data, model)

    # Example 2: Get contact states involving a specific geometry by name
    in_contact, contact_states = get_contact_states(data, model, geom_names1='geom1')

    # Example 3: Get contact states involving two specific geometries by IDs
    in_contact, contact_states = get_contact_states(data, model, geom_names1=3, geom_names2=5)

    # Example 4: Get contact states involving any of multiple geometries
    in_contact, contact_states = get_contact_states(data, model, geom_names1=['geom1', 'geom2'])

    # Example 5: Get contact states involving pairs of geometries from two lists
    in_contact, contact_states = get_contact_states(data, model, geom_names1=[3, 5], geom_names2=['geom6', 'geom7'])
    """

    def get_geom_ids(geom_names):
        """Helper function to convert names/IDs to a list of geometry IDs."""
        if geom_names is None:
            return None
        if isinstance(geom_names, (int, str)):
            geom_names = [geom_names]  # Convert single value to list
        return [
            geom if isinstance(geom, int) else name2id(model, geom, ObjType.GEOM)
            for geom in geom_names
        ]

    geom_ids1 = get_geom_ids(geom_names1)
    geom_ids2 = get_geom_ids(geom_names2)

    # Get all contact states
    contact_states: List[base.Contact] = []

    c = base.Contact()
    c.

    for i in range(data.ncon):
        print(type(data.contact))
        print(data.contact)
        for attr in dir(data.contact):
            print(f"{attr}: {getattr(data.contact, attr)}")

        contact = data.contact[i]
        cs = ContactState.from_mjcontact(contact, data, model, i)
        contact_states.append(cs)

    # Filter contacts based on the provided geometry names or IDs
    if geom_ids1 is not None:
        contact_states = [
            cs
            for cs in contact_states
            if cs.geom1 in geom_ids1 or cs.geom2 in geom_ids1
        ]

    if geom_ids2 is not None:
        contact_states = [
            cs
            for cs in contact_states
            if (cs.geom1 in geom_ids2 or cs.geom2 in geom_ids2)
            and (geom_ids1 is None or cs.geom1 in geom_ids1 or cs.geom2 in geom_ids1)
        ]

    in_contact = len(contact_states) != 0

    return in_contact, contact_states


def pose_error(T_current: jaxl.SE3, T_goal: jaxl.SE3) -> jp.ndarray:
    """
    Computes the pose error between two SE3 transformations i.e. (displacement, angle (from axis-angle) ).

    The error is defined as the sum of:
    - The Euclidean distance between translations.
    - The magnitude of the axis-angle representation of the rotational difference.
    """
    # Compute relative transformation
    T_rel = T_current.inverse() @ T_goal

    # Translation error (Euclidean distance)
    trans_error = jp.linalg.norm(T_rel.translation())

    # Rotation error (axis-angle magnitude)
    rot_error = jp.linalg.norm(T_rel.rotation().log())

    return jp.array([trans_error, rot_error])
