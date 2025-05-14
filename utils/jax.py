from dataclasses import dataclass, field
from typing import List, Tuple, Union

import jax
import jaxlie as jaxl
import mujoco as mj
import mujoco.mjx as mjx
import numpy as np
from jax import numpy as jp
from mujoco.mjx._src.support import contact_force
from mujoco.mjx._src.types import Contact
from scipy.spatial.transform import Rotation

from utils.mj import ObjType, id2name, name2id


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
    data: mjx.Data = None
    model: mjx.Model = None
    dist: jax.Array = 0.0
    pos: jax.Array = field(default_factory=lambda: np.zeros(3))
    frame: jax.Array = field(default_factory=lambda: np.zeros(9))
    includemargin: jax.Array = 0.0
    friction: jax.Array = 0.0
    solref: jax.Array = field(default_factory=lambda: np.zeros(2))
    solreffriction: jax.Array = field(default_factory=lambda: np.zeros(2))
    solimp: jax.Array = field(default_factory=lambda: np.zeros(5))
    # unsupported: mu, H (calculated locally in solver.py)
    dim: np.ndarray = 0
    geom1: jax.Array = 0
    geom2: jax.Array = 0
    geom: jax.Array = field(default_factory=lambda: np.array([-1, -1], dtype=int))
    # unsupported: flex, elem, vert, exclude
    efc_address: np.ndarray = 0
    c_wrench: np.ndarray = field(init=False)
    w_wrench: np.ndarray = field(init=False)
    index: int = -1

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
        if self.index >= 0 and self.model is not None and self.data is not None:
            return contact_force(
                self.model, self.data, self.index, to_world_frame=False
            )

    def _transform_wrench_to_global(self, wrench: np.ndarray):
        # Contact frame as 3x3 matrix
        contact_frame = self.frame.reshape(3, 3)
        w_wrench = np.ones_like(wrench)
        # Transform force (first 3 elements of wrench)
        w_wrench[:3] = contact_frame.T @ wrench[:3]
        w_wrench[3:] = contact_frame.T @ wrench[3:]
        return w_wrench

    @classmethod
    def from_contact(
        cls, brax_contact: Contact, model: mjx.Model, data: mjx.Data, index: int = -1
    ):
        return cls(
            dim=brax_contact.dim,
            dist=brax_contact.dist,
            efc_address=brax_contact.efc_address,
            frame=brax_contact.frame,
            friction=brax_contact.friction,
            geom=brax_contact.geom,
            geom1=brax_contact.geom1,
            geom2=brax_contact.geom2,
            includemargin=brax_contact.includemargin,
            mu=brax_contact.friction,
            pos=brax_contact.pos,
            solimp=brax_contact.solimp,
            solref=brax_contact.solref,
            solreffriction=brax_contact.solreffriction,
            index=index,
            data=data,
            model=model,
        )


def get_contact_states(
    model: mj.MjModel,
    data: mjx.Data,
    geom_names1: Union[int, str, List[Union[int, str]], jp.ndarray] = None,
    geom_names2: Union[int, str, List[Union[int, str]], jp.ndarray] = None,
) -> Tuple[bool, List[ContactState]]:
    """
    Retrieves the contact states for specified geometries in a MuJoCo simulation.

    Parameters
    ----------
    model : mjx.Model
        The MuJoCo model object, which defines the simulation structure, including geometries.
    data : mjx.Data
        The MuJoCo data object containing the current simulation state, including contact information.
    geom_names1 : Union[int, str, List[Union[int, str]], jp.ndarray], optional
        The name or ID of the first geometry (or a list/array of them) to filter contacts.
        If provided, only contacts involving these geometries are returned.
        Default is None, meaning no filtering.
    geom_names2 : Union[int, str, List[Union[int, str]], jp.ndarray], optional
        The name or ID of the second geometry (or a list/array of them) to filter contacts.
        If provided along with `geom_names1`, only contacts involving both sets are returned.
        Default is None, meaning no secondary filtering.

    Returns
    -------
    Tuple[bool, List[ContactState]]
        - A boolean indicating whether any contact was found (`True` if contacts exist, `False` otherwise).
        - A list of `ContactState` objects representing the detected contacts.

    Notes
    -----
    - If both `geom_names1` and `geom_names2` are provided, only contacts between these geometries are returned.
    - If only one of `geom_names1` or `geom_names2` is provided, all contacts involving those geometries are returned.
    - If neither parameter is provided, the function returns all detected contact states.

    Examples
    --------
    # Example 1: Retrieve all contact states
    in_contact, contact_states = get_contact_states(model, data)

    # Example 2: Retrieve contact states for a specific geometry by name
    in_contact, contact_states = get_contact_states(model, data, geom_names1='geom1')

    # Example 3: Retrieve contact states between two specific geometries by ID
    in_contact, contact_states = get_contact_states(model, data, geom_names1=3, geom_names2=5)

    # Example 4: Retrieve contact states for multiple geometries
    in_contact, contact_states = get_contact_states(model, data, geom_names1=['geom1', 'geom2'])

    # Example 5: Retrieve contacts between two lists of geometries
    in_contact, contact_states = get_contact_states(model, data, geom_names1=[3, 5], geom_names2=['geom6', 'geom7'])
    """

    def get_geom_ids(geom_names):
        """Helper function to convert names/IDs to a list of geometry IDs."""
        if geom_names is None:
            return None
        if isinstance(geom_names, (int, str)):
            geom_names = [geom_names]  # Convert single value to list
        print(f"### {geom_names=} ###")
        return [
            geom if isinstance(geom, int) else name2id(model, geom, ObjType.GEOM)
            for geom in geom_names
        ]

    geom_ids1 = get_geom_ids(geom_names1)
    geom_ids2 = get_geom_ids(geom_names2)

    # Get all contact states
    contact_states: List[ContactState] = []

    for i in range(data.ncon):
        c: Contact = data.contact
        print(c)
        quit()
        contact_states.append(ContactState.from_contact(c))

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
