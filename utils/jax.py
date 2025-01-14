from dataclasses import dataclass, field
from typing import List, Tuple, Union

import brax.base as base
import jax
import jaxlie as jaxl
import mujoco.mjx as mjx
import numpy as np
from jax import numpy as jp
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
    dist: jax.Array
    pos: jax.Array
    frame: jax.Array
    includemargin: jax.Array
    friction: jax.Array
    solref: jax.Array
    solreffriction: jax.Array
    solimp: jax.Array
    # unsupported: mu, H (calculated locally in solver.py)
    dim: np.ndarray
    geom1: jax.Array
    geom2: jax.Array
    geom: jax.Array
    # unsupported: flex, elem, vert, exclude
    efc_address: np.ndarray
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

    def __contact_force_decode_pyramid(
        con_dim: int,
        efc_force_pyramid: Float[Array, "con_dim"],
        friction_mu: Float[Array, "con_dim"],
    ) -> Float[Array, "con_dim"]:
        """
        Convert pyramid representation to contact force.
        See https://github.com/google-deepmind/mujoco/blob/main/src/engine/engine_util_misc.c#L775
        :return:
        """
        force = jnp.zeros(con_dim)
        if con_dim == 1:
            return force.at[0].set(efc_force_pyramid[0])

        # force_normal = sum(pyramid0_i + pyramid1_i)
        for i in range(2 * (con_dim - 1)):
            force = force.at[0].add(efc_force_pyramid[i])

        # force_tangent_i = (pyramid0_i - pyramid1_i) * mu_i
        for i in range(con_dim - 1):
            force = force.at[i + 1].set(
                (efc_force_pyramid[2 * i] - efc_force_pyramid[2 * i + 1])
                * friction_mu[i]
            )
        return force

    # https://github.com/google-deepmind/mujoco/issues/1555
    def get_contact_force(
        sys: mjx.Model,
        state_sim: brax.mjx.base.State,
        contact_id: int,
        transform_in_world_frame=False,
    ) -> Float[Array, "con_dim"]:
        """
        Get 6D force:torque for one contact, in contact frame.
        If con_dim of contact is just 3, this will return just the 3D forces.
        See: https://github.com/google-deepmind/mujoco/blob/main/src/engine/engine_support.c#L1707

        :param sys:
        :param state_sim:
        :param contact_id: the index of the contact e.g. in state_sim.contact.geom[contact_id, :]
        :param transform_in_world_frame: if true, the force will be transformed into the world frame (just works with con_dim = 3).
        :return:
        """
        cond_dim = state_sim.contact.dim[contact_id]
        efc_addr = state_sim.contact.efc_address[contact_id]
        if sys.opt.cone == mjx.ConeType.PYRAMIDAL:
            forces = __contact_force_decode_pyramid(
                cond_dim,
                efc_force_pyramid=state_sim.efc_force[efc_addr:],
                friction_mu=state_sim.contact.friction[contact_id],
            )
        else:
            forces = state_sim.efc_force[contact_id : contact_id + cond_dim]

        if transform_in_world_frame:
            frame_rot_mat = state_sim.contact.frame[contact_id]
            assert cond_dim == 3
            # rotate forces into global frame
            # see: https://github.com/google-deepmind/mujoco/blob/main/src/engine/engine_vis_visualize.c#L230C19-L230C22
            forces = frame_rot_mat.T @ forces
        return forces


def get_contact_states(
    data: mjx.Data,
    model: mjx.Model,
    geom_names1: Union[int, str, List[Union[int, str]], np.ndarray] = None,
    geom_names2: Union[int, str, List[Union[int, str]], np.ndarray] = None,
) -> Tuple[bool, List[Contact]]:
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

    for i in range(data.ncon):
        print(type(data.contact))
        print(data.contact)
        for attr in dir(data.contact):
            print(f"{attr}: {getattr(data.contact, attr)}")

        contact = data.contact[i]
        # cs = ContactState.from_mjcontact(contact, data, model, i)
        contact_states.append(contact)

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
