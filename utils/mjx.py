from typing import Union

import jaxlie as jaxl
import mujoco.mjx as mjx
from jax import numpy as jp

from utils.mj import ObjType, name2id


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
    # Reshape rotation vector into a 3x3 matrix
    R = ori.reshape(3, 3)

    # Create a 4x4 identity matrix
    T = jp.eye(4)

    # Set rotation part
    T = T.at[:3, :3].set(R)

    # Set translation part
    T = T.at[:3, 3].set(pos)

    return jaxl.SE3.from_matrix(T)


def get_contact_states(model: mjx.Model, data: mjx.Data):
    pass
