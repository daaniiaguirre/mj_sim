from typing import List

import numpy as np

from robots.base_robot import BaseRobot
from utils.math import skew_symmetric
from utils.mj import JointType, ObjType, get_pose, get_type


def compute_Ri_bar(contact_frame: np.ndarray) -> np.ndarray:
    assert contact_frame.shape == (3, 3), (
        f"Contact frame should be (3,3), but got {contact_frame.shape}"
    )

    zero_3x3 = np.zeros(shape=(3, 3))
    Ri_bar = np.block([[contact_frame, zero_3x3], [zero_3x3, contact_frame]])

    return Ri_bar


def compute_Pi(contact_point: np.ndarray, p_world_object: np.ndarray) -> np.ndarray:
    _check_object_position(p_world_object)
    _check_contact_point(contact_point)

    I_3x3 = np.eye(3)
    zero_3x3 = np.zeros(shape=(3, 3))
    Si = skew_symmetric(contact_point - p_world_object)
    Pi = np.block([[I_3x3, zero_3x3], [Si, I_3x3]])
    return Pi


def compute_Gi(
    contact_point: np.ndarray, contact_frame: np.ndarray, p_world_object: np.ndarray
) -> np.ndarray:
    Pi = compute_Pi(contact_point=contact_point, p_world_object=p_world_object)
    Ri_bar = compute_Ri_bar(contact_frame)

    Gi_T = Ri_bar.T @ Pi.T
    Gi = Gi_T.T

    return Gi


def compute_G(
    contact_points: np.ndarray, contact_frames: np.ndarray, p_world_object: np.ndarray
) -> np.ndarray:
    if contact_points is not isinstance(contact_points, np.ndarray):
        contact_points = np.array(contact_points)
    if p_world_object is not isinstance(p_world_object, np.ndarray):
        p_world_object = np.array(p_world_object)
    if contact_frames is not isinstance(contact_frames, np.ndarray):
        contact_frames = np.array(contact_frames)

    Gis = [
        compute_Gi(
            contact_point=contact_points[i],
            contact_frame=contact_frames[i],
            p_world_object=p_world_object,
        )
        for i in range(len(contact_points))
    ]

    return np.hstack([Gi for Gi in Gis])


def compute_zij(finger: BaseRobot, contact_point: np.ndarray) -> np.ndarray:
    joint_ids = finger.info.joint_ids

    joint_frames = [
        get_pose(finger.model, finger.data, jid, ObjType.JOINT) for jid in joint_ids
    ]
    zero_3x1 = np.zeros(3)

    for j, jid in enumerate(joint_ids):
        dj = np.zeros(3)
        kj = np.zeros(3)
        joint_type = get_type(finger.model, jid, ObjType.JOINT)
        if joint_type is JointType.HINGE:
            S = skew_symmetric(contact_point - joint_frames[j].t)
            zj = joint_frames[j].R[:, 2]
            dj = S.T @ zj
            kj = zj
        elif joint_type is JointType.SLIDE:
            zj = joint_frames[j].R[:, 2]
            dj = zj
            kj = zero_3x1
    return np.vstack(dj, kj)


def compute_Z(contact_points: np.ndarray, fingers: List[BaseRobot]) -> np.ndarray:
    pass


def _check_contact_point(contact_point: np.ndarray):
    assert contact_point.shape == (3,), (
        f"Contact point should be (3,), but got {contact_point.shape}"
    )


def _check_object_position(p_world_object: np.ndarray):
    assert p_world_object.shape == (3,), (
        f"Object position should be (3,), but got {p_world_object.shape}"
    )
