from typing import List, Union

import numpy as np
import pandas as pd
import spatialmath as sm
import spatialmath.base as smb
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp


def make_tf(
    pos: Union[np.ndarray, list] = [0, 0, 0],
    ori: Union[np.ndarray, sm.SE3, sm.SO3] = [1, 0, 0, 0],
) -> sm.SE3:
    """
    Create a SE3 transformation matrix.

    Parameters:
    - pos (np.ndarray): Translation vector [x, y, z].
    - ori (Union[np.ndarray, SE3]): Orientation, can be a rotation matrix, quaternion, or SE3 object.

    Returns:
    - SE3: Transformation matrix.
    """

    if isinstance(ori, list):
        ori = np.array(ori)

    if isinstance(ori, sm.SO3):
        ori = ori.R

    if isinstance(pos, sm.SE3):
        pose = pos
        pos = pose.t
        ori = pose.R

    if len(ori) == 9:
        ori = np.reshape(ori, (3, 3))

    # Convert ori to SE3 if it's already a rotation matrix or a quaternion
    if isinstance(ori, np.ndarray):
        if ori.shape == (3, 3):  # Assuming ori is a rotation matrix
            ori = ori
        elif ori.shape == (4,):  # Assuming ori is a quaternion
            ori = sm.UnitQuaternion(s=ori[0], v=ori[1:]).R
        elif ori.shape == (3,):  # Assuming ori is rpy
            ori = sm.SE3.Eul(ori, unit="rad").R

    T_R = smb.r2t(ori) if is_R_valid(ori) else smb.r2t(make_R_valid(ori))
    R = sm.SE3(T_R, check=False).R

    # Combine translation and orientation
    T = sm.SE3.Rt(R=R, t=pos, check=False)

    return T


def is_R_valid(R: np.ndarray, tol: float = 1e-8) -> bool:
    """
    Checks if the input matrix R is a valid 3x3 rotation matrix.

    Parameters:
            R (np.ndarray): The input matrix to be checked.
            tol (float, optional): Tolerance for numerical comparison. Defaults to 1e-8.

    Returns:
            bool: True if R is a valid rotation matrix, False otherwise.

    Raises:
            ValueError: If R is not a 3x3 matrix.
    """
    # Check if R is a 3x3 matrix
    if not isinstance(R, np.ndarray) or R.shape != (3, 3):
        raise ValueError(f"Input is not a 3x3 matrix. R is \n{R}")

    # Check if R is orthogonal
    is_orthogonal = np.allclose(np.dot(R.T, R), np.eye(3), atol=tol)

    # Check if the determinant is 1
    det = np.linalg.det(R)

    return is_orthogonal and np.isclose(det, 1.0, atol=tol)


def is_ori_valid(ori: Union[np.ndarray, sm.SE3] = [1, 0, 0, 0]) -> bool:
    """
    Checks if the input orientation representation (ori) is valid.

    Parameters:
            ori (Union[np.ndarray, sm.SE3], optional): The orientation representation to be checked.
                    It could be a rotation matrix (3x3), quaternion (4,), or Euler angles (3,).
                    Defaults to [1,0,0,0].

    Returns:
            bool: True if the orientation representation is valid, False otherwise.

    Raises:
            ValueError: If the input is not a valid rotation matrix, quaternion, or Euler angles.
    """
    if isinstance(ori, np.ndarray):
        if ori.shape == (3, 3):  # Assuming ori is a rotation matrix
            ori = ori
            # ori = SE3(smb.r2t(ori))
        elif ori.shape == (4,):  # Assuming ori is a quaternion
            ori = sm.UnitQuaternion(s=ori[0], v=ori[1:]).R
            # ori = smb.r2t(UnitQuaternion(s=ori[0],v=ori[1:]).R)
        elif ori.shape == (3,):  # Assuming ori is rpy
            ori = sm.SE3.Eul(ori, unit="rad").R
            # ori = SE3.Eul(ori, unit='rad')

    R = ori

    if is_R_valid(R):
        return R
    else:
        return make_R_valid(R)


def make_R_valid(R: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    """
    Makes the input matrix R a valid 3x3 rotation matrix.

    Parameters:
            R (np.ndarray): The input matrix to be made valid.
            tol (float, optional): Tolerance for numerical comparison. Defaults to 1e-6.

    Returns:
            np.ndarray: A valid 3x3 rotation matrix derived from the input matrix R.

    Raises:
            ValueError: If the input is not a 3x3 matrix or if it cannot be made a valid rotation matrix.
    """
    if not isinstance(R, np.ndarray):
        R = np.array(R)

    # Check if R is a 3x3 matrix
    if R.shape != (3, 3):
        raise ValueError("Input is not a 3x3 matrix")

    # Step 1: Gram-Schmidt Orthogonalization
    Q, _ = np.linalg.qr(R)

    # Step 2: Ensure determinant is 1
    det = np.linalg.det(Q)
    if np.isclose(det, 0.0, atol=tol):
        raise ValueError("Invalid rotation matrix (determinant is zero)")

    # Step 3: Ensure determinant is positive
    if det < 0:
        Q[:, 2] *= -1

    return Q


def csvread(
    path: str,
    headers: List[str] = [
        "target_TCP_pose_0",
        "target_TCP_pose_1",
        "target_TCP_pose_2",
        "target_TCP_pose_3",
        "target_TCP_pose_4",
        "target_TCP_pose_5",
    ],
) -> sm.SE3:
    """
    Read a CSV file with columns ["x", "y", "z", "roll", "pitch", "yaw"]
    and build SE3 homogeneous transformation matrices.

    Parameters:
    - path (str): The path to the CSV file.

    Returns:
    - sm.SE3: A sequence of SE3 transformation matrices.
    """
    # Read the CSV file
    df = pd.read_csv(path)

    # Ensure the required columns are present
    if not all(col in df.columns for col in headers):
        raise ValueError(f"CSV file must contain the following columns: {headers}")

    # Build SE3 transformation matrices
    transformations = []
    for _, row in df.iterrows():
        # Create a transformation matrix from translation and rotation
        translation = [row[headers[0]], row[headers[1]], row[headers[2]]]
        rotation = smb.trnorm(
            smb.rpy2r([row[headers[3]], row[headers[4]], row[headers[5]]], order="xyz")
        )
        transformations.append(sm.SE3.Rt(rotation, translation))

    return sm.SE3(transformations)


def trapezoidal_times(steps, accel_ratio=0.1, decel_ratio=0.1):
    """
    Generate trapezoidal profile timing steps.

    Parameters:
    - steps: int, number of steps.
    - accel_ratio: float, ratio of acceleration phase duration to total duration.
    - decel_ratio: float, ratio of deceleration phase duration to total duration.

    Returns:
    - np.ndarray, array of times normalized to [0, 1].
    """
    accel_steps = int(accel_ratio * steps)
    decel_steps = int(decel_ratio * steps)
    const_steps = steps - accel_steps - decel_steps

    # Generate time steps for each phase
    accel_times = np.linspace(0, accel_ratio, accel_steps, endpoint=False)
    const_times = np.linspace(accel_ratio, 1 - decel_ratio, const_steps, endpoint=False)
    decel_times = np.linspace(1 - decel_ratio, 1, decel_steps)

    # Concatenate the times
    times = np.concatenate((accel_times, const_times, decel_times))
    return times


def interpolate(
    T_start: sm.SE3,
    T_end: sm.SE3,
    n_steps: int = 10,
    accel_ratio: float = 0.1,
    decel_ratio: float = 0.1,
) -> List[sm.SE3]:
    """
    Interpolate between two SE3 homogeneous transformation matrices with a trapezoidal profile.

    Parameters:
    - T_start: SE3, starting transformation matrix.
    - T_end: SE3, ending transformation matrix.
    - n_steps: int, number of interpolation n_steps.
    - accel_ratio: float, ratio of acceleration phase duration to total duration.
    - decel_ratio: float, ratio of deceleration phase duration to total duration.

    Returns:
    - List[SE3], list of interpolated SE3 transformation matrices.
    """
    # Extract translation components
    t_start = T_start.t
    t_end = T_end.t

    # Extract rotation components and convert to numpy arrays
    R_start = T_start.R
    R_end = T_end.R

    # Initialize list of interpolated transformations
    interpolated_trajectories = []

    # Generate trapezoidal times
    times = trapezoidal_times(n_steps, accel_ratio, decel_ratio)

    # Create SLERP object
    slerp = Slerp([0, 1], R.from_matrix([R_start, R_end]))

    for alpha in times:
        # Interpolate translations
        t_interp = (1 - alpha) * t_start + alpha * t_end

        # Interpolate rotations using SLERP
        R_interp = slerp([alpha]).as_matrix()[0]

        # Create the interpolated SE3 transformation matrix
        T_interp = sm.SE3.Rt(R_interp, t_interp)

        # Add to the list
        interpolated_trajectories.append(T_interp)

    return interpolated_trajectories


def save_traj(Traj: List[sm.SE3], save_path: str) -> None:
    """
    Save a list of SE3 transformation matrices to a CSV file.

    Parameters:
    - Traj: List[SE3]
        A list of SE3 objects representing the trajectory.
    - save_path: str
        The file path where the trajectory will be saved as a CSV file.

    Raises:
    - TypeError: If Traj is not a list of SE3 objects or save_path is not a string.
    """
    if not isinstance(Traj, list) or not all(isinstance(se3, sm.SE3) for se3 in Traj):
        raise TypeError("Traj must be a list of SE3 objects")
    if not isinstance(save_path, str):
        raise TypeError("save_path must be a string")

    # Convert the SE3 objects to 4x4 numpy arrays
    matrices = [se3.A for se3 in Traj]

    # Save to a CSV file
    np.savetxt(save_path, np.vstack(matrices), delimiter=",")
