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
    Create an SE3 transformation matrix from the provided position and orientation.

    This function constructs a SE3 transformation matrix that combines a translation vector
    and an orientation. The orientation can be specified in various formats including rotation
    matrices, quaternions, or SE3 objects. The function handles conversion between these formats
    and constructs the final SE3 transformation matrix.

    Parameters
    ----------
    pos : Union[np.ndarray, list], optional
        The translation vector as a list or ndarray with shape (3,). Defaults to [0, 0, 0].
    ori : Union[np.ndarray, sm.SE3, sm.SO3], optional
        The orientation can be a rotation matrix (3x3), quaternion (4,), or SE3 object.
        Defaults to [1, 0, 0, 0].

    Returns
    ----------
    sm.SE3
        The resulting SE3 transformation matrix combining the provided position and orientation.

    Notes
    -----
    - The function handles various input formats for orientation and performs necessary conversions.
    - The position and orientation must be compatible with SE3 transformation.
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
    Check if the given matrix is a valid 3x3 rotation matrix.

    This function verifies that the provided matrix is a valid rotation matrix by checking
    its orthogonality and ensuring that its determinant is close to 1. The function uses a
    tolerance level to account for numerical inaccuracies.

    Parameters
    ----------
    R : np.ndarray
        The matrix to be checked.
    tol : float, optional
        Tolerance for numerical comparison. Defaults to 1e-8.

    Returns
    ----------
    bool
        True if the matrix is a valid rotation matrix, False otherwise.

    Raises
    ------
    ValueError
        If the input matrix is not 3x3.

    Notes
    -----
    - The function performs orthogonality check and determinant check.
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
    Check if the input orientation representation is valid.

    This function verifies if the provided orientation is valid, which can be in the form of
    a rotation matrix, quaternion, or Euler angles. It checks the validity of the rotation
    matrix derived from these representations.

    Parameters
    ----------
    ori : Union[np.ndarray, sm.SE3], optional
        The orientation representation to be checked. Could be a rotation matrix (3x3),
        quaternion (4,), or Euler angles (3,). Defaults to [1, 0, 0, 0].

    Returns
    ----------
    bool
        True if the orientation representation is valid, False otherwise.

    Notes
    -----
    - The function performs conversion to rotation matrix if necessary and validates it.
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
    Make the input matrix a valid 3x3 rotation matrix.

    This function corrects the input matrix to ensure it is a valid rotation matrix. It
    uses Gram-Schmidt orthogonalization and adjusts the determinant to be positive.

    Parameters
    ----------
    R : np.ndarray
        The matrix to be corrected.
    tol : float, optional
        Tolerance for numerical comparison. Defaults to 1e-6.

    Returns
    ----------
    np.ndarray
        A valid 3x3 rotation matrix derived from the input matrix.

    Raises
    ------
    ValueError
        If the input matrix cannot be made a valid rotation matrix.

    Notes
    -----
    - The function performs orthogonalization and adjusts the determinant if necessary.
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
    Read a CSV file and build SE3 homogeneous transformation matrices.

    This function reads a CSV file containing columns for translation and rotation (in roll,
    pitch, yaw) and constructs a sequence of SE3 transformation matrices from the data.

    Parameters
    ----------
    path : str
        The path to the CSV file containing the transformation data.
    headers : List[str], optional
        The headers of the CSV file columns that correspond to the translation and rotation data.
        Defaults to a predefined set of headers.

    Returns
    ----------
    sm.SE3
        A sequence of SE3 transformation matrices built from the CSV data.

    Raises
    ------
    ValueError
        If the CSV file does not contain the required columns.

    Notes
    -----
    - The CSV file must include columns specified in the `headers` parameter.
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

    This function creates a time array that represents a trapezoidal velocity profile, including
    acceleration, constant velocity, and deceleration phases.

    Parameters
    ----------
    steps : int
        The total number of steps for the trapezoidal profile.
    accel_ratio : float, optional
        The ratio of the acceleration phase duration to the total duration. Defaults to 0.1.
    decel_ratio : float, optional
        The ratio of the deceleration phase duration to the total duration. Defaults to 0.1.

    Returns
    ----------
    np.ndarray
        An array of times normalized to [0, 1] representing the trapezoidal profile.

    Notes
    -----
    - The time array includes segments for acceleration, constant velocity, and deceleration.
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
    Interpolate between two SE3 homogeneous transformation matrices using a trapezoidal profile.

    This function generates a list of SE3 transformation matrices by interpolating between
    a start and end transformation matrix. The interpolation uses a trapezoidal profile for smooth
    transitions.

    Parameters
    ----------
    T_start : sm.SE3
        The starting SE3 transformation matrix.
    T_end : sm.SE3
        The ending SE3 transformation matrix.
    n_steps : int, optional
        The number of interpolation steps. Defaults to 10.
    accel_ratio : float, optional
        The ratio of the acceleration phase duration to the total duration. Defaults to 0.1.
    decel_ratio : float, optional
        The ratio of the deceleration phase duration to the total duration. Defaults to 0.1.

    Returns
    ----------
    List[sm.SE3]
        A list of interpolated SE3 transformation matrices.

    Notes
    -----
    - Interpolation includes both translation and rotation components.
    - The function uses spherical linear interpolation (SLERP) for rotation.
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

    This function converts a list of SE3 objects into 4x4 numpy arrays and saves them to a CSV file.

    Parameters
    ----------
    Traj : List[sm.SE3]
        A list of SE3 objects representing the trajectory to be saved.
    save_path : str
        The file path where the trajectory will be saved as a CSV file.

    Returns
    ----------
    None

    Raises
    ------
    TypeError
        If Traj is not a list of SE3 objects or save_path is not a string.

    Notes
    -----
    - Ensure that Traj is a list of SE3 objects and save_path is a valid string path.
    """
    if not isinstance(Traj, list) or not all(isinstance(se3, sm.SE3) for se3 in Traj):
        raise TypeError("Traj must be a list of SE3 objects")
    if not isinstance(save_path, str):
        raise TypeError("save_path must be a string")

    # Convert the SE3 objects to 4x4 numpy arrays
    matrices = [se3.A for se3 in Traj]

    # Save to a CSV file
    np.savetxt(save_path, np.vstack(matrices), delimiter=",")
