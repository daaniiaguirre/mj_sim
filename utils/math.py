import math
from typing import List, Tuple, Union

import numpy as np

# Type alias for vectors
Vector = Union[List[float], Tuple[float, ...], np.ndarray]


def rotate_vector_2d(vector: Tuple[float, float], angle: float) -> np.ndarray:
    """
    Rotate a 2D vector by a given angle in radians.

    Parameters
    ----------
    vector : Tuple[float, float]
        The 2D vector to rotate.
    angle : float
        The angle in radians to rotate the vector by.

    Returns
    -------
    np.ndarray
        The rotated 2D vector.
    """
    return np.array(
        [
            vector[0] * math.cos(angle) - vector[1] * math.sin(angle),
            vector[0] * math.sin(angle) + vector[1] * math.cos(angle),
        ]
    )


def dotproduct(v1: Vector, v2: Vector) -> float:
    """
    Calculate the dot product of two vectors.

    Parameters
    ----------
    v1 : Vector
        The first vector.
    v2 : Vector
        The second vector.

    Returns
    -------
    float
        The dot product of v1 and v2.

    Raises
    ------
    TypeError
        If either v1 or v2 is not a list, tuple, or ndarray of floats.
    ValueError
        If the lengths of v1 and v2 are not equal.
    """
    if not isinstance(v1, (list, tuple, np.ndarray)) or not isinstance(
        v2, (list, tuple, np.ndarray)
    ):
        raise TypeError("Both v1 and v2 must be lists, tuples, or ndarrays of floats.")
    if len(v1) != len(v2):
        raise ValueError("Vectors v1 and v2 must be of the same length.")
    return np.dot(v1, v2)


def length(v: Vector) -> float:
    """
    Calculate the length (magnitude) of a vector.

    Parameters
    ----------
    v : Vector
        The vector.

    Returns
    -------
    float
        The length of the vector.

    Raises
    ------
    TypeError
        If v is not a list, tuple, or ndarray of floats.
    """
    if not isinstance(v, (list, tuple, np.ndarray)):
        raise TypeError("v must be a list, tuple, or ndarray of floats.")
    return np.linalg.norm(v)


def angle(v1: Vector, v2: Vector) -> float:
    """
    Calculate the angle between two vectors in radians.

    Parameters
    ----------
    v1 : Vector
        The first vector, represented as a list, tuple, or numpy ndarray of floats.
    v2 : Vector
        The second vector, represented as a list, tuple, or numpy ndarray of floats.

    Returns
    -------
    float
        The angle in radians between `v1` and `v2`, computed using the dot product formula.

    Raises
    ------
    TypeError
        If `v1` or `v2` is not a list, tuple, or numpy ndarray of floats.
    ValueError
        If `v1` and `v2` do not have the same length.

    Notes
    -----
    - The angle is calculated using the arccosine of the normalized dot product of the vectors.
    - Ensure that both vectors are non-zero before calling this function.
    """
    if not isinstance(v1, (list, tuple, np.ndarray)) or not isinstance(
        v2, (list, tuple, np.ndarray)
    ):
        raise TypeError("Both v1 and v2 must be lists, tuples, or ndarrays of floats.")
    if len(v1) != len(v2):
        raise ValueError("Vectors v1 and v2 must be of the same length.")
    angle = np.arccos(dotproduct(v1, v2) / (length(v1) * length(v2)))
    return angle


def flip(v: Vector) -> np.ndarray:
    """
    Flip a vector element-wise by multiplying it with -1.

    Parameters
    ----------
    v : Vector
        The vector to flip.

    Returns
    -------
    np.ndarray
        The flipped vector.
    """
    return np.array(v) * -1


def gcd(a: float, b: float) -> float:
    """
    Compute the greatest common divisor (GCD) of two numbers using the Euclidean algorithm.

    Parameters
    ----------
    a : float
        The first number.
    b : float
        The second number.

    Returns
    -------
    float
        The GCD of a and b.
    """
    if a < b:
        return gcd(b, a)
    if abs(b) < 1e-5:
        return a
    else:
        return gcd(b, a - math.floor(a / b) * b)


def lcm(a: Union[float, List[float]], b: float = None) -> float:
    """
    Compute the least common multiple (LCM) of two numbers or a list of numbers.

    Parameters
    ----------
    a : Union[float, List[float]]
        The first number or a list of numbers.
    b : float, optional
        The second number (if a is a single number).

    Returns
    -------
    float
        The LCM of the input numbers.
    """
    if b is not None:
        return (a * b) / gcd(a, b)
    else:
        out = lcm(a[0], a[1])
        for i in range(2, len(a)):
            out = lcm(out, a[i])
        return out
