from typing import Union

import numpy as np
import open3d as o3d


def pcshow(point_cloud: Union[np.ndarray, list, str, o3d.geometry.PointCloud]):
    """
    Display a point cloud.

    Args:
            point_cloud: Either a file path to a PCD file, a numpy array representing the point cloud,
                                            or an Open3D point cloud object.
    """

    if isinstance(point_cloud, str):
        # Load point cloud from file
        pcd = o3d.io.read_point_cloud(point_cloud)
    elif isinstance(point_cloud, list):
        # Convert numpy array to Open3D point cloud
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(np.array(point_cloud))

    elif isinstance(point_cloud, np.ndarray):
        # Convert numpy array to Open3D point cloud
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(point_cloud)
    elif isinstance(point_cloud, o3d.geometry.PointCloud):
        # Point cloud is already an Open3D point cloud object
        pcd = point_cloud
    else:
        raise ValueError("Unsupported point cloud type")

    # Visualize the point cloud
    o3d.visualization.draw_geometries([pcd])


def pcread(filename: str) -> np.ndarray:
    """
    Read a point cloud from a PCD file.

    Args:
            filename (str): File path to the PCD file.

    Returns:
            np.ndarray: Numpy array representing the point cloud.
    """
    pcd = o3d.io.read_point_cloud(filename)
    return np.asarray(pcd.points)


def pcwrite(
    filename: str, point_cloud: Union[np.ndarray, list, str, o3d.geometry.PointCloud]
) -> None:
    """
    Write a point cloud to a PCD file.

    Args:
            point_cloud: Either a numpy array representing the point cloud
                                            or an Open3D point cloud object.
            filename (str): File path to save the PCD file.
    """
    if isinstance(point_cloud, np.ndarray):
        # Convert numpy array to Open3D point cloud
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(point_cloud)
    elif isinstance(point_cloud, o3d.geometry.PointCloud):
        # Point cloud is already an Open3D point cloud object
        pcd = point_cloud
    else:
        raise ValueError("Unsupported point cloud type")

    # Write the point cloud to a PCD file
    o3d.io.write_point_cloud(filename, pcd)


def hom(points: np.ndarray) -> np.ndarray:
    """
    Homogenize 3D points.

    Args:
            points (np.ndarray): Input points organized as nx3 or 3xn.

    Returns:
            np.ndarray: Homogenized points organized as nx4 or 4xn.
    """
    if isinstance(points, list):
        points = np.array(points)

    # Check if input points are organized as nx3 or 3xn
    if points.shape[1] == 3:
        homogeneous_points = np.hstack(
            (points, np.ones((points.shape[0], 1), dtype=points.dtype))
        )
    elif points.shape[0] == 3:
        homogeneous_points = np.vstack(
            (points, np.ones((1, points.shape[1]), dtype=points.dtype))
        )
    else:
        raise ValueError("Input points must be organized as nx3 or 3xn")

    return homogeneous_points


def dehom(points: np.ndarray) -> np.ndarray:
    """
    Dehomogenize 3D points.

    Args:
            points (np.ndarray): Input points organized as nx4 or 4xn.

    Returns:
            np.ndarray: Dehomogenized points organized as nx3 or 3xn.
    """
    if isinstance(points, list):
        points = np.array(points)

    # Check if input points are organized as nx4 or 4xn
    if points.shape[1] == 4:
        dehomogeneous_points = points[:, :3] / points[:, 3].reshape(-1, 1)
    elif points.shape[0] == 4:
        dehomogeneous_points = points[:3, :] / points[3, :].reshape(1, -1)
    else:
        raise ValueError("Input points must be organized as nx4 or 4xn")

    return dehomogeneous_points


def normalize(
    image: Union[np.ndarray, list, str, o3d.geometry.PointCloud],
) -> np.ndarray:
    """
    Normalize various types of input data to a NumPy array.

    Parameters:
    image (Union[np.ndarray, list, str, o3d.geometry.PointCloud]): The input data to be normalized. This can be:
        - np.ndarray: A NumPy array representing an image or other data.
        - list: A list of data points that can be converted to a NumPy array.
        - str: A string representing the file path to an image or point cloud file.
        - o3d.geometry.PointCloud: An Open3D point cloud object.

    Returns:
    np.ndarray: The normalized data as a NumPy array.

    Raises:
    ValueError: If the input type is not supported or if an error occurs during normalization.
    """
    if isinstance(image, np.ndarray):
        # Normalize NumPy array
        print(np.min(image), np.max(image))
        return (image - np.min(image)) / (np.max(image) - np.min(image))

    elif isinstance(image, list):
        # Convert list to NumPy array and normalize
        image_array = np.array(image)
        return (image_array - np.min(image_array)) / (
            np.max(image_array) - np.min(image_array)
        )

    elif isinstance(image, str):
        # Check if the file is an image or a point cloud
        if image.endswith((".png", ".jpg", ".jpeg", ".bmp", ".tiff")):
            from PIL import Image

            img = Image.open(image).convert("L")  # Convert to grayscale
            img_array = np.array(img)
            return (img_array - np.min(img_array)) / (
                np.max(img_array) - np.min(img_array)
            )
        elif image.endswith((".ply", ".pcd", ".xyz")):
            pcd = o3d.io.read_point_cloud(image)
            pcd_array = np.asarray(pcd.points)
            return (pcd_array - np.min(pcd_array)) / (
                np.max(pcd_array) - np.min(pcd_array)
            )
        else:
            raise ValueError("Unsupported file format")

    elif isinstance(image, o3d.geometry.PointCloud):
        # Normalize Open3D point cloud
        pcd_array = np.asarray(image.points)
        return (pcd_array - np.min(pcd_array)) / (np.max(pcd_array) - np.min(pcd_array))

    else:
        raise ValueError("Unsupported input type")
