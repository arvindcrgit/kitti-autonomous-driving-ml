from pathlib import Path
import numpy as np


def load_camera_matrix(calibration_path):
    """
    Load the 3x3 camera intrinsic matrix from a KITTI calibration file.

    The file contains 9 values arranged as a 3x3 matrix.
    """

    calibration_path = Path(calibration_path)

    values = np.loadtxt(calibration_path)

    if values.size != 9:
        raise ValueError(
            f"Expected 9 calibration values, got {values.size}"
        )

    camera_matrix = values.reshape(3, 3)

    if not np.all(np.isfinite(camera_matrix)):
        raise ValueError("Calibration matrix contains invalid values.")

    if np.linalg.det(camera_matrix) == 0:
        raise ValueError("Camera matrix is singular.")

    return camera_matrix


def pixel_to_ray(u, v, camera_matrix):
    """
    Convert an image pixel coordinate into a 3D camera viewing ray.

    Args:
        u: Horizontal pixel coordinate.
        v: Vertical pixel coordinate.
        camera_matrix: 3x3 camera intrinsic matrix.

    Returns:
        A 3D direction vector in camera coordinates.
    """

    pixel = np.array([u, v, 1.0])

    ray = np.linalg.inv(camera_matrix) @ pixel

    return ray