import numpy as np

from src.depth.calibration import pixel_to_ray


CAMERA_HEIGHT = 1.65
HORIZON_MARGIN_PX = 10.0


def estimate_distance_from_bbox(
    bbox,
    camera_matrix,
    camera_height=CAMERA_HEIGHT
):
    """
    Estimate camera-to-ground-point distance using a bounding box
    and an assumed flat road plane.

    Returns None when the ground-contact point is too close
    to the horizon for a reliable estimate.
    """

    x1, y1, x2, y2 = bbox

    # Approximate the vehicle's road contact point.
    u = (x1 + x2) / 2.0
    v = y2

    # Principal point's vertical coordinate.
    cy = camera_matrix[1, 2]

    # Reject points too close to the horizon.
    if abs(v - cy) < HORIZON_MARGIN_PX:
        return None

    # Convert pixel coordinate into a 3D viewing ray.
    ray = pixel_to_ray(u, v, camera_matrix)

    # The road is below the camera in KITTI camera coordinates.
    if ray[1] <= 0:
        return None

    # Intersect the ray with the assumed road plane.
    scale = camera_height / ray[1]
    point_3d = scale * ray

    # Straight-line camera-to-ground-point distance.
    return float(np.linalg.norm(point_3d))