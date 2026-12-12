import numpy as np

from src.depth.distance_estimation import estimate_distance_from_bbox


def create_camera_matrix():
    """Create a sample KITTI-style camera intrinsic matrix."""

    return np.array([
        [721.5, 0.0, 609.5],
        [0.0, 721.5, 172.8],
        [0.0, 0.0, 1.0],
    ])


def test_valid_bbox_returns_positive_distance():
    """A valid bounding box below the horizon should return a positive distance."""

    camera_matrix = create_camera_matrix()

    bbox = [500, 150, 600, 220]

    distance = estimate_distance_from_bbox(bbox, camera_matrix)

    assert distance is not None
    assert np.isfinite(distance)
    assert distance > 0


def test_bbox_near_horizon_returns_none():
    """A bounding box near the horizon should be rejected."""

    camera_matrix = create_camera_matrix()

    bbox = [500, 150, 600, 175]

    distance = estimate_distance_from_bbox(bbox, camera_matrix)

    assert distance is None


def test_bbox_above_horizon_returns_none():
    """A bounding box above the horizon should be rejected."""

    camera_matrix = create_camera_matrix()

    bbox = [500, 100, 600, 160]

    distance = estimate_distance_from_bbox(bbox, camera_matrix)

    assert distance is None