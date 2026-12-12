
import numpy as np
import pytest

from src.depth.calibration import (
    load_camera_matrix,
    pixel_to_ray,
)


def test_load_camera_matrix(tmp_path):
    """Test that a valid 3x3 camera matrix is loaded correctly."""

    calibration_file = tmp_path / "calib.txt"

    matrix = np.array([
        [721.5, 0.0, 609.5],
        [0.0, 721.5, 172.8],
        [0.0, 0.0, 1.0],
    ])

    np.savetxt(calibration_file, matrix)

    loaded_matrix = load_camera_matrix(calibration_file)

    assert loaded_matrix.shape == (3, 3)
    np.testing.assert_array_almost_equal(loaded_matrix, matrix)


def test_invalid_calibration_matrix(tmp_path):
    """Test that invalid calibration data raises an error."""

    calibration_file = tmp_path / "invalid.txt"

    np.savetxt(calibration_file, [1, 2, 3, 4])

    with pytest.raises(ValueError):
        load_camera_matrix(calibration_file)


def test_pixel_to_ray_at_principal_point():
    """The principal point should produce a ray along the optical axis."""

    camera_matrix = np.array([
        [721.5, 0.0, 609.5],
        [0.0, 721.5, 172.8],
        [0.0, 0.0, 1.0],
    ])

    ray = pixel_to_ray(609.5, 172.8, camera_matrix)

    expected_ray = np.array([0.0, 0.0, 1.0])

    np.testing.assert_allclose(ray, expected_ray, atol=1e-8)
