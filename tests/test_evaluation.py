import pytest

from src.evaluation.evaluate_detections import calculate_iou


def test_identical_boxes():
    box1 = [10, 10, 50, 50]
    box2 = [10, 10, 50, 50]

    assert calculate_iou(box1, box2) == pytest.approx(1.0)


def test_non_overlapping_boxes():
    box1 = [10, 10, 30, 30]
    box2 = [40, 40, 60, 60]

    assert calculate_iou(box1, box2) == pytest.approx(0.0)


def test_partially_overlapping_boxes():
    box1 = [0, 0, 10, 10]
    box2 = [5, 5, 15, 15]

    assert calculate_iou(box1, box2) == pytest.approx(1 / 7)


def test_boxes_touching_at_edges():
    box1 = [0, 0, 10, 10]
    box2 = [10, 0, 20, 10]

    assert calculate_iou(box1, box2) == pytest.approx(0.0)
