from pathlib import Path
import csv
import numpy as np

from src.depth.calibration import load_camera_matrix
from src.depth.distance_estimation import estimate_distance_from_bbox


ROOT = Path(__file__).resolve().parents[2]

LABEL_DIR = ROOT / "data/samples/labels"
CALIB_DIR = ROOT / "data/samples/calib"

RESULTS_DIR = ROOT / "reports/depth_estimation"

YOLO_VALID_CSV = RESULTS_DIR / "yolo_distance_results.csv"
YOLO_UNRELIABLE_CSV = RESULTS_DIR / "yolo_unreliable_results.csv"

OUTPUT_CSV = RESULTS_DIR / "method_comparison.csv"

IOU_THRESHOLD = 0.50


def load_ground_truth(label_path):
    """Load ground-truth bounding boxes and distances."""

    annotations = []

    with open(label_path, "r") as file:
        for line in file:

            fields = line.split()

            if not fields or fields[0] != "Car":
                continue

            x1, y1, x2, y2 = map(float, fields[1:5])
            distance = float(fields[5])

            annotations.append({
                "bbox": [x1, y1, x2, y2],
                "ground_truth": distance
            })

    return annotations


def load_yolo_detections():
    """Load both reliable and unreliable YOLO detections."""

    detections = []

    for csv_path, reliable in [
        (YOLO_VALID_CSV, True),
        (YOLO_UNRELIABLE_CSV, False)
    ]:

        if not csv_path.exists():
            continue

        with open(csv_path, "r", newline="") as file:

            for row in csv.DictReader(file):

                detections.append({
                    "image_id": str(row["image_id"]).zfill(6),
                    "detection_number": int(row["detection_number"]),
                    "confidence": float(row["confidence"]),
                    "bbox": [
                        float(row["x1"]),
                        float(row["y1"]),
                        float(row["x2"]),
                        float(row["y2"])
                    ],
                    "estimated_distance": (
                        float(row["estimated_distance_m"])
                        if reliable else None
                    )
                })

    return detections


def calculate_iou(box1, box2):
    """Calculate Intersection over Union for two xyxy boxes."""

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])

    union = area1 + area2 - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def match_detections(ground_truth, predictions):
    """
    Greedy one-to-one matching based on descending IoU.
    Each ground-truth box and prediction can match only once.
    """

    candidates = []

    for gt_index, gt in enumerate(ground_truth):
        for pred_index, pred in enumerate(predictions):

            iou = calculate_iou(gt["bbox"], pred["bbox"])

            if iou >= IOU_THRESHOLD:
                candidates.append((iou, gt_index, pred_index))

    candidates.sort(reverse=True)

    matched_gt = set()
    matched_predictions = set()
    matches = []

    for iou, gt_index, pred_index in candidates:

        if gt_index in matched_gt or pred_index in matched_predictions:
            continue

        matched_gt.add(gt_index)
        matched_predictions.add(pred_index)

        matches.append((gt_index, pred_index, iou))

    return matches, len(ground_truth) - len(matched_gt), len(predictions) - len(matched_predictions)


def calculate_metrics(errors):
    """Calculate MAE, RMSE and MAPE."""

    if not errors:
        return None

    errors = np.array(errors, dtype=float)

    return {
        "MAE": np.mean(np.abs(errors)),
        "RMSE": np.sqrt(np.mean(errors ** 2))
    }


def main():

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    all_predictions = load_yolo_detections()

    predictions_by_image = {}

    for prediction in all_predictions:
        predictions_by_image.setdefault(
            prediction["image_id"], []
        ).append(prediction)

    total_gt = 0
    total_predictions = 0
    total_tp = 0
    total_fp = 0
    total_fn = 0

    gt_box_errors = []
    yolo_box_errors = []
    yolo_percentage_errors = []

    comparison_rows = []

    label_files = sorted(LABEL_DIR.glob("*.txt"))

    for label_path in label_files:

        image_id = label_path.stem.zfill(6)
        calibration_path = CALIB_DIR / f"{image_id}.txt"

        if not calibration_path.exists():
            print(f"Skipping {image_id}: calibration missing")
            continue

        ground_truth = load_ground_truth(label_path)
        predictions = predictions_by_image.get(image_id, [])

        camera_matrix = load_camera_matrix(calibration_path)

        matches, fn, fp = match_detections(
            ground_truth,
            predictions
        )

        total_gt += len(ground_truth)
        total_predictions += len(predictions)
        total_tp += len(matches)
        total_fp += fp
        total_fn += fn

        for gt_index, pred_index, iou in matches:

            gt = ground_truth[gt_index]
            pred = predictions[pred_index]

            gt_distance = gt["ground_truth"]

            # Estimate distance using the ground-truth box.
            gt_box_distance = estimate_distance_from_bbox(
                gt["bbox"],
                camera_matrix
            )

            # Distance estimated using YOLO's predicted box.
            yolo_box_distance = pred["estimated_distance"]

            if gt_box_distance is None or yolo_box_distance is None:
                continue

            gt_box_error = abs(gt_box_distance - gt_distance)
            yolo_box_error = abs(yolo_box_distance - gt_distance)

            gt_box_errors.append(gt_box_error)
            yolo_box_errors.append(yolo_box_error)

            yolo_percentage_errors.append(
                yolo_box_error / gt_distance * 100
            )

            comparison_rows.append({
                "image_id": image_id,
                "gt_car_number": gt_index + 1,
                "yolo_detection_number": pred["detection_number"],
                "iou": round(iou, 4),
                "confidence": round(pred["confidence"], 4),
                "ground_truth_m": round(gt_distance, 3),
                "gt_box_estimated_m": round(gt_box_distance, 3),
                "yolo_box_estimated_m": round(yolo_box_distance, 3),
                "gt_box_error_m": round(gt_box_error, 3),
                "yolo_box_error_m": round(yolo_box_error, 3)
            })

    # Save matched distance comparisons.
    if comparison_rows:

        with open(OUTPUT_CSV, "w", newline="") as file:

            writer = csv.DictWriter(
                file,
                fieldnames=comparison_rows[0].keys()
            )

            writer.writeheader()
            writer.writerows(comparison_rows)

    print("\n========== YOLO DETECTION MATCHING ==========")

    print(f"Ground-truth cars: {total_gt}")
    print(f"YOLO detections:   {total_predictions}")
    print(f"True positives:    {total_tp}")
    print(f"False positives:   {total_fp}")
    print(f"False negatives:   {total_fn}")

    precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0
    recall = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0

    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")

    print("\n========== DISTANCE COMPARISON ==========")

    print(f"Matched cars with two valid estimates: {len(comparison_rows)}")

    gt_metrics = calculate_metrics(gt_box_errors)
    yolo_metrics = calculate_metrics(yolo_box_errors)

    if gt_metrics and yolo_metrics:

        print("\nGround-truth bounding boxes:")
        print(f"MAE:  {gt_metrics['MAE']:.2f} m")
        print(f"RMSE: {gt_metrics['RMSE']:.2f} m")

        print("\nYOLO-predicted bounding boxes:")
        print(f"MAE:  {yolo_metrics['MAE']:.2f} m")
        print(f"RMSE: {yolo_metrics['RMSE']:.2f} m")
        print(f"MAPE: {np.mean(yolo_percentage_errors):.2f}%")

        print("\nDifference in MAE:")
        print(
            f"{yolo_metrics['MAE'] - gt_metrics['MAE']:.2f} m"
        )

    print("\n========== OUTPUT ==========")
    print(f"Comparison CSV: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()