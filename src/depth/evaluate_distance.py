from pathlib import Path
import csv
import numpy as np

from src.depth.calibration import load_camera_matrix
from src.depth.distance_estimation import estimate_distance_from_bbox


ROOT = Path(__file__).resolve().parents[2]

LABEL_DIR = ROOT / "data/samples/labels"
CALIB_DIR = ROOT / "data/samples/calib"

OUTPUT_DIR = ROOT / "reports/depth_estimation"

VALID_OUTPUT_CSV = OUTPUT_DIR / "distance_results.csv"
UNRELIABLE_OUTPUT_CSV = OUTPUT_DIR / "unreliable_detections.csv"


def load_annotations(label_path):
    """Load car bounding boxes and ground-truth distances."""

    annotations = []

    with open(label_path, "r") as file:
        for line in file:
            fields = line.split()

            if not fields or fields[0] != "Car":
                continue

            x1, y1, x2, y2 = map(float, fields[1:5])
            ground_truth = float(fields[5])

            annotations.append({
                "bbox": [x1, y1, x2, y2],
                "ground_truth": ground_truth
            })

    return annotations


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    valid_results = []
    unreliable_results = []

    errors = []
    percentage_errors = []

    label_files = sorted(LABEL_DIR.glob("*.txt"))

    for label_path in label_files:

        image_id = label_path.stem
        calib_path = CALIB_DIR / f"{image_id}.txt"

        if not calib_path.exists():
            print(f"Skipping {image_id}: calibration missing")
            continue

        camera_matrix = load_camera_matrix(calib_path)
        annotations = load_annotations(label_path)

        for car_number, annotation in enumerate(annotations, start=1):

            bbox = annotation["bbox"]
            ground_truth = annotation["ground_truth"]

            estimated = estimate_distance_from_bbox(
                bbox,
                camera_matrix
            )

            if estimated is None or ground_truth <= 0:

                unreliable_results.append({
                    "image_id": image_id,
                    "car_number": car_number,
                    "ground_truth_m": round(ground_truth, 3),
                    "bbox": bbox,
                    "reason": "Near horizon or invalid geometry"
                })

                continue

            error = abs(estimated - ground_truth)
            percentage_error = (error / ground_truth) * 100

            errors.append(error)
            percentage_errors.append(percentage_error)

            valid_results.append({
                "image_id": image_id,
                "car_number": car_number,
                "ground_truth_m": round(ground_truth, 3),
                "estimated_m": round(estimated, 3),
                "absolute_error_m": round(error, 3),
                "percentage_error": round(percentage_error, 2)
            })

    # Save valid estimates.
    if valid_results:
        with open(VALID_OUTPUT_CSV, "w", newline="") as file:

            writer = csv.DictWriter(
                file,
                fieldnames=valid_results[0].keys()
            )

            writer.writeheader()
            writer.writerows(valid_results)

    # Save unreliable estimates separately.
    if unreliable_results:
        with open(UNRELIABLE_OUTPUT_CSV, "w", newline="") as file:

            writer = csv.DictWriter(
                file,
                fieldnames=unreliable_results[0].keys()
            )

            writer.writeheader()
            writer.writerows(unreliable_results)

    # Calculate metrics.
    print("\n========== DISTANCE ESTIMATION EVALUATION ==========")

    print(
        f"Images processed: "
        f"{len(set(r['image_id'] for r in valid_results + unreliable_results))}"
    )

    print(f"Cars evaluated:   {len(valid_results)}")
    print(f"Unreliable estimates: {len(unreliable_results)}")

    if errors:

        errors = np.array(errors)
        percentage_errors = np.array(percentage_errors)

        mae = np.mean(errors)
        rmse = np.sqrt(np.mean(errors ** 2))
        mape = np.mean(percentage_errors)

        print("\n========== FILTERED METRICS ==========")

        print(f"MAE:  {mae:.2f} metres")
        print(f"RMSE: {rmse:.2f} metres")
        print(f"MAPE: {mape:.2f}%")

    else:
        print("\nNo reliable distance estimates available.")

    print("\n========== OUTPUT FILES ==========")

    print(f"Valid results:      {VALID_OUTPUT_CSV}")
    print(f"Unreliable results: {UNRELIABLE_OUTPUT_CSV}")


if __name__ == "__main__":
    main()