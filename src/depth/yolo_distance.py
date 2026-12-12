from pathlib import Path
import csv
import cv2

from ultralytics import YOLO

from src.depth.calibration import load_camera_matrix
from src.depth.distance_estimation import estimate_distance_from_bbox


ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "models/weights/best.pt"

IMAGE_DIR = ROOT / "data/samples/images"
CALIB_DIR = ROOT / "data/samples/calib"

OUTPUT_DIR = ROOT / "reports/depth_estimation"
FIGURE_DIR = ROOT / "reports/figures/yolo_distance"

VALID_CSV = OUTPUT_DIR / "yolo_distance_results.csv"
UNRELIABLE_CSV = OUTPUT_DIR / "yolo_unreliable_results.csv"

CONF_THRESHOLD = 0.25
IMAGE_SIZE = 640


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    # Load trained YOLO model.
    print("Loading YOLO11n model...")
    model = YOLO(str(MODEL_PATH))

    valid_results = []
    unreliable_results = []

    image_files = sorted(
        p for p in IMAGE_DIR.iterdir()
        if p.suffix.lower() in [".png", ".jpg", ".jpeg"]
    )

    print(f"Images found: {len(image_files)}")

    for image_path in image_files:

        image_id = image_path.stem

        calibration_path = CALIB_DIR / f"{image_id}.txt"

        if not calibration_path.exists():
            print(f"Skipping {image_id}: calibration missing")
            continue

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Skipping {image_id}: image could not be read")
            continue

        camera_matrix = load_camera_matrix(calibration_path)

        # Run YOLO inference.
        prediction = model.predict(
            source=image,
            conf=CONF_THRESHOLD,
            imgsz=IMAGE_SIZE,
            classes=[0],
            device="cpu",
            verbose=False
        )[0]

        detection_number = 0

        for box in prediction.boxes:

            detection_number += 1

            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            confidence = float(box.conf[0].cpu())

            bbox = [float(x1), float(y1), float(x2), float(y2)]

            estimated_distance = estimate_distance_from_bbox(
                bbox,
                camera_matrix
            )

            if estimated_distance is None:

                unreliable_results.append({
                    "image_id": image_id,
                    "detection_number": detection_number,
                    "confidence": round(confidence, 4),
                    "x1": round(float(x1), 2),
                    "y1": round(float(y1), 2),
                    "x2": round(float(x2), 2),
                    "y2": round(float(y2), 2),
                    "reason": "Near horizon or invalid geometry"
                })

                color = (0, 0, 255)
                text = f"Car: {confidence:.2f} UNRELIABLE"

            else:

                valid_results.append({
                    "image_id": image_id,
                    "detection_number": detection_number,
                    "confidence": round(confidence, 4),
                    "x1": round(float(x1), 2),
                    "y1": round(float(y1), 2),
                    "x2": round(float(x2), 2),
                    "y2": round(float(y2), 2),
                    "estimated_distance_m": round(
                        estimated_distance, 3
                    )
                })

                color = (0, 255, 0)
                text = (
                    f"Car: {confidence:.2f} "
                    f"Distance: {estimated_distance:.1f}m"
                )

            # Draw predicted bounding box.
            cv2.rectangle(
                image,
                (int(x1), int(y1)),
                (int(x2), int(y2)),
                color,
                2
            )

            # Draw confidence and distance.
            text_y = max(int(y1) - 8, 15)

            cv2.putText(
                image,
                text,
                (int(x1), text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA
            )

        output_image = FIGURE_DIR / f"{image_id}_yolo_distance.jpg"

        cv2.imwrite(str(output_image), image)

        print(
            f"{image_id}: "
            f"{detection_number} cars detected"
        )

    # Save reliable detections.
    if valid_results:

        with open(VALID_CSV, "w", newline="") as file:

            writer = csv.DictWriter(
                file,
                fieldnames=valid_results[0].keys()
            )

            writer.writeheader()
            writer.writerows(valid_results)

    # Save unreliable detections.
    if unreliable_results:

        with open(UNRELIABLE_CSV, "w", newline="") as file:

            writer = csv.DictWriter(
                file,
                fieldnames=unreliable_results[0].keys()
            )

            writer.writeheader()
            writer.writerows(unreliable_results)

    print("\n========== YOLO DISTANCE ESTIMATION ==========")

    print(f"Images processed: {len(image_files)}")
    print(f"Reliable detections: {len(valid_results)}")
    print(f"Unreliable detections: {len(unreliable_results)}")

    print("\n========== OUTPUT FILES ==========")

    print(f"Valid results: {VALID_CSV}")
    print(f"Unreliable results: {UNRELIABLE_CSV}")
    print(f"Visualisations: {FIGURE_DIR}")


if __name__ == "__main__":
    main()