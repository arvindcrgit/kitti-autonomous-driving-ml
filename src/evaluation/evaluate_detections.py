from pathlib import Path
import csv

from ultralytics import YOLO


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "models" / "weights" / "best.pt"

IMAGE_DIR = ROOT / "data/processed/kitti_yolo/images/val"
LABEL_DIR = ROOT / "data/processed/kitti_yolo/labels/val"

IMAGE_NAME = "001796.png"

OUTPUT_DIR = ROOT / "reports" / "evaluation"


# --------------------------------------------------
# 2. CONFIGURATION
# --------------------------------------------------

CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.50


# --------------------------------------------------
# 3. LOAD GROUND-TRUTH BOXES
# --------------------------------------------------

def load_ground_truth(label_path, image_width, image_height):

    boxes = []

    with open(label_path, "r") as file:

        for line in file:

            values = line.strip().split()

            if not values:
                continue

            class_id, cx, cy, width, height = map(float, values)

            # Convert normalized YOLO coordinates to pixels
            x1 = (cx - width / 2) * image_width
            y1 = (cy - height / 2) * image_height
            x2 = (cx + width / 2) * image_width
            y2 = (cy + height / 2) * image_height

            boxes.append([x1, y1, x2, y2])

    return boxes


# --------------------------------------------------
# 4. CALCULATE IoU
# --------------------------------------------------

def calculate_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])

    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection_width = max(0, x2 - x1)
    intersection_height = max(0, y2 - y1)

    intersection = intersection_width * intersection_height

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

    union = area1 + area2 - intersection

    if union <= 0:
        return 0.0

    return intersection / union


# --------------------------------------------------
# 5. MATCH PREDICTIONS WITH GROUND TRUTH
# --------------------------------------------------

def match_boxes(predictions, ground_truth):

    matches = []

    for pred_index, pred in enumerate(predictions):

        for gt_index, gt in enumerate(ground_truth):

            iou = calculate_iou(pred, gt)

            matches.append((iou, pred_index, gt_index))

    # Process highest-IoU matches first
    matches.sort(reverse=True)

    matched_predictions = set()
    matched_ground_truth = set()

    tp = 0

    for iou, pred_index, gt_index in matches:

        if iou < IOU_THRESHOLD:
            break

        if pred_index in matched_predictions:
            continue

        if gt_index in matched_ground_truth:
            continue

        matched_predictions.add(pred_index)
        matched_ground_truth.add(gt_index)

        tp += 1

    fp = len(predictions) - tp
    fn = len(ground_truth) - tp

    return tp, fp, fn


# --------------------------------------------------
# 6. MAIN EVALUATION
# --------------------------------------------------

def main():

    model = YOLO(str(MODEL_PATH))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = OUTPUT_DIR / "validation_evaluation.csv"

    total_images = 0
    total_tp = 0
    total_fp = 0
    total_fn = 0

    print("\nStarting full validation evaluation...")
    print("Confidence threshold:", CONF_THRESHOLD)
    print("IoU threshold:", IOU_THRESHOLD)

    # Run inference on the complete validation folder
    results = model.predict(
        source=str(IMAGE_DIR),
        conf=CONF_THRESHOLD,
        imgsz=640,
        batch=8,
        device="cpu",
        stream=True,
        verbose=False,
        save=False
    )

    with open(csv_path, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "image",
            "ground_truth",
            "predictions",
            "TP",
            "FP",
            "FN"
        ])

        for result in results:

            image_name = Path(result.path).name

            label_path = LABEL_DIR / (Path(image_name).stem + ".txt")

            if not label_path.exists():
                raise FileNotFoundError(label_path)

            image_height, image_width = result.orig_shape

            predictions = (
                result.boxes.xyxy.cpu().tolist()
                if result.boxes is not None
                else []
            )

            ground_truth = load_ground_truth(
                label_path,
                image_width,
                image_height
            )

            tp, fp, fn = match_boxes(
                predictions,
                ground_truth
            )

            total_images += 1
            total_tp += tp
            total_fp += fp
            total_fn += fn

            writer.writerow([
                image_name,
                len(ground_truth),
                len(predictions),
                tp,
                fp,
                fn
            ])

            if total_images % 100 == 0:
                print(f"Processed {total_images} images...")

    # Calculate overall metrics
    precision = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp > 0 else 0
    )

    recall = (
        total_tp / (total_tp + total_fn)
        if total_tp + total_fn > 0 else 0
    )

    print("\n========== FULL VALIDATION RESULTS ==========")

    print(f"Images evaluated: {total_images}")
    print(f"True Positives:   {total_tp}")
    print(f"False Positives:  {total_fp}")
    print(f"False Negatives:  {total_fn}")

    print(f"\nPrecision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")

    print(f"\nResults saved to: {csv_path}")


if __name__ == "__main__":
    main()

    image_path = IMAGE_DIR / IMAGE_NAME
    label_path = LABEL_DIR / (Path(IMAGE_NAME).stem + ".txt")

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    if not label_path.exists():
        raise FileNotFoundError(label_path)

    # Load model
    model = YOLO(str(MODEL_PATH))

    # Run inference
    result = model.predict(
        source=str(image_path),
        conf=CONF_THRESHOLD,
        imgsz=640,
        verbose=False
    )[0]

    image_height, image_width = result.orig_shape

    # Predicted bounding boxes
    predictions = result.boxes.xyxy.cpu().tolist()

    # Ground-truth bounding boxes
    ground_truth = load_ground_truth(
        label_path,
        image_width,
        image_height
    )

    # Match boxes
    tp, fp, fn = match_boxes(predictions, ground_truth)

    precision = tp / (tp + fp) if tp + fp > 0 else 0
    recall = tp / (tp + fn) if tp + fn > 0 else 0

    # Display results
    print("\n========== DETECTION EVALUATION ==========")

    print(f"Image: {IMAGE_NAME}")
    print(f"Ground-truth cars: {len(ground_truth)}")
    print(f"Predicted cars: {len(predictions)}")

    print("\n========== RESULTS ==========")

    print(f"True Positives:  {tp}")
    print(f"False Positives: {fp}")
    print(f"False Negatives: {fn}")

    print(f"Precision: {precision:.3f}")
    print(f"Recall:    {recall:.3f}")

    # Save CSV
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = OUTPUT_DIR / "evaluation_results.csv"

    with open(csv_path, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "image",
            "ground_truth",
            "predictions",
            "TP",
            "FP",
            "FN",
            "precision",
            "recall"
        ])

        writer.writerow([
            IMAGE_NAME,
            len(ground_truth),
            len(predictions),
            tp,
            fp,
            fn,
            precision,
            recall
        ])

    print(f"\nResults saved to: {csv_path}")


if __name__ == "__main__":
    main()
