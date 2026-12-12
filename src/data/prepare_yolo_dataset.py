from pathlib import Path
import random
import shutil

import cv2


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

IMAGE_DIR = PROJECT_ROOT / "data/samples/images"
LABEL_DIR = PROJECT_ROOT / "data/samples/labels"

OUTPUT_DIR = PROJECT_ROOT / "data/processed/yolo"

TRAIN_RATIO = 0.8
RANDOM_SEED = 42

CLASS_MAP = {
    "Car": 0
}


# --------------------------------------------------
# KITTI TO YOLO ANNOTATION CONVERSION
# --------------------------------------------------

def convert_annotation(label_path, image_width, image_height):

    yolo_annotations = []

    for line_number, line in enumerate(
        label_path.read_text().splitlines(), start=1
    ):

        if not line.strip():
            continue

        parts = line.split()

        if len(parts) != 6:
            raise ValueError(
                f"{label_path.name}, line {line_number}: "
                f"Expected 6 fields, got {len(parts)}"
            )

        class_name = parts[0]

        # Ignore classes other than Car
        if class_name not in CLASS_MAP:
            continue

        try:
            xmin, ymin, xmax, ymax = map(float, parts[1:5])
        except ValueError:
            raise ValueError(
                f"{label_path.name}, line {line_number}: "
                "Invalid bounding-box coordinates"
            )

        # Validate bounding box
        if not (
            0 <= xmin < xmax <= image_width
            and 0 <= ymin < ymax <= image_height
        ):
            raise ValueError(
                f"{label_path.name}, line {line_number}: "
                "Invalid bounding-box coordinates"
            )

        # Normalize coordinates
        x_center = ((xmin + xmax) / 2) / image_width
        y_center = ((ymin + ymax) / 2) / image_height

        box_width = (xmax - xmin) / image_width
        box_height = (ymax - ymin) / image_height

        class_id = CLASS_MAP[class_name]

        yolo_annotations.append(
            f"{class_id} "
            f"{x_center:.6f} "
            f"{y_center:.6f} "
            f"{box_width:.6f} "
            f"{box_height:.6f}"
        )

    return yolo_annotations


# --------------------------------------------------
# MAIN DATASET PREPARATION
# --------------------------------------------------

def main():

    random.seed(RANDOM_SEED)

    image_files = sorted(IMAGE_DIR.glob("*.png"))

    if not image_files:
        raise RuntimeError(
            f"No PNG images found in {IMAGE_DIR}"
        )

    samples = []

    positive_images = 0
    negative_images = 0

    # Process images and annotations
    for image_path in image_files:

        frame_id = image_path.stem

        label_path = LABEL_DIR / f"{frame_id}.txt"

        if not label_path.exists():
            raise FileNotFoundError(
                f"Missing label file: {label_path}"
            )

        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError(
                f"Cannot read image: {image_path}"
            )

        height, width = image.shape[:2]

        annotations = convert_annotation(
            label_path,
            width,
            height
        )

        # Support negative images
        if annotations:
            positive_images += 1
        else:
            negative_images += 1
            print(
                f"INFO: No Car annotations in {label_path.name}"
            )

        samples.append(
            (image_path, annotations)
        )

    # --------------------------------------------------
    # TRAIN / VALIDATION SPLIT
    # --------------------------------------------------

    random.shuffle(samples)

    split_index = int(len(samples) * TRAIN_RATIO)

    splits = {
        "train": samples[:split_index],
        "val": samples[split_index:]
    }

    # --------------------------------------------------
    # CREATE OUTPUT DIRECTORIES
    # --------------------------------------------------

    for split in splits:

        image_output = OUTPUT_DIR / "images" / split
        label_output = OUTPUT_DIR / "labels" / split

        image_output.mkdir(
            parents=True,
            exist_ok=True
        )

        label_output.mkdir(
            parents=True,
            exist_ok=True
        )

    # --------------------------------------------------
    # COPY IMAGES AND WRITE YOLO LABELS
    # --------------------------------------------------

    for split, split_samples in splits.items():

        for image_path, annotations in split_samples:

            # Copy image
            destination_image = (
                OUTPUT_DIR / "images" / split / image_path.name
            )

            shutil.copy2(
                image_path,
                destination_image
            )

            # Create YOLO label file
            output_label = (
                OUTPUT_DIR
                / "labels"
                / split
                / f"{image_path.stem}.txt"
            )

            # Empty files are valid for negative images
            output_label.write_text(
                "\n".join(annotations) +
                ("\n" if annotations else "")
            )

    # --------------------------------------------------
    # GENERATE YOLO DATA CONFIGURATION
    # --------------------------------------------------

    yaml_content = f"""path: {OUTPUT_DIR.resolve()}
train: images/train
val: images/val

nc: 1
names:
  0: Car
"""

    (OUTPUT_DIR / "data.yaml").write_text(
        yaml_content
    )

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    print("\n========== YOLO DATASET PREPARATION ==========")

    print(f"Total images: {len(samples)}")
    print(f"Positive images: {positive_images}")
    print(f"Negative images: {negative_images}")

    print(f"Training images: {len(splits['train'])}")
    print(f"Validation images: {len(splits['val'])}")

    print("Class mapping: Car -> 0")

    print(f"\nOutput directory: {OUTPUT_DIR}")

    print("\nDataset preparation successful!")


if __name__ == "__main__":
    main()