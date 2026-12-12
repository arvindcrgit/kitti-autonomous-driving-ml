from pathlib import Path
import random
import shutil
import struct


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

IMAGE_DIR = (
    PROJECT_ROOT
    / "data/raw/kitti/data_object_image_2/training/image_2"
)

LABEL_DIR = PROJECT_ROOT / "data/raw/kitti/training/label_2"

OUTPUT_DIR = PROJECT_ROOT / "data/processed/kitti_yolo"

# Dataset configuration
TRAIN_RATIO = 0.80
RANDOM_SEED = 42
TARGET_CLASS = "Car"


def get_png_dimensions(image_path):
    """Read image width and height from the PNG header."""

    with open(image_path, "rb") as image_file:
        header = image_file.read(24)

    if len(header) < 24 or header[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Invalid PNG image: {image_path}")

    width, height = struct.unpack(">II", header[16:24])

    return width, height


def convert_kitti_annotation(label_path, width, height):
    """
    Convert KITTI Car bounding boxes to YOLO format.

    KITTI bbox:
        left, top, right, bottom

    YOLO:
        class_id, x_center, y_center, box_width, box_height
    """

    yolo_annotations = []

    with open(label_path, "r", encoding="utf-8") as file:

        for line in file:

            fields = line.strip().split()

            if len(fields) < 8:
                continue

            object_class = fields[0]

            if object_class != TARGET_CLASS:
                continue

            left, top, right, bottom = map(float, fields[4:8])

            # Clip coordinates to image boundaries
            left = max(0.0, min(left, width))
            right = max(0.0, min(right, width))
            top = max(0.0, min(top, height))
            bottom = max(0.0, min(bottom, height))

            box_width = right - left
            box_height = bottom - top

            if box_width <= 0 or box_height <= 0:
                continue

            x_center = (left + right) / 2.0
            y_center = (top + bottom) / 2.0

            # Normalize coordinates between 0 and 1
            x_center /= width
            y_center /= height
            box_width /= width
            box_height /= height

            yolo_annotations.append(
                f"0 {x_center:.6f} {y_center:.6f} "
                f"{box_width:.6f} {box_height:.6f}"
            )

    return yolo_annotations


def main():

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(f"Images not found: {IMAGE_DIR}")

    if not LABEL_DIR.exists():
        raise FileNotFoundError(f"Labels not found: {LABEL_DIR}")

    image_files = sorted(IMAGE_DIR.glob("*.png"))

    if not image_files:
        raise RuntimeError("No PNG images found.")

    # Ensure every image has a corresponding annotation file
    for image_path in image_files:

        label_path = LABEL_DIR / f"{image_path.stem}.txt"

        if not label_path.exists():
            raise FileNotFoundError(
                f"Missing annotation for {image_path.name}"
            )

    # Rebuild only this generated dataset directory
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)

    # Reproducible train/validation split
    random_generator = random.Random(RANDOM_SEED)

    shuffled_images = image_files.copy()
    random_generator.shuffle(shuffled_images)

    train_count = int(len(shuffled_images) * TRAIN_RATIO)

    train_images = shuffled_images[:train_count]
    val_images = shuffled_images[train_count:]

    # Create YOLO directory structure
    for split in ["train", "val"]:

        (OUTPUT_DIR / "images" / split).mkdir(
            parents=True, exist_ok=True
        )

        (OUTPUT_DIR / "labels" / split).mkdir(
            parents=True, exist_ok=True
        )

    total_car_boxes = 0
    negative_images = 0

    def process_split(images, split):

        nonlocal total_car_boxes, negative_images

        split_boxes = 0
        split_negatives = 0

        for image_path in images:

            label_path = LABEL_DIR / f"{image_path.stem}.txt"

            width, height = get_png_dimensions(image_path)

            annotations = convert_kitti_annotation(
                label_path, width, height
            )

            # Copy original image
            destination_image = (
                OUTPUT_DIR / "images" / split / image_path.name
            )

            shutil.copy2(image_path, destination_image)

            # Write YOLO annotation, including empty files
            destination_label = (
                OUTPUT_DIR / "labels" / split
                / f"{image_path.stem}.txt"
            )

            destination_label.write_text(
                "\n".join(annotations),
                encoding="utf-8"
            )

            split_boxes += len(annotations)

            if not annotations:
                split_negatives += 1

        total_car_boxes += split_boxes
        negative_images += split_negatives

        return split_boxes, split_negatives

    train_boxes, train_negatives = process_split(
        train_images, "train"
    )

    val_boxes, val_negatives = process_split(
        val_images, "val"
    )

    # Create YOLO configuration
    data_yaml = f"""path: {OUTPUT_DIR.resolve()}
train: images/train
val: images/val

nc: 1
names:
  0: Car
"""

    (OUTPUT_DIR / "data.yaml").write_text(
        data_yaml,
        encoding="utf-8"
    )

    print("\n========== KITTI YOLO DATASET ==========")

    print(f"Total images:       {len(image_files)}")
    print(f"Training images:    {len(train_images)}")
    print(f"Validation images:  {len(val_images)}")

    print(f"\nTraining Car boxes:   {train_boxes}")
    print(f"Validation Car boxes: {val_boxes}")

    print(f"\nTraining negatives:   {train_negatives}")
    print(f"Validation negatives: {val_negatives}")

    print(f"\nTotal Car boxes: {total_car_boxes}")
    print(f"Total negative images: {negative_images}")

    print(f"\nOutput directory: {OUTPUT_DIR}")
    print("========================================")


if __name__ == "__main__":
    main()