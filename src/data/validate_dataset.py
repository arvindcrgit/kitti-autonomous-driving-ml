from pathlib import Path
import cv2


PROJECT_ROOT = Path(__file__).resolve().parents[2]

IMAGE_DIR = PROJECT_ROOT / "data/samples/images"
LABEL_DIR = PROJECT_ROOT / "data/samples/labels"
CALIB_DIR = PROJECT_ROOT / "data/samples/calib"


def validate_dataset():

    image_files = sorted(IMAGE_DIR.glob("*.png"))

    valid_images = 0
    valid_labels = 0
    valid_calibrations = 0

    errors = []

    for image_path in image_files:

        frame_id = image_path.stem

        label_path = LABEL_DIR / f"{frame_id}.txt"
        calib_path = CALIB_DIR / f"{frame_id}.txt"

        # Check image
        image = cv2.imread(str(image_path))

        if image is None:
            errors.append(f"Invalid image: {image_path.name}")
            continue

        valid_images += 1

        height, width = image.shape[:2]

        # Check label
        if not label_path.exists():
            errors.append(f"Missing label: {frame_id}")
        else:
            label_valid = True

            for line_number, line in enumerate(
                label_path.read_text().splitlines(), start=1
            ):

                if not line.strip():
                    continue

                parts = line.split()

                if len(parts) != 6:
                    errors.append(
                        f"{frame_id}: invalid label format at line {line_number}"
                    )
                    label_valid = False
                    continue

                try:
                    xmin, ymin, xmax, ymax, distance = map(
                        float, parts[1:]
                    )
                except ValueError:
                    errors.append(
                        f"{frame_id}: non-numeric annotation at line {line_number}"
                    )
                    label_valid = False
                    continue

                if not (
                    0 <= xmin < xmax <= width
                    and 0 <= ymin < ymax <= height
                    and distance > 0
                ):
                    errors.append(
                        f"{frame_id}: invalid bounding box or distance "
                        f"at line {line_number}"
                    )
                    label_valid = False

            if label_valid:
                valid_labels += 1

        # Check calibration
        if not calib_path.exists():
            errors.append(f"Missing calibration: {frame_id}")
        else:
            valid_calibrations += 1

    print("\n========== KITTI DATASET VALIDATION ==========")
    print(f"Total images: {len(image_files)}")
    print(f"Valid images: {valid_images}")
    print(f"Valid label files: {valid_labels}")
    print(f"Valid calibration files: {valid_calibrations}")
    print(f"Errors found: {len(errors)}")

    if errors:
        print("\n========== ERRORS ==========")

        for error in errors:
            print(error)

    else:
        print("\nDataset validation successful!")


if __name__ == "__main__":
    validate_dataset()