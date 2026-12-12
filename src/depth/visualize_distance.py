from pathlib import Path
import csv
import cv2


ROOT = Path(__file__).resolve().parents[2]

IMAGE_DIR = ROOT / "data/samples/images"
LABEL_DIR = ROOT / "data/samples/labels"

RESULTS_DIR = ROOT / "reports/depth_estimation"

VALID_CSV = RESULTS_DIR / "distance_results.csv"
UNRELIABLE_CSV = RESULTS_DIR / "unreliable_detections.csv"

OUTPUT_DIR = ROOT / "reports/figures/depth_estimation"


def load_csv(path):
    """Load evaluation results from a CSV file."""

    if not path.exists():
        return []

    with open(path, "r", newline="") as file:
        return list(csv.DictReader(file))


def find_image(image_id):
    """Find an image using its filename stem."""

    for extension in (".png", ".jpg", ".jpeg"):
        path = IMAGE_DIR / f"{image_id}{extension}"

        if path.exists():
            return path

    return None


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    valid_results = load_csv(VALID_CSV)
    unreliable_results = load_csv(UNRELIABLE_CSV)

    # Index results by image ID and car number.
    valid_lookup = {
        (row["image_id"], int(row["car_number"])): row
        for row in valid_results
    }

    unreliable_lookup = {
        (row["image_id"], int(row["car_number"])): row
        for row in unreliable_results
    }

    label_files = sorted(LABEL_DIR.glob("*.txt"))

    images_saved = 0

    for label_path in label_files:

        image_id = label_path.stem
        image_path = find_image(image_id)

        if image_path is None:
            print(f"Skipping {image_id}: image not found")
            continue

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Skipping {image_id}: unable to read image")
            continue

        with open(label_path, "r") as file:

            car_number = 0

            for line in file:

                fields = line.split()

                if not fields or fields[0] != "Car":
                    continue

                car_number += 1

                x1, y1, x2, y2 = map(float, fields[1:5])

                bbox = (
                    int(round(x1)),
                    int(round(y1)),
                    int(round(x2)),
                    int(round(y2))
                )

                key = (image_id, car_number)

                if key in valid_lookup:

                    result = valid_lookup[key]

                    gt = float(result["ground_truth_m"])
                    estimated = float(result["estimated_m"])
                    error = float(result["absolute_error_m"])

                    color = (0, 255, 0)

                    text = (
                        f"GT:{gt:.1f}m "
                        f"EST:{estimated:.1f}m "
                        f"ERR:{error:.1f}m"
                    )

                elif key in unreliable_lookup:

                    result = unreliable_lookup[key]

                    gt = float(result["ground_truth_m"])

                    color = (0, 0, 255)

                    text = f"GT:{gt:.1f}m UNRELIABLE"

                else:
                    continue

                cv2.rectangle(
                    image,
                    (bbox[0], bbox[1]),
                    (bbox[2], bbox[3]),
                    color,
                    2
                )

                text_y = max(bbox[1] - 8, 15)

                cv2.putText(
                    image,
                    text,
                    (bbox[0], text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    1,
                    cv2.LINE_AA
                )

        output_path = OUTPUT_DIR / f"{image_id}_distance.jpg"

        cv2.imwrite(str(output_path), image)

        images_saved += 1

        print(f"Saved: {output_path.name}")

    print("\n========== VISUALISATION COMPLETE ==========")
    print(f"Images saved: {images_saved}")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()