from pathlib import Path
from ultralytics import YOLO

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "weights" / "best.pt"

IMAGE_PATH = PROJECT_ROOT / "data" / "processed" / "kitti_yolo" / "images" / "val" / "001796.png"

OUTPUT_DIR = PROJECT_ROOT / "reports" / "predictions"


def main():

    # Check that the model exists
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not IMAGE_PATH.exists():
        raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

    # Load trained YOLO model
    model = YOLO(str(MODEL_PATH))

    print("Model loaded successfully!")
    print("Running car detection...")

    # Run inference
    results = model.predict(
        source=str(IMAGE_PATH),
        conf=0.25,
        imgsz=640,
        save=True,
        project=str(OUTPUT_DIR),
        name="kitti_inference",
        exist_ok=True
    )

    # Display detection information
    for result in results:

        boxes = result.boxes

        print(f"\nImage: {result.path}")
        print(f"Detected cars: {len(boxes)}")

        for i, box in enumerate(boxes):

            confidence = float(box.conf[0])
            coordinates = box.xyxy[0].tolist()

            print(
                f"Car {i + 1}: "
                f"Confidence={confidence:.3f}, "
                f"Bounding Box={coordinates}"
            )

    print("\nInference completed!")
    print(f"Results saved in: {OUTPUT_DIR / 'kitti_inference'}")


if __name__ == "__main__":
    main()