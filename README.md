# KITTI Autonomous Driving: Vehicle Detection & Distance Estimation

An end-to-end computer vision and machine learning project using the **KITTI Autonomous Driving Dataset**. The project combines deep-learning-based vehicle detection with camera-calibration-based geometric distance estimation.

The objective is to build a practical autonomous-driving perception pipeline while gaining hands-on experience with dataset preparation, neural network training, model evaluation, computer vision, Linux, Git, automated testing, and CI/CD.

---

## Project Overview

This project implements two main components:

1. **Vehicle Detection:** Fine-tuning a YOLO11n object detection model to detect cars in KITTI images.
2. **Distance Estimation:** Estimating the distance between the camera and detected vehicles using camera calibration and geometric projection.

The two components are integrated to estimate distances from YOLO-predicted bounding boxes.

## Visual Results

### 1. YOLO11n Vehicle Detection

Vehicle detection using the trained YOLO11n model on a KITTI validation image.

![YOLO Vehicle Detection](docs/images/yolo_detection.jpg)

### 2. Geometric Distance Estimation — Ground-Truth Bounding Boxes

Distance estimation using manually annotated ground-truth bounding boxes and KITTI camera calibration parameters.

![Ground Truth Distance Estimation](docs/images/ground_truth_distance.jpg)

### 3. Integrated YOLO Detection and Distance Estimation

Distance estimation using bounding boxes predicted by the trained YOLO11n model.

![YOLO-Based Distance Estimation](docs/images/yolo_distance.jpg)

---

## Project Objectives

- Understand and process the KITTI autonomous-driving dataset.
- Prepare an object detection dataset in YOLO format.
- Train and evaluate a neural network using PyTorch and Ultralytics.
- Measure object detection performance using precision, recall, and mAP.
- Implement geometric distance estimation using camera calibration.
- Compare distance estimates obtained from ground-truth and predicted bounding boxes.
- Develop automated tests using Pytest.
- Implement a GitHub Actions CI pipeline.
- Maintain a reproducible and well-documented Git-based development workflow.

---

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Deep learning framework |
| YOLO11n | Vehicle detection |
| Ultralytics | Model training and inference |
| OpenCV | Image processing and visualization |
| NumPy | Numerical computations |
| KITTI Dataset | Autonomous-driving dataset |
| Pytest | Automated testing |
| Git | Version control |
| GitHub | Source code hosting |
| GitHub Actions | Continuous Integration |
| Linux | Development environment |
| Google Colab | GPU-based model training |

---

## Dataset

The project uses the **KITTI Object Detection Dataset**.

The official training dataset contains:

| Dataset component | Count |
|---|---:|
| Training images | 7,481 |
| Training labels | 7,481 |
| Calibration files | 7,481 |
| Official test images | 7,518 |
| Total images | 14,999 |

The official test images do not include publicly available ground-truth labels in the downloaded object-detection package. Therefore, the supervised training and validation experiments use the official training portion.

### Dataset Split

The 7,481 labelled training images were divided into:

| Split | Images | Car instances |
|---|---:|---:|
| Training | 5,984 | 23,062 |
| Validation | 1,497 | 5,680 |
| Total | 7,481 | 28,742 |

The split uses an 80/20 ratio with random seed 42.

Only the `Car` class was selected for this project. Images without cars were retained as negative samples.

### YOLO Dataset Format

The KITTI annotations were converted into YOLO bounding-box format.

Each annotation contains:

```text
class_id x_center y_center width height
```

The coordinates are normalized relative to the image dimensions.

---

## Machine Learning: YOLO11n Training

A pretrained YOLO11n model was fine-tuned using the prepared KITTI dataset.

### Training Configuration

| Parameter | Value |
|---|---|
| Model | YOLO11n |
| Initial weights | yolo11n.pt |
| Epochs | 20 |
| Image size | 640 × 640 |
| Batch size | 16 |
| Optimizer steps per epoch | 374 |
| Total optimizer steps | 7,480 |
| Training images | 5,984 |
| Validation images | 1,497 |
| Hardware | NVIDIA Tesla T4 GPU |
| Random seed | 42 |

Training was performed using Google Colab with GPU acceleration.

### Training Results

The best model checkpoint (`best.pt`) achieved the following validation results:

| Metric | Result |
|---|---:|
| Precision | 92.6% |
| Recall | 85.4% |
| mAP@50 | 93.7% |
| mAP@50-95 | 72.1% |

### Understanding the Metrics

- **Precision:** How many predicted vehicles were actually correct.
- **Recall:** How many actual vehicles were successfully detected.
- **mAP@50:** Mean Average Precision at an Intersection over Union (IoU) threshold of 0.50.
- **mAP@50-95:** Average precision across IoU thresholds from 0.50 to 0.95.

The difference between mAP@50 and mAP@50-95 indicates how detection performance changes when stricter bounding-box localization accuracy is required.

---

## Vehicle Detection Evaluation

A separate evaluation script was implemented to compare YOLO predictions against ground-truth bounding boxes.

The evaluation uses IoU-based matching with a threshold of 0.50 and one-to-one matching between predicted and ground-truth boxes.

### Independent Evaluation Results

| Metric | Result |
|---|---:|
| Validation images evaluated | 1,497 |
| True Positives | 5,098 |
| False Positives | 738 |
| False Negatives | 582 |
| Precision | 87.35% |
| Recall | 89.75% |

These results come from the custom evaluation script using a fixed confidence threshold of 0.25.

The precision and recall values differ from the Ultralytics validation metrics because the evaluation procedures and confidence-selection methods are not identical.

---

## Geometric Distance Estimation

The second component estimates the distance to a vehicle using its bounding box and the camera calibration matrix.

Instead of using a neural network for depth prediction, this implementation uses geometric projection and an assumed camera height.

### Camera Calibration

KITTI provides camera calibration parameters that describe the camera's intrinsic properties.

The camera intrinsic matrix is represented as:

\[
K =
\begin{bmatrix}
f_x & 0 & c_x \\
0 & f_y & c_y \\
0 & 0 & 1
\end{bmatrix}
\]

Where:

- \(f_x, f_y\): Focal lengths.
- \(c_x, c_y\): Principal point coordinates.

### Distance Estimation Approach

The bottom-centre point of a vehicle bounding box is used as an approximation of its ground-contact point.

For a bounding-box coordinate:

\[
u = \frac{x_1+x_2}{2}
\]

\[
v = y_2
\]

The corresponding camera ray is calculated using:

\[
d = K^{-1}
\begin{bmatrix}
u\\
v\\
1
\end{bmatrix}
\]

Assuming a camera height of 1.65 metres and a level camera, the intersection with the road plane is calculated using:

\[
\lambda = \frac{1.65}{d_y}
\]

The 3D point is:

\[
P = \lambda d
\]

The estimated distance is:

\[
D = \|P\|
\]

A horizon-based filtering condition rejects detections too close to the horizon, where small pixel-coordinate errors can cause very large distance-estimation errors.

### Geometric Distance Evaluation

The initial evaluation used ground-truth bounding boxes from a 20-image sample set.

| Metric | Result |
|---|---:|
| Valid car estimates | 97 |
| Unreliable estimates | 1 |
| MAE | 3.25 m |
| RMSE | 5.22 m |
| MAPE | 17.46% |

The unreliable estimate was excluded using a 10-pixel horizon-margin heuristic.

---

## Integrated YOLO Detection and Distance Estimation

The next step combines both components.

Instead of using manually annotated bounding boxes, the trained YOLO11n model predicts vehicle bounding boxes. These predictions are passed to the geometric distance-estimation algorithm.

The pipeline is:

```text
KITTI Image
     |
     v
YOLO11n Vehicle Detection
     |
     v
Predicted Bounding Boxes
     |
     v
Camera Calibration
     |
     v
Ground-Plane Projection
     |
     v
Distance Estimation
     |
     v
Annotated Output Image
```

### Detection and Matching Results

The integrated system was evaluated on the 20-image sample set.

| Metric | Result |
|---|---:|
| Ground-truth cars | 98 |
| YOLO detections | 99 |
| True Positives | 88 |
| False Positives | 11 |
| False Negatives | 10 |
| Precision | 88.89% |
| Recall | 89.80% |

Detection matching uses an IoU threshold of 0.50.

### Distance Comparison

For a fair comparison, the distance errors below were calculated using the 88 matched cars for which both methods produced valid estimates.

| Distance estimation method | MAE | RMSE |
|---|---:|---:|
| Ground-truth bounding boxes | 3.28 m | 5.33 m |
| YOLO-predicted bounding boxes | 3.52 m | 6.01 m |

The YOLO-based bounding boxes produced a slightly higher distance-estimation error.

This illustrates how bounding-box localization errors can propagate into geometric distance estimation.

**Important:** The distance-estimation experiment uses a small sample set, not the complete validation dataset. Sixteen of the twenty sample images overlap with the model's training images, while four overlap with validation images. Consequently, these results should be treated as an initial integration experiment rather than evidence of generalization to unseen data.

---

## Repository Structure

```text
kitti-autonomous-driving-ml/
│
├── .github/
│   └── workflows/
│       └── tests.yml
│
├── configs/
│   └── data.yaml
│
├── data/
│   ├── README.md
│   ├── raw/
│   ├── processed/
│   └── samples/
│
├── docs/
│   └── images/
│       ├── yolo_detection.jpg
│       ├── ground_truth_distance.jpg
│       └── yolo_distance.jpg
│
├── models/
│   └── weights/
│       └── best.pt
│
├── notebooks/
│
├── reports/
│   ├── figures/
│   ├── predictions/
│   └── training/
│
├── src/
│   ├── data/
│   │   ├── prepare_official_kitti_yolo.py
│   │   ├── prepare_yolo_dataset.py
│   │   └── validate_dataset.py
│   │
│   ├── detection/
│   │   └── run_inference.py
│   │
│   ├── depth/
│   │   ├── calibration.py
│   │   ├── distance_estimation.py
│   │   ├── evaluate_distance.py
│   │   ├── visualize_distance.py
│   │   ├── yolo_distance.py
│   │   └── compare_distance_methods.py
│   │
│   └── evaluation/
│       └── evaluate_detections.py
│
├── tests/
│   ├── test_calibration.py
│   ├── test_distance_estimation.py
│   └── test_evaluation.py
│
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

Large datasets, trained model weights, and generated training artifacts are excluded from Git using `.gitignore`.

---

## Installation and Setup

### 1. Clone the Repository

```bash
git clone git@github.com:arvindcrgit/kitti-autonomous-driving-ml.git

cd kitti-autonomous-driving-ml
```

### 2. Create a Virtual Environment

```bash
python3 -m venv .venv

source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

### 4. Prepare the Dataset

Download the KITTI Object Detection dataset and extract the required training images, labels, and calibration files.

Run the dataset preparation script:

```bash
python -m src.data.prepare_official_kitti_yolo
```

The processed dataset is generated in:

```text
data/processed/kitti_yolo/
```

The dataset configuration is generated at:

```text
data/processed/kitti_yolo/data.yaml
```

**Note:** The dataset and trained model weights are not included in the Git repository. The model training was performed separately using Google Colab.

---

## Running the Project

### Vehicle Detection

```bash
python -m src.detection.run_inference
```

### Custom Detection Evaluation

```bash
python -m src.evaluation.evaluate_detections
```

### Ground-Truth Bounding-Box Distance Estimation

```bash
python -m src.depth.evaluate_distance
```

### Ground-Truth Distance Visualization

```bash
python -m src.depth.visualize_distance
```

### YOLO-Based Distance Estimation

```bash
python -m src.depth.yolo_distance
```

### Compare Distance Estimation Methods

```bash
python -m src.depth.compare_distance_methods
```

These scripts require their corresponding datasets, calibration files, and trained model weights to be available in the expected project directories.

---

## Automated Testing

Pytest is used to validate important parts of the implementation.

The current automated tests cover:

- Camera calibration matrix loading.
- Invalid and singular calibration matrices.
- Pixel-to-ray projection.
- Valid distance estimation.
- Horizon-related filtering.
- Bounding-box IoU calculation.
- Detection matching.

Run the tests locally:

```bash
python -m pytest -v
```

### Test Results

**10 automated tests passed.**

---

## Continuous Integration — GitHub Actions

A GitHub Actions workflow automatically runs the automated tests when code is pushed to the `main` branch or a pull request targets `main`.

Workflow location:

```text
.github/workflows/tests.yml
```

The CI pipeline performs the following steps:

1. Checks out the repository.
2. Sets up Python 3.14.
3. Installs project dependencies.
4. Executes the Pytest test suite.

The workflow has been successfully executed on GitHub Actions.

---

## Key Learnings

Through this project, I gained practical experience in:

- Working with a real-world autonomous-driving dataset.
- Preparing and converting annotations into YOLO format.
- Training and fine-tuning a pretrained neural network.
- Understanding epochs, batches, optimizer steps, and model evaluation.
- Evaluating object detection using IoU, precision, recall, and mAP.
- Working with camera calibration matrices.
- Implementing geometric projection for distance estimation.
- Integrating deep-learning predictions with classical computer vision.
- Analysing how bounding-box errors affect downstream estimation.
- Writing automated tests using Pytest.
- Managing development using Git and GitHub.
- Implementing a CI workflow using GitHub Actions.

---

## Limitations and Future Improvements

The current implementation is a learning and experimentation project, not a production-ready autonomous-driving system.

Potential improvements include:

- Evaluate distance estimation on a larger independent test dataset.
- Separate training and evaluation samples to avoid data leakage.
- Improve camera-pose and road-plane estimation instead of assuming a fixed level camera.
- Investigate more robust ground-contact point estimation.
- Explore monocular depth-estimation neural networks.
- Evaluate performance under different lighting and weather conditions.
- Add object tracking across consecutive video frames.
- Explore real-time deployment on embedded automotive hardware.
- Extend automated tests and add dataset-validation checks to CI.

---

## Project Status

**Core implementation completed:**

- KITTI dataset preparation.
- YOLO11n training and validation.
- Vehicle detection evaluation.
- Geometric distance estimation.
- YOLO-based distance estimation.
- Comparison of ground-truth and predicted bounding-box methods.
- Automated testing.
- GitHub Actions CI.
- Project documentation and visual results.

Further improvements and experiments are planned.

---

## Author

**Arvind Chinni Ravi**

GitHub: [arvindcrgit](https://github.com/arvindcrgit)

Project Repository: [KITTI Autonomous Driving ML](https://github.com/arvindcrgit/kitti-autonomous-driving-ml)