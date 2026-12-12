# KITTI Autonomous Driving ML

An end-to-end computer vision and machine learning project for autonomous driving applications using the **KITTI Object Detection Dataset**.

The project combines deep-learning-based vehicle detection with geometric distance estimation to explore how perception systems can identify vehicles and estimate their distance from a monocular camera.

## Project Objectives

- Prepare and validate the KITTI dataset for machine learning.
- Train a YOLO11n object detection model using PyTorch.
- Evaluate vehicle detection performance using precision, recall and mAP.
- Implement monocular distance estimation using camera calibration and geometric projection.
- Integrate YOLO-predicted bounding boxes with geometric distance estimation.
- Compare distance estimates obtained from ground-truth and predicted bounding boxes.
- Develop automated software tests and a continuous integration pipeline.

## System Architecture

```text
              KITTI Dataset
                    |
                    v
           Dataset Preparation
                    |
                    v
           YOLO Format Conversion
                    |
                    v
          YOLO11n Model Training
                    |
                    v
             Object Detection
                    |
                    v
          Predicted Bounding Boxes
                    |
                    v
          Camera Calibration Matrix
                    |
                    v
          Geometric Distance Estimation
                    |
                    v
          Evaluation and Comparison
                    |
                    v
             Results and Reports
```

## Technologies

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Deep learning framework |
| YOLO11n | Vehicle object detection |
| Ultralytics | Model training and inference |
| OpenCV | Computer vision |
| NumPy | Numerical computations |
| Pandas | Data analysis |
| Git and GitHub | Version control |
| Linux | Development environment |
| Google Colab | GPU-based model training |
| pytest | Automated testing |
| GitHub Actions | Continuous Integration (CI) |

## Dataset

The project uses the **KITTI Object Detection Dataset**.

The official training dataset contains:

- 7,481 images
- 7,481 corresponding annotation files
- 7,481 camera calibration files

The dataset was converted into YOLO format, extracting the `Car` class for object detection.

### Dataset Split

| Dataset | Images |
|---|---:|
| Training | 5,984 |
| Validation | 1,497 |
| Total | 7,481 |

The training and validation split was generated using a fixed random seed.

The official KITTI test images do not include publicly available ground-truth labels in this dataset package, so they are not used for supervised validation.

**Note:** The original KITTI dataset and processed images are not stored in this Git repository.

## Model Training

A pretrained **YOLO11n** model was fine-tuned on the KITTI vehicle dataset.

### Training Configuration

| Parameter | Value |
|---|---|
| Model | YOLO11n |
| Epochs | 20 |
| Image size | 640 × 640 |
| Batch size | 16 |
| Training images | 5,984 |
| Validation images | 1,497 |
| Training hardware | Google Colab NVIDIA Tesla T4 |
| Random seed | 42 |

### Validation Results

The trained model achieved the following results on the validation dataset:

| Metric | Result |
|---|---:|
| Precision | 92.6% |
| Recall | 85.4% |
| mAP@50 | 93.7% |
| mAP@50-95 | 72.1% |

These metrics describe the model's object detection performance on the validation dataset.

## Vehicle Distance Estimation

A geometric distance-estimation method was implemented using the camera intrinsic calibration matrix.

Instead of predicting depth using a neural network, this approach uses the camera geometry and the bottom-centre point of a vehicle's bounding box.

The method assumes:

- A known camera intrinsic matrix.
- A camera height of 1.65 metres.
- A level camera.
- A flat road plane.

The pixel coordinate is converted into a camera ray using the inverse camera intrinsic matrix.

The ray is then intersected with the assumed road plane to estimate the vehicle's distance.

### Ground-Truth Bounding Box Results

The geometric method was evaluated using a small KITTI sample dataset.

| Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 3.25 m |
| Root Mean Squared Error (RMSE) | 5.22 m |
| Mean Absolute Percentage Error (MAPE) | 17.46% |
| Valid estimates | 97 |
| Rejected unreliable estimates | 1 |

A horizon-based filtering condition was introduced to reject unreliable estimates for bounding boxes too close to the camera horizon.

## YOLO + Geometric Distance Integration

The next stage integrated the trained YOLO11n detector with the geometric distance-estimation algorithm.

The pipeline:

1. Detects vehicles using YOLO11n.
2. Extracts predicted bounding boxes.
3. Identifies the bottom-centre pixel coordinate of each box.
4. Uses camera calibration to calculate the corresponding camera ray.
5. Estimates vehicle distance using road-plane intersection.
6. Saves the results and generates annotated images.

### Detection Matching Results

On the 20-image sample experiment:

| Metric | Result |
|---|---:|
| Ground-truth vehicles | 98 |
| YOLO detections | 99 |
| True positives | 88 |
| False positives | 11 |
| False negatives | 10 |
| Precision | 88.89% |
| Recall | 89.80% |

### Distance Comparison

For 88 matched vehicles with valid estimates from both methods:

| Bounding Box Source | MAE | RMSE |
|---|---:|---:|
| Ground-truth bounding boxes | 3.28 m | 5.33 m |
| YOLO-predicted bounding boxes | 3.52 m | 6.01 m |

The comparison shows how errors in predicted bounding boxes can influence downstream geometric distance estimation.

**Evaluation limitation:** This is a small sample experiment, not a fully independent test. Some sample images overlap with the model's training dataset. The distance-estimation results should therefore be interpreted as an initial engineering evaluation rather than evidence of generalisation to unseen driving scenes.

## Automated Testing and CI

Automated tests were implemented using `pytest`.

The current test suite contains 10 tests covering:

- Camera calibration matrix loading.
- Invalid calibration matrix handling.
- Pixel-to-ray conversion.
- Valid distance estimation.
- Horizon-based filtering.
- Bounding-box Intersection over Union (IoU).
- Bounding-box overlap conditions.

### GitHub Actions

A GitHub Actions workflow automatically executes the tests when code is pushed to the `main` branch or when a pull request targets `main`.

The CI pipeline:

1. Checks out the repository.
2. Sets up Python.
3. Installs project dependencies.
4. Executes the automated test suite.
5. Reports the test results.

**Current status: CI workflow successfully executed and all 10 tests passed.**

## Project Structure

```text
kitti-autonomous-driving-ml/
│
├── .github/
│   └── workflows/
│       └── tests.yml
│
├── configs/
│
├── data/
│   └── README.md
│
├── docs/
│
├── models/
│   └── weights/
│
├── notebooks/
│
├── reports/
│   ├── depth_estimation/
│   ├── evaluation/
│   ├── figures/
│   └── predictions/
│
├── src/
│   ├── data/
│   │   ├── prepare_official_kitti_yolo.py
│   │   ├── prepare_yolo_dataset.py
│   │   └── validate_dataset.py
│   │
│   ├── depth/
│   │   ├── calibration.py
│   │   ├── distance_estimation.py
│   │   ├── evaluate_distance.py
│   │   ├── visualize_distance.py
│   │   ├── yolo_distance.py
│   │   └── compare_distance_methods.py
│   │
│   ├── detection/
│   │   └── run_inference.py
│   │
│   └── evaluation/
│       └── evaluate_detections.py
│
├── tests/
│   ├── test_calibration.py
│   ├── test_distance_estimation.py
│   └── test_evaluation.py
│
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## Installation

Clone the repository:

```bash
git clone git@github.com:arvindcrgit/kitti-autonomous-driving-ml.git

cd kitti-autonomous-driving-ml
```

Create a Python virtual environment:

```bash
python3 -m venv .venv

source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Download the KITTI dataset separately and prepare it using the scripts in `src/data/`.

The trained model weights are not included in the repository. Place your trained `best.pt` file at:

```text
models/weights/best.pt
```

## Running the Project

Run automated tests:

```bash
python -m pytest -v
```

Run object detection inference:

```bash
python -m src.detection.run_inference
```

Run geometric distance estimation:

```bash
python -m src.depth.evaluate_distance
```

Run YOLO-based distance estimation:

```bash
python -m src.depth.yolo_distance
```

Compare both distance-estimation methods:

```bash
python -m src.depth.compare_distance_methods
```

## Key Learnings

Through this project, I gained practical experience in:

- Preparing real-world autonomous driving datasets.
- Training and evaluating neural networks using PyTorch and YOLO.
- Understanding precision, recall, IoU and mean Average Precision.
- Working with camera calibration and intrinsic matrices.
- Implementing geometric distance estimation.
- Integrating deep learning with traditional computer vision.
- Developing modular Python applications.
- Managing projects using Linux, Git and GitHub.
- Writing automated tests and implementing CI with GitHub Actions.

## Project Status

**Core implementation completed.**

The project includes dataset preparation, YOLO11n training and evaluation, geometric distance estimation, detection-distance integration, automated tests and a working GitHub Actions CI pipeline.

Further improvements may include larger independent distance-evaluation datasets, improved camera and road-plane modelling, and additional robustness testing.