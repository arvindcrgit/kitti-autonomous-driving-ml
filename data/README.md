
# KITTI Dataset

This project uses a selected subset of the KITTI Object Detection dataset.

## Dataset Structure

- samples/images: Development images
- samples/labels: KITTI annotations
- samples/calib: Camera calibration files
- raw: Full original dataset
- processed: Prepared training data

## Annotation Format

Each annotation contains:

Class, xmin, ymin, xmax, ymax, ground-truth distance.

Example:

Car 664.33 174.8 743.04 239.61 17.3098

The ground-truth distance is retained for geometric distance estimation.

## Dataset Size

Current development subset:
- 20 images
- 20 annotation files
- 20 calibration files

The full training dataset will be prepared separately.