# Pose Activity Classification

Human pose estimation and activity classification pipeline using MediaPipe.

## Features

- Pose landmark detection using MediaPipe Tasks API
- Keypoint smoothing with rolling average
- Joint angle computation (knee, elbow, hip)
- Rule-based activity classification (Standing, Squatting)
- Video annotation with skeleton overlay
- Accuracy evaluation against ground truth
- Visualization of joint angles and activity timeline

## Requirements

```
opencv-python
numpy
matplotlib
mediapipe>=0.10.0
```

## Installation

```bash
pip install opencv-python numpy matplotlib mediapipe
```

## Usage

1. Place your video file as `Bodyweight Squat.mp4` in the project directory
2. Run the pipeline:

```bash
python main.py
```

## Output Files

- `output_skeleton.mp4` - Video with skeleton overlay and angle annotations
- `joint_angles_plot.png` - Joint angle time-series plots
- `activity_classification.png` - Activity timeline with accuracy

## Configuration

Edit `config.py` to change:
- Video source path
- Output file paths
- Smoothing window
- Ground truth segments

## Project Structure

```
.
├── config.py              # Configuration constants
├── pose_estimation.py     # Pose detection and angle computation
├── rule_engine.py         # Activity classification and evaluation
├── main.py                # Main execution script
└── README.md              # This file
```

## Ground Truth

Edit `GT_SEGMENTS` in `config.py` to match your video's activity layout. Format: `(start_frame, end_frame, label)`
