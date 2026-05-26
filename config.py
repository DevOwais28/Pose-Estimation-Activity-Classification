#!/usr/bin/env python
# coding: utf-8

"""Configuration module for pose activity classification."""

VIDEO_SOURCE = "Bodyweight Squat.mp4"
OUTPUT_VIDEO = "output_skeleton.mp4"
OUTPUT_ANGLES = "joint_angles_plot.png"
OUTPUT_ACTIVITY = "activity_classification.png"

SMOOTHING_WINDOW = 7
MIN_DETECTION_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
MODEL_PATH = "pose_landmarker_lite.task"

GT_SEGMENTS = [
    (0,   30,  "Standing"),
    (31,  95,  "Squatting"),
    (96,  145, "Standing"),
    (146, 195, "Squatting"),
    (196, 240, "Standing"),
    (241, 295, "Squatting"),
    (296, 345, "Standing"),
    (346, 395, "Squatting"),
    (396, 445, "Standing"),
    (446, 490, "Squatting"),
    (491, 540, "Standing"),
    (541, 600, "Squatting"),
    (601, 640, "Standing"),
]
