#!/usr/bin/env python
# coding: utf-8

"""Pose estimation module."""

import cv2
import numpy as np
from collections import deque
import os
import urllib.request
import mediapipe as mp
import config

def download_model():
    if not os.path.exists(config.MODEL_PATH):
        print(f"Downloading model from {config.MODEL_URL}...")
        urllib.request.urlretrieve(config.MODEL_URL, config.MODEL_PATH)
        print("Model downloaded successfully.")

download_model()

def get_landmark_coords(landmarks, idx, frame_shape):
    h, w = frame_shape[:2]
    lm = landmarks[idx]
    return int(lm.x * w), int(lm.y * h)

class KeypointSmoother:
    def __init__(self, n_landmarks=33, window=None):
        self.window = window or config.SMOOTHING_WINDOW
        self.buffers = [deque(maxlen=self.window) for _ in range(n_landmarks)]

    def update(self, landmarks_list):
        smoothed = []
        for i, pt in enumerate(landmarks_list):
            self.buffers[i].append(pt)
            xs = [p[0] for p in self.buffers[i]]
            ys = [p[1] for p in self.buffers[i]]
            smoothed.append((int(np.mean(xs)), int(np.mean(ys))))
        return smoothed

def compute_angle(a, b, c):
    a, b, c = np.array(a, dtype=float), np.array(b, dtype=float), np.array(c, dtype=float)
    ba = a - b
    bc = c - b
    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    cosine = np.clip(cosine, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))

def draw_angle_annotation(frame, vertex, angle, color=(255, 255, 0)):
    cv2.putText(
        frame, f"{angle:.0f}deg",
        (vertex[0] + 10, vertex[1] - 10),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA
    )

def process_video(source=None, output_path=None, smoothing_window=None):
    source = source or config.VIDEO_SOURCE
    output_path = output_path or config.OUTPUT_VIDEO
    smoothing_window = smoothing_window or config.SMOOTHING_WINDOW
    
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise FileNotFoundError(
            f"Cannot open video source: {source}\n"
            "Make sure the file exists or change VIDEO_SOURCE to 0 for webcam."
        )

    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    smoother = KeypointSmoother(n_landmarks=33, window=smoothing_window)

    frame_indices = []
    knee_angles = []
    elbow_angles = []
    hip_angles = []

    frame_idx = 0

    BaseOptions = mp.tasks.BaseOptions
    PoseLandmarker = mp.tasks.vision.PoseLandmarker
    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=config.MODEL_PATH)
    )
    pose_model = PoseLandmarker.create_from_options(options)

    connections = [
        (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
        (11, 23), (12, 24), (23, 24), (23, 25), (24, 26),
        (25, 27), (26, 28), (27, 29), (28, 30), (29, 31), (30, 32),
        (15, 17), (15, 19), (15, 21), (16, 18), (16, 20), (16, 22)
    ]

    print(f"Processing video: {source}  |  FPS={fps}, Size={width}x{height}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        detection_result = pose_model.detect(mp_image)
        annotated = frame.copy()

        if detection_result.pose_landmarks:
            lms = detection_result.pose_landmarks[0]

            raw_pts = [get_landmark_coords(lms, i, frame.shape) for i in range(33)]
            smoothed = smoother.update(raw_pts)

            for pt in smoothed:
                cv2.circle(annotated, pt, 3, (0, 255, 0), -1)

            for start_idx, end_idx in connections:
                if start_idx < len(smoothed) and end_idx < len(smoothed):
                    cv2.line(annotated, smoothed[start_idx], smoothed[end_idx], (0, 255, 0), 2)

            knee_a = compute_angle(smoothed[24], smoothed[26], smoothed[28])
            elbow_a = compute_angle(smoothed[12], smoothed[14], smoothed[16])
            hip_a = compute_angle(smoothed[12], smoothed[24], smoothed[26])

            draw_angle_annotation(annotated, smoothed[26], knee_a,  color=(0, 255, 255))
            draw_angle_annotation(annotated, smoothed[14], elbow_a, color=(255, 165, 0))
            draw_angle_annotation(annotated, smoothed[24], hip_a,   color=(0, 255, 0))

            frame_indices.append(frame_idx)
            knee_angles.append(knee_a)
            elbow_angles.append(elbow_a)
            hip_angles.append(hip_a)

        else:
            frame_indices.append(frame_idx)
            knee_angles.append(np.nan)
            elbow_angles.append(np.nan)
            hip_angles.append(np.nan)

        cv2.putText(annotated, f"Frame: {frame_idx}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        writer.write(annotated)
        frame_idx += 1

        if frame_idx % 50 == 0:
            print(f"  Processed {frame_idx} frames...")

    cap.release()
    writer.release()
    print(f"\nDone. Total frames processed: {frame_idx}")
    print(f"Annotated video saved: {output_path}")

    return {
        "frames": np.array(frame_indices),
        "knee": np.array(knee_angles),
        "elbow": np.array(elbow_angles),
        "hip": np.array(hip_angles),
        "fps": fps,
        "total": frame_idx
    }
