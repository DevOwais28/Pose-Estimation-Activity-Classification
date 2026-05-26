#!/usr/bin/env python
# coding: utf-8

"""Main execution script for pose activity classification pipeline."""

import cv2
import mediapipe as mp
import numpy as np
import warnings
warnings.filterwarnings("ignore")

import config
import pose_estimation
import rule_engine


def main():
    print("All libraries loaded successfully.")
    print(f"OpenCV version: {cv2.__version__}")
    print(f"MediaPipe version: {mp.__version__}")
    print(f"NumPy version: {np.__version__}")

    print("="*55)
    print("  POSE ACTIVITY CLASSIFICATION PIPELINE")
    print("="*55)
    
    print("\n[Part 1] Processing video for pose estimation...")
    data = pose_estimation.process_video()
    
    print("\n[Part 2] Classifying activities...")
    predicted_labels = rule_engine.classify_all_frames(data)
    transitions = rule_engine.find_transitions(predicted_labels)
    print(f"Detected {len(transitions)} activity transition(s) at frames: {transitions}")
    
    print("\n[Part 3] Setting up ground truth...")
    total = data["total"]
    ground_truth = rule_engine.build_ground_truth(total, config.GT_SEGMENTS)
    
    print("\n[Part 4] Computing accuracy...")
    accuracy, per_class = rule_engine.compute_accuracy(predicted_labels, ground_truth)
    rule_engine.print_accuracy_report(accuracy, per_class)
    
    print("\n[Part 5] Generating visualizations...")
    rule_engine.plot_angles(data, predicted_labels, transitions)
    rule_engine.plot_activity_distribution(predicted_labels, ground_truth, data["total"], data["fps"], accuracy)
    
    print("\n" + "="*55)
    print("  PIPELINE SUMMARY")
    print("="*55)
    print(f"  Total frames processed  : {data['total']}")
    print(f"  Video FPS               : {data['fps']}")
    print(f"  Activity transitions    : {len(transitions)} at frames {transitions}")
    print(f"  Overall accuracy        : {accuracy:.2f}%")
    print(f"\n  Output files generated:")
    print(f"    - {config.OUTPUT_VIDEO}    (skeleton overlay video)")
    print(f"    - {config.OUTPUT_ANGLES}   (joint angle plots)")
    print(f"    - {config.OUTPUT_ACTIVITY} (activity timeline)")
    print("="*55)
    print("\nAll tasks complete.")


if __name__ == "__main__":
    main()
