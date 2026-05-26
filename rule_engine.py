#!/usr/bin/env python
# coding: utf-8

"""Rule engine module for activity classification."""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import config


def interpolate_nans(arr):
    valid = ~np.isnan(arr)
    if valid.sum() < 2:
        return arr
    x = np.arange(len(arr))
    arr[~valid] = np.interp(x[~valid], x[valid], arr[valid])
    return arr


def classify_activity(knee, hip, elbow):
    if np.isnan(knee) or np.isnan(hip):
        return "Unknown"
    if knee >= 155 and hip >= 150:
        return "Standing"
    if knee < 140 and hip < 150:
        return "Squatting"
    return "Unknown"


def classify_all_frames(data):
    data["knee"] = interpolate_nans(data["knee"].copy())
    data["elbow"] = interpolate_nans(data["elbow"].copy())
    data["hip"] = interpolate_nans(data["hip"].copy())
    
    return [
        classify_activity(data["knee"][i], data["hip"][i], data["elbow"][i])
        for i in range(data["total"])
    ]


def find_transitions(labels):
    transitions = []
    for i in range(1, len(labels)):
        if labels[i] != labels[i-1] and labels[i] != "Unknown" and labels[i-1] != "Unknown":
            transitions.append(i)
    return transitions


def build_ground_truth(total_frames, segments):
    gt = ["Unknown"] * total_frames
    for (start, end, label) in segments:
        for i in range(start, min(end + 1, total_frames)):
            gt[i] = label
    return gt


def compute_accuracy(predicted, ground_truth):
    valid = [(p, g) for p, g in zip(predicted, ground_truth)
             if p != "Unknown" and g != "Unknown"]

    if not valid:
        return 0.0, {}

    correct = sum(1 for p, g in valid if p == g)
    overall = correct / len(valid) * 100

    classes = sorted(set(g for _, g in valid))
    metrics = {}
    for cls in classes:
        tp = sum(1 for p, g in valid if p == cls and g == cls)
        fp = sum(1 for p, g in valid if p == cls and g != cls)
        fn = sum(1 for p, g in valid if p != cls and g == cls)
        precision = tp / (tp + fp + 1e-9) * 100
        recall = tp / (tp + fn + 1e-9) * 100
        metrics[cls] = {"precision": precision, "recall": recall,
                        "TP": tp, "FP": fp, "FN": fn}
    return overall, metrics


def print_accuracy_report(accuracy, per_class):
    print("\n" + "="*55)
    print("        CLASSIFICATION ACCURACY REPORT")
    print("="*55)
    print(f"  Overall Accuracy : {accuracy:.2f}%")
    print("-"*55)
    for cls, m in per_class.items():
        print(f"  {cls:<12}  Precision: {m['precision']:.1f}%   Recall: {m['recall']:.1f}%")
    print("="*55)


def plot_angles(data, predicted_labels, transitions, save_path=None):
    save_path = save_path or config.OUTPUT_ANGLES
    frames = data["frames"]
    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
    fig.patch.set_facecolor("#0F0F1A")

    colors = {"knee": "#00E5FF", "elbow": "#FF6B35", "hip": "#7CFF6B"}
    pairs = [("knee", "Right Knee Angle"), ("elbow", "Right Elbow Angle"), ("hip", "Right Hip Angle")]

    activity_color = {
        "Standing": "#4ADE80",
        "Sitting": "#FACC15",
        "Squatting": "#F472B6",
        "Unknown": "#6B7280"
    }

    for ax, (key, title) in zip(axes, pairs):
        ax.set_facecolor("#1A1A2E")
        ax.plot(frames, data[key], color=colors[key], linewidth=1.2, alpha=0.9, label=title)
        ax.set_ylabel("Angle (°)", color="white", fontsize=10)
        ax.set_title(title, color="white", fontsize=11, pad=6)
        ax.tick_params(colors="gray")
        for spine in ax.spines.values():
            spine.set_edgecolor("#333355")

        start = 0
        for i in range(1, len(predicted_labels)):
            if predicted_labels[i] != predicted_labels[start] or i == len(predicted_labels) - 1:
                end = i if predicted_labels[i] != predicted_labels[start] else i + 1
                col = activity_color.get(predicted_labels[start], "#6B7280")
                ax.axvspan(frames[start], frames[min(end, len(frames)-1)],
                           alpha=0.12, color=col, linewidth=0)
                start = i

        for t in transitions:
            ax.axvline(x=frames[t], color="white", linewidth=0.8, linestyle="--", alpha=0.5)

        ax.legend(loc="upper right", fontsize=9, facecolor="#1A1A2E",
                  labelcolor="white", framealpha=0.6)

    axes[-1].set_xlabel("Frame Index", color="white", fontsize=10)
    axes[-1].tick_params(axis='x', colors="gray")

    patches = [mpatches.Patch(color=c, label=a, alpha=0.6)
               for a, c in activity_color.items() if a != "Unknown"]
    fig.legend(handles=patches, loc="lower center", ncol=3, facecolor="#0F0F1A",
               labelcolor="white", framealpha=0.5, fontsize=10, bbox_to_anchor=(0.5, -0.01))

    fig.suptitle("Joint Angle Time-Series with Activity Regions", color="white",
                 fontsize=14, fontweight="bold", y=1.01)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.show()
    print(f"Angle plot saved: {save_path}")


def plot_activity_distribution(predicted_labels, ground_truth, total_frames, fps, save_path=None, accuracy=0.0):
    save_path = save_path or config.OUTPUT_ACTIVITY
    label_map = {"Standing": 0, "Squatting": 1, "Unknown": -1}
    color_map = {0: "#4ADE80", 1: "#F472B6", -1: "#374151"}

    pred_numeric = [label_map.get(l, -1) for l in predicted_labels]
    gt_numeric = [label_map.get(l, -1) for l in ground_truth]

    fig, axes = plt.subplots(2, 1, figsize=(14, 4), facecolor="#0F0F1A")

    for ax, numeric, title in zip(axes, [gt_numeric, pred_numeric], ["Ground Truth", "Predicted"]):
        ax.set_facecolor("#1A1A2E")
        ax.set_title(title, color="white", fontsize=11, pad=4)
        ax.set_yticks([])
        ax.tick_params(axis="x", colors="gray")
        for spine in ax.spines.values():
            spine.set_edgecolor("#333355")

        for i, val in enumerate(numeric):
            ax.axvline(i, color=color_map[val], linewidth=0.3, alpha=0.8)

    axes[-1].set_xlabel("Frame Index", color="white", fontsize=10)

    patches = [
        mpatches.Patch(color="#4ADE80", label="Standing"),
        mpatches.Patch(color="#F472B6", label="Squatting"),
    ]
    fig.legend(handles=patches, loc="lower center", ncol=3, facecolor="#0F0F1A",
               labelcolor="white", framealpha=0.5, fontsize=10,
               bbox_to_anchor=(0.5, -0.08))

    fig.suptitle(f"Activity Timeline  —  Overall Accuracy: {accuracy:.1f}%",
                 color="white", fontsize=13, fontweight="bold")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.show()
    print(f"Activity timeline saved: {save_path}")
