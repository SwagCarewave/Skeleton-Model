"""Locations of the recordings and helpers shared by the scripts."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
WEIGHTS = ROOT / "weights"

SESSIONS = {
    1: ("18_train_01_raw.bin", "train_01_labels.csv", "train1.mp4"),
    2: ("19_train_02_raw.bin", "train_02_labels.csv", "train2.mp4"),
    3: ("20_train_03_raw.bin", "train_03_labels.csv", "train3.mp4"),
    4: ("21_train_04_raw.bin", "train_04_labels.csv", "train4.mp4"),
    5: ("22_train_05_raw.bin", "train_05_labels.csv", "train5.mp4"),
}
TEST_RECORDING = DATA / "csi" / "23_test_01_raw.bin"  # no video and no labels

# The classes reported by the activity head. Everything else in the label files is OTHER.
IMAGE_SIZE = (1920, 1080)

# The 13 joints the model predicts: nose, shoulders, elbows, wrists, hips, knees, ankles (L, R).
NUM_JOINTS = 13
COCO_JOINTS = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
MEDIAPIPE_JOINTS = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]

ACTIVITIES = ["stand", "walk", "fall", "lie", "slow_lie", "other"]
LABEL_TO_ACTIVITY = {
    "stand": "stand", "walk": "walk", "two_steps": "walk", "return": "walk",
    "fall": "fall", "lie": "lie", "slow_lie": "slow_lie", "lie_down": "slow_lie",
}


def csi_path(s):
    return DATA / "csi" / SESSIONS[s][0]


def video_path(s):
    return DATA / "video" / SESSIONS[s][2]


def load_labels(s):
    df = pd.read_csv(DATA / "labels" / SESSIONS[s][1])
    df["activity"] = df.label.map(LABEL_TO_ACTIVITY).fillna("other")
    return df


def video_to_pc_offset(labels):
    """pc_time = video_time + offset, from the label file's two time columns."""
    return float((labels.pc_start - labels.video_start_s).median())
