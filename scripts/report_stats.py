"""Collects every number used in the project report into outputs/report/stats_<run>.json.

  python scripts/report_stats.py --run v5_drift --test-log outputs/test1_skeleton_v5.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from csipose.calibration import recording_offset
from csipose.csi_format import NUM_LINKS, load_recording
from csipose.features import FEATURE_HZ, NUM_FEATURES
from csipose.metrics import MIN_WEIGHT, evaluate_arrays, predict_session
from csipose.model import WINDOW, load_checkpoint
from csipose.sessions import (ACTIVITIES, DATA, LABEL_TO_ACTIVITY, OUT, SESSIONS, TEST_RECORDING, csi_path, load_labels)

TRAIN, VAL = [1, 2, 3, 4], 5
COLLECTOR_META = Path(r"C:\esp\ESP32-CSI-Tool\python_utils\csi_data\20261101\fw02")


def recording_info(csi_file):
    """Start and stop time, boards and channel from the collector's metadata, when available."""
    meta = COLLECTOR_META / csi_file.replace("_raw.bin", "_meta.json")
    if not meta.exists():
        meta = DATA / "csi" / csi_file.replace("_raw.bin", "_meta.json")
    if not meta.exists():
        return {}
    m = json.load(open(meta, encoding="utf-8"))
    return {k: m.get(k) for k in ("started", "stopped", "boards_reporting", "channel", "firmware_folder")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="v5_drift")
    ap.add_argument("--test-log", default=str(OUT / "test1_skeleton_v5.json"))
    a = ap.parse_args()
    RUN = a.run
    torch.set_num_threads(4)
    out = {"run": RUN, "activities": ACTIVITIES, "label_map": LABEL_TO_ACTIVITY}

    sessions = {}
    for s in SESSIONS:
        frames = load_recording(csi_path(s))
        lab = load_labels(s)
        csi_lab = lab[lab.label != "before_start"]
        with np.load(OUT / "dataset" / f"session{s}.npz") as z:
            act, W = z["activity"], z["W"]
        sessions[s] = {
            "split": "train" if s in TRAIN else "val",
            "files": {"csi": csi_path(s).name, "labels": f"train_0{s}_labels.csv", "video": f"train{s}.mp4",
                      "mediapipe": f"train_0{s}_pose.npy", "yolo": f"pose_raw/session{s}.npz"},
            "recording": recording_info(csi_path(s).name),
            "csi_seconds": round(float(frames.t[-1] - frames.t[0]), 1),
            "csi_entries": int(len(frames)),
            "frames_20hz": int(len(act)),
            "labels_by_original": {k: {"segments": int(len(g)), "seconds": round(float(g.duration_s.sum()), 1)}
                                   for k, g in csi_lab.groupby("label")},
            "frames_by_activity": {a: int((act == i).sum()) for i, a in enumerate(ACTIVITIES)},
            "segments_by_activity": {a: int(len(lab[lab.activity == a])) for a in ACTIVITIES},
            "trusted_joint_share": round(float((W > MIN_WEIGHT).mean()), 3),
        }
    test_frames = load_recording(TEST_RECORDING)
    with np.load(OUT / "dataset" / "test.npz") as z:
        X_test, Y_test, W_test = z["X"], z["Y"], z["W"]
        sync = {"video_start_s": float(z["video_start"]), "peak": float(z["sync_peak"]), "runner_up": float(z["sync_runner"])}
    sessions["test1"] = {"split": "test", "files": {"csi": TEST_RECORDING.name, "mediapipe": "test_01_pose.npy"},
                         "recording": recording_info(TEST_RECORDING.name),
                         "csi_seconds": round(float(test_frames.t[-1] - test_frames.t[0]), 1),
                         "csi_entries": int(len(test_frames)), "frames_20hz": int(len(X_test)),
                         "trusted_joint_share": round(float((W_test > MIN_WEIGHT).mean()), 3), "sync": sync}
    out["sessions"] = sessions

    model, ckpt = load_checkpoint(OUT / "runs" / RUN / "model.pt")
    if ckpt["args"].get("norm") == "empty":
        empty = Path(ckpt["args"]["empty_file"])
        frames = load_recording(empty)
        out["empty_room"] = {"file": empty.name, "seconds": round(float(frames.t[-1] - frames.t[0]), 1),
                             "csi_entries": int(len(frames)), "recording": recording_info(empty.name)}
    out["model"] = {"params": int(sum(p.numel() for p in model.parameters())), "window": WINDOW, "feature_hz": FEATURE_HZ,
                    "links": NUM_LINKS, "features_per_link": NUM_FEATURES, "best_epoch": ckpt["epoch"], "args": ckpt["args"],
                    "layers": {n: int(sum(p.numel() for p in m.parameters())) for n, m in model.named_children()}}
    res = json.load(open(OUT / "runs" / RUN / "result.json"))
    out["val_history"] = res["val_history"]

    with np.load(OUT / "dataset" / f"session{VAL}.npz") as z:
        d = {k: z[k] for k in ("X", "Y", "W", "activity", "event", "t")}
    pose, probs = predict_session(model, d["X"] - recording_offset(d["X"], ckpt["args"]))
    out["val"] = evaluate_arrays(pose, probs, d, model.pose_mean.numpy())
    valid = np.arange(len(d["activity"])) >= 64
    cm = np.zeros((len(ACTIVITIES), len(ACTIVITIES)), int)
    np.add.at(cm, (d["activity"][valid], probs.argmax(1)[valid]), 1)
    out["val_confusion"] = cm.tolist()
    per_joint = np.linalg.norm(pose - d["Y"], axis=-1)
    jv = (d["W"] > MIN_WEIGHT) & valid[:, None]
    out["val_joint_error"] = [round(float(per_joint[:, j][jv[:, j]].mean()), 1) for j in range(per_joint.shape[1])]

    out["test"] = json.load(open(OUT / "runs" / RUN / "test_result.json"))
    comparisons = {}
    for name, path in (("v1 (train 1-5)", OUT / "runs_v1" / "final" / "test_result.json"),
                       ("v2 (train 1-5)", OUT / "runs" / "final" / "test_result.json"),
                       ("v2 (train 1-4)", OUT / "runs" / "fold5" / "test_result.json"),
                       ("v3 (train 1-4, val 5)", OUT / "runs" / "v3_posture" / "test_result.json"),
                       ("v5 (train 1-4, val 5)", OUT / "runs" / "v5_drift" / "test_result.json")):
        if path.exists():
            t = json.load(open(path))["assumed_camera"]
            comparisons[name] = {k: t[k]["mpjpe_px"] for k in ("all", "upright", "low")}
    out["test_comparison"] = comparisons
    out["val_by_version"] = {}
    for name in ("v3_posture", "v4_empty", "v5_drift"):
        r = json.load(open(OUT / "runs" / name / "result.json"))["result"]
        out["val_by_version"][name] = {"overall": r["overall"], "activity": r["activity"], "fall_events": r["fall_events"]}
    stress = OUT / "report" / "drift_stress.json"
    if stress.exists():
        out["drift_stress"] = json.load(open(stress, encoding="utf-8"))

    log = json.load(open(a.test_log))
    al = np.array([r["alarm"] for r in log])
    out["test_alarms_video_s"] = [round(i / 20, 1) for i in np.where(al & ~np.r_[False, al[:-1]])[0].tolist()]

    (OUT / "report").mkdir(exist_ok=True)
    json.dump(out, open(OUT / "report" / f"stats_{RUN}.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps({k: out[k] for k in ("model", "val_confusion", "val_joint_error", "test_comparison", "test_alarms_video_s")}, ensure_ascii=False)[:3000])
    print(json.dumps(out["val"]["overall"]), json.dumps(out["val"]["fall_events"]))
    for s, v in sessions.items():
        print(s, {k: v[k] for k in v if k not in ("labels_by_original",)})


if __name__ == "__main__":
    main()
