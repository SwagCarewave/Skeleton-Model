"""Collects every number used in the project report into outputs/report/stats.json."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from csipose.csi_format import NUM_LINKS, load_recording
from csipose.features import FEATURE_HZ, NUM_FEATURES
from csipose.metrics import MIN_WEIGHT, evaluate_arrays, predict_session
from csipose.model import WINDOW, load_checkpoint
from csipose.sessions import ACTIVITIES, LABEL_TO_ACTIVITY, OUT, SESSIONS, TEST_RECORDING, csi_path, load_labels

RUN = "v3_posture"
TRAIN, VAL = [1, 2, 3, 4], 5


def main():
    torch.set_num_threads(4)
    out = {"activities": ACTIVITIES, "label_map": LABEL_TO_ACTIVITY}

    sessions = {}
    for s in SESSIONS:
        frames = load_recording(csi_path(s))
        lab = load_labels(s)
        csi_lab = lab[lab.label != "before_start"]
        with np.load(OUT / "dataset" / f"session{s}.npz") as z:
            act, W = z["activity"], z["W"]
        sessions[s] = {
            "split": "train" if s in TRAIN else "val",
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
    sessions["test1"] = {"split": "test", "csi_seconds": round(float(test_frames.t[-1] - test_frames.t[0]), 1),
                         "csi_entries": int(len(test_frames)), "frames_20hz": int(len(X_test)),
                         "trusted_joint_share": round(float((W_test > MIN_WEIGHT).mean()), 3), "sync": sync}
    out["sessions"] = sessions

    model, ckpt = load_checkpoint(OUT / "runs" / RUN / "model.pt")
    out["model"] = {"params": int(sum(p.numel() for p in model.parameters())), "window": WINDOW, "feature_hz": FEATURE_HZ,
                    "links": NUM_LINKS, "features_per_link": NUM_FEATURES, "best_epoch": ckpt["epoch"], "args": ckpt["args"],
                    "layers": {n: int(sum(p.numel() for p in m.parameters())) for n, m in model.named_children()}}
    res = json.load(open(OUT / "runs" / RUN / "result.json"))
    out["val_history"] = res["val_history"]

    with np.load(OUT / "dataset" / f"session{VAL}.npz") as z:
        d = {k: z[k] for k in ("X", "Y", "W", "activity", "event", "t")}
    pose, probs = predict_session(model, d["X"] - d["X"][:200].mean(0, keepdims=True))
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
                       ("v3 (train 1-4, val 5)", OUT / "runs" / RUN / "test_result.json")):
        if path.exists():
            t = json.load(open(path))["assumed_camera"]
            comparisons[name] = {k: t[k]["mpjpe_px"] for k in ("all", "upright", "low")}
    out["test_comparison"] = comparisons
    fold5 = json.load(open(OUT / "runs" / "fold5" / "result.json"))["result"]
    out["val_v2_fold5"] = {"overall": fold5["overall"], "activity": fold5["activity"]}

    log = json.load(open(OUT / "test1_skeleton.json"))
    al = np.array([r["alarm"] for r in log])
    out["test_alarms_video_s"] = [round(i / 20, 1) for i in np.where(al & ~np.r_[False, al[:-1]])[0].tolist()]

    (OUT / "report").mkdir(exist_ok=True)
    json.dump(out, open(OUT / "report" / "stats.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: out[k] for k in ("model", "val_confusion", "val_joint_error", "test_comparison", "test_alarms_video_s")}, ensure_ascii=False)[:3000])
    print(json.dumps(out["val"]["overall"]), json.dumps(out["val"]["fall_events"]))
    for s, v in sessions.items():
        print(s, {k: v[k] for k in v if k not in ("labels_by_original",)})


if __name__ == "__main__":
    main()
