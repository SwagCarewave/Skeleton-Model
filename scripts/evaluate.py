"""Step 5: summarise the leave-one-session-out runs and evaluate a model on the test recording.

The test recording's labels and camera position are unknown, so the score is computed both in the
assumed camera view and after fitting one scale+shift for the whole recording. Upright and low
postures are told apart from the reference skeleton itself.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from csipose.calibration import recording_offset
from csipose.metrics import MIN_WEIGHT, evaluate_arrays, posture_confusion, predict_session
from csipose.model import load_checkpoint
from csipose.sessions import ACTIVITIES, OUT

CALIB_FRAMES = 200
UPRIGHT_MIN_HEIGHT_PX = 250.0


def rescore_folds(names):
    """Recompute each fold's result from its saved model with the current evaluation code."""
    for n in names:
        path = OUT / "runs" / n / "result.json"
        saved = json.load(open(path))
        model, ckpt = load_checkpoint(OUT / "runs" / n / "model.pt")
        holdout = saved["args"].get("val") or saved["args"]["holdout"]
        with np.load(OUT / "dataset" / f"session{holdout}.npz") as z:
            d = {k: z[k] for k in ("X", "Y", "W", "activity", "event", "t")}
        pose, probs = predict_session(model, d["X"] - recording_offset(d["X"], ckpt["args"]))
        saved["result"] = evaluate_arrays(pose, probs, d, model.pose_mean.numpy())
        json.dump(saved, open(path, "w"), indent=1)
        print(f"rescored {n}", flush=True)


def summarize_folds(names):
    rows = {}
    for n in names:
        p = OUT / "runs" / n / "result.json"
        if p.exists():
            rows[n] = json.load(open(p))["result"]
    if not rows:
        return None
    print(f"Folds: {list(rows)}")
    print(f"{'activity':10s} {'MPJPE px':>9s} {'mean-pose':>10s} {'PCK@50':>8s} {'PCK@100':>8s} {'recall':>7s} {'prec':>6s} {'F1':>6s}")
    summary = {}
    for a in ACTIVITIES:
        vals = lambda f: [f(r) for r in rows.values() if a in r["by_activity"] and r["by_activity"][a]["mpjpe_px"] is not None]
        m = {"mpjpe": np.mean(vals(lambda r: r["by_activity"][a]["mpjpe_px"])),
             "baseline": np.mean(vals(lambda r: r["baseline_mean_pose"][a]["mpjpe_px"])),
             "pck50": np.mean(vals(lambda r: r["by_activity"][a]["pck50"])),
             "pck100": np.mean(vals(lambda r: r["by_activity"][a]["pck100"])),
             "recall": np.mean(vals(lambda r: r["activity"][a]["recall"])),
             "precision": np.mean(vals(lambda r: r["activity"][a]["precision"])),
             "f1": np.mean(vals(lambda r: r["activity"][a]["f1"]))}
        summary[a] = {k: round(float(v), 3) for k, v in m.items()}
        print(f"{a:10s} {m['mpjpe']:9.1f} {m['baseline']:10.1f} {m['pck50']:8.3f} {m['pck100']:8.3f} {m['recall']:7.3f} {m['precision']:6.3f} {m['f1']:6.3f}")
    falls = [r["fall_events"] for r in rows.values()]
    summary["fall_events"] = {"events": sum(f["events"] for f in falls), "detected": sum(f["detected"] for f in falls),
                              "false_alarms": sum(f["false_alarms"] for f in falls)}
    print("fall events:", summary["fall_events"])
    for n, r in rows.items():
        print(f"  {n}: MPJPE {r['overall']['mpjpe_px']} (mean pose {r['overall']['baseline_mpjpe_px']}), macro-F1 {r['overall']['macro_f1']}, falls {r['fall_events']}")
    json.dump(summary, open(OUT / "runs" / "loso_summary.json", "w"), indent=1)
    return summary


def fit_scale_shift(p, y, mask):
    """Least squares y = s * p + shift over the valid joints."""
    pv, yv = p[mask], y[mask]
    pm, ym = pv.mean(0), yv.mean(0)
    s = ((pv - pm) * (yv - ym)).sum() / ((pv - pm) ** 2).sum()
    return s, ym - s * pm


def stats(p, y, mask):
    if mask.sum() == 0:
        return None
    e = np.linalg.norm(p - y, axis=-1)[mask]
    return {"mpjpe_px": round(float(e.mean()), 1), "pck50": round(float((e < 50).mean()), 3), "pck100": round(float((e < 100).mean()), 3), "joints": int(mask.sum())}


def evaluate_test(run):
    model, ckpt = load_checkpoint(OUT / "runs" / run / "model.pt")
    z = np.load(OUT / "dataset" / "test.npz")
    X = z["X"] - recording_offset(z["X"], ckpt["args"])  # test1 was recorded on the training day
    y, w = z["Y"], z["W"]
    pose, probs = predict_session(model, X)
    valid = (w > MIN_WEIGHT) & (np.arange(len(y)) >= 64)[:, None]

    height = (y[:, 11:13, 1].mean(1) - y[:, 0, 1])
    upright = (height > UPRIGHT_MIN_HEIGHT_PX) & (w[:, [0, 11, 12]] > MIN_WEIGHT).all(1)
    low = (height < UPRIGHT_MIN_HEIGHT_PX) & (w[:, 0] > MIN_WEIGHT)
    s, shift = fit_scale_shift(pose, y, valid)
    aligned = s * pose + shift
    mean_pose = model.pose_mean.numpy()
    result = {
        "sync": {"video_start_s": float(z["video_start"]), "peak": float(z["sync_peak"]), "runner_up": float(z["sync_runner"])},
        "assumed_camera": {"all": stats(pose, y, valid), "upright": stats(pose, y, valid & upright[:, None]), "low": stats(pose, y, valid & low[:, None])},
        "fitted_scale_shift": {"scale": round(float(s), 3), "shift_px": np.round(shift, 1).tolist(), "all": stats(aligned, y, valid),
                               "upright": stats(aligned, y, valid & upright[:, None]), "low": stats(aligned, y, valid & low[:, None])},
        "baseline_mean_pose": {"all": stats(np.broadcast_to(mean_pose, y.shape), y, valid)},
        "predicted_activity_share": {a: round(float((probs.argmax(1) == i).mean()), 3) for i, a in enumerate(ACTIVITIES)},
        "posture_confusion": posture_confusion(probs, y, w, np.arange(len(y)) >= 64, pose=pose),
    }
    print(json.dumps(result, indent=1))
    json.dump(result, open(OUT / "runs" / run / "test_result.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="*", default=["fold1", "fold2", "fold3", "fold4", "fold5"])
    ap.add_argument("--test-run", help="run directory to evaluate on the test recording")
    ap.add_argument("--rescore", action="store_true", help="recompute fold results from the saved models")
    a = ap.parse_args()
    torch.set_num_threads(4)
    if a.rescore:
        rescore_folds(a.folds)
    summarize_folds(a.folds)
    if a.test_run:
        evaluate_test(a.test_run)
