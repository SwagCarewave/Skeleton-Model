"""Evaluation: per-activity skeleton error against the video pseudo ground truth."""
import numpy as np
import torch

from .model import WINDOW
from .sessions import ACTIVITIES

PCK_PX = (50, 100)
MIN_WEIGHT = 0.35
FALL_THRESHOLD = 0.7
FALL_HOLD_FRAMES = 8
LYING_TILT_DEG = 45.0


@torch.no_grad()
def predict_session(model, X, batch=256):
    """Prediction over a session exactly as in live use: each frame sees only its last WINDOW frames.

    The normalisation layers depend on the input length, so a longer input would both leak future
    frames and differ from the streaming pipeline. X is already session-shifted.
    """
    model.eval()
    x = model.normalize(torch.from_numpy(X))
    x = torch.cat([x[:1].repeat(WINDOW - 1, 1, 1), x])
    poses, probs = [], []
    for start in range(0, len(X), batch):
        ends = range(start, min(start + batch, len(X)))
        p, l = model(torch.stack([x[e:e + WINDOW] for e in ends]))
        poses.append(p[:, -1].numpy())
        probs.append(l[:, -1].softmax(-1).numpy())
    return np.concatenate(poses), np.concatenate(probs)


def _pose_stats(pose, y, w, mask):
    v = (w > MIN_WEIGHT) & mask[:, None]
    if v.sum() == 0:
        return {"mpjpe_px": None, "pck50": None, "pck100": None, "joints": 0}
    e = np.linalg.norm(pose - y, axis=-1)[v]
    return {"mpjpe_px": round(float(e.mean()), 1), "pck50": round(float((e < PCK_PX[0]).mean()), 3),
            "pck100": round(float((e < PCK_PX[1]).mean()), 3), "joints": int(v.sum())}


def fall_events(probs, data, threshold=FALL_THRESHOLD, hold=FALL_HOLD_FRAMES):
    """Event-level fall detection. An alarm is `hold` consecutive frames above the threshold.

    An event counts as detected if an alarm starts within its span or up to 2 s afterwards.
    Alarms that match no event, in the lying phase following it either, are false alarms.
    """
    fall = ACTIVITIES.index("fall")
    above = probs[:, fall] > threshold
    run = np.convolve(above, np.ones(hold), mode="full")[:len(above)] >= hold
    onset = np.where(run & ~np.r_[False, run[:-1]])[0]
    act, event = data["activity"], data["event"]
    falls = np.unique(event[act == fall])
    hit, used = 0, set()
    delays = []
    for ev in falls:
        idx = np.where(event == ev)[0]
        lo, hi = idx[0], idx[-1] + 40
        match = [o for o in onset if lo <= o <= hi]
        if match:
            hit += 1
            used.update(match)
            delays.append((match[0] - lo) / 20.0)
    false_alarms = len([o for o in onset if o not in used])
    hours = len(act) / 20.0 / 3600.0
    return {"events": int(len(falls)), "detected": hit, "false_alarms": false_alarms,
            "false_per_hour": round(false_alarms / hours, 1),
            "mean_delay_s": round(float(np.mean(delays)), 2) if delays else None}


def torso_tilt(kp):
    """Degrees from vertical of the shoulders-to-hips line; does not depend on distance to the camera."""
    v = kp[..., [7, 8], :].mean(-2) - kp[..., [1, 2], :].mean(-2)
    return np.degrees(np.arctan2(np.abs(v[..., 0]), np.abs(v[..., 1])))


def posture_confusion(probs, y, w, valid, act=None, pose=None):
    """Walk predicted while the reference torso is lying (> 45 deg), and lie predicted on walk labels.
    With `pose`, also walk predicted while the model's own skeleton is lying: what a viewer sees."""
    pred = probs.argmax(1)
    trusted = valid & (w[:, [1, 2, 7, 8]] > MIN_WEIGHT).all(1)
    lying = trusted & (torso_tilt(y) > LYING_TILT_DEG)
    out = {"walk_while_lying": round(float((pred[lying] == ACTIVITIES.index("walk")).mean()), 3) if lying.any() else None,
           "lying_frames": int(lying.sum())}
    if pose is not None:
        own = valid & (torso_tilt(pose) > LYING_TILT_DEG)
        out["walk_while_own_skeleton_lying"] = round(float((pred[own] == ACTIVITIES.index("walk")).mean()), 3) if own.any() else None
        out["own_lying_frames"] = int(own.sum())
    if act is not None:
        walking = valid & (act == ACTIVITIES.index("walk"))
        out["lie_while_walking"] = round(float((pred[walking] == ACTIVITIES.index("lie")).mean()), 3) if walking.any() else None
    return out


def evaluate_arrays(pose, probs, data, train_mean_pose, skip=64):
    y, w, act = data["Y"], data["W"], data["activity"]
    valid = np.arange(len(act)) >= skip
    pred = probs.argmax(1)
    out = {"overall": _pose_stats(pose, y, w, valid), "by_activity": {}, "baseline_mean_pose": {}, "activity": {}}
    for i, name in enumerate(ACTIVITIES):
        m = valid & (act == i)
        if not m.any():
            continue
        out["by_activity"][name] = _pose_stats(pose, y, w, m)
        out["baseline_mean_pose"][name] = _pose_stats(np.broadcast_to(train_mean_pose, pose.shape), y, w, m)
        tp = float((pred[valid] == i)[act[valid] == i].sum())
        fp = float(((pred[valid] == i) & (act[valid] != i)).sum())
        fn = float(m.sum() - tp)
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        out["activity"][name] = {"recall": round(tp / max(tp + fn, 1), 3), "precision": round(tp / max(tp + fp, 1), 3), "f1": round(f1, 3)}
    out["overall"]["baseline_mpjpe_px"] = _pose_stats(np.broadcast_to(train_mean_pose, pose.shape), y, w, valid)["mpjpe_px"]
    out["overall"].update(posture_confusion(probs, y, w, valid, act, pose))
    out["overall"]["macro_f1"] = round(float(np.mean([v["f1"] for v in out["activity"].values()])), 3)
    out["fall_events"] = fall_events(probs, data)
    return out
