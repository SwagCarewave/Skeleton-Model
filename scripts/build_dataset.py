"""Step 3: align CSI features, keypoints and activity labels on one 20 Hz time base.

Keypoints come from two pose estimators on the same video. YOLO (outputs/pose_raw) is primary
since it covers lying and falling far better. MediaPipe (data/pose) fills the moments YOLO has
no confident joint. Both are already in upright image coordinates, so no flipping is applied.

The test recording has no video or labels, only MediaPipe poses. Its time offset to the CSI is
estimated by cross-correlating motion. It is written out for evaluation and never used in training.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from csipose.csi_format import load_recording
from csipose.features import FEATURE_HZ, resample
from csipose.sessions import (ACTIVITIES, COCO_JOINTS, DATA, IMAGE_SIZE, MEDIAPIPE_JOINTS, NUM_JOINTS, OUT, SESSIONS,
                              TEST_RECORDING, csi_path, load_labels, video_to_pc_offset)

YOLO_MIN_CONF = 0.35
MP_MIN_VIS = 0.5
FILL_NEAR_S = 0.15  # MediaPipe is ignored when YOLO has the joint this close in time
MAX_JUMP_PX = 140.0
MAX_GAP_S = 0.8
SMOOTH_S = 0.08
LOW_MIN_CONF = 0.05
LOW_WEIGHT = 0.3  # below TRUSTED_WEIGHT, so these targets are trained on but never scored
TRUSTED_WEIGHT = 0.35
MAX_LEG_LEAN_PX = 80.0
SHOULDERS, HIPS = [1, 2], [7, 8]
LEG_TO_HIP = {9: 7, 11: 7, 10: 8, 12: 8}  # knee and ankle -> hip on the same side


def camera_matrix(session):
    return np.load(OUT / "camera" / f"session{session}.npz")["A"]


def load_mediapipe(name):
    """Returns video times, (N, 13, 2) pixels, (N, 13) visibility; missing values become 0 visibility."""
    a = np.load(DATA / "pose" / f"{name}_pose.npy", allow_pickle=False).astype(np.float64)
    k = a[:, 1:].reshape(-1, 33, 3)[:, MEDIAPIPE_JOINTS]
    vis = np.nan_to_num(k[..., 2])
    vis[np.isnan(k[..., 0]) | np.isnan(k[..., 1])] = 0
    return a[:, 0], k[..., :2] * IMAGE_SIZE, vis


def load_yolo(session):
    path = OUT / "pose_raw" / f"session{session}.npz"
    if not path.exists():
        return None
    z = np.load(path)
    k = z["kps"][:, COCO_JOINTS].astype(np.float64)
    return z["frame"] / float(z["fps"]), k[..., :2], np.nan_to_num(k[..., 2])


def far_from(t, others):
    """True where t has no element of the sorted array `others` within FILL_NEAR_S."""
    if len(others) < 2:
        return np.ones(len(t), bool)
    pos = np.clip(np.searchsorted(others, t), 1, len(others) - 1)
    return np.minimum(np.abs(t - others[pos - 1]), np.abs(t - others[pos])) > FILL_NEAR_S


def merge_joint(j, yolo, mediapipe):
    """Observations of joint j as (time, xy, confidence), sorted by time, in order of preference:
    confident YOLO, confident MediaPipe, then low-confidence guesses of either, which keep a small
    weight. A guess of the current posture beats interpolating from a different posture."""
    tm, xm, cm = mediapipe
    empty = np.zeros(0), np.zeros((0, 2)), np.zeros(0)
    ty, xy, cy = yolo if yolo is not None else (empty[0], np.zeros((0, NUM_JOINTS, 2)), np.zeros((0, NUM_JOINTS)))
    y_ok = cy[:, j] >= YOLO_MIN_CONF
    m_ok = (cm[:, j] >= MP_MIN_VIS) & far_from(tm, ty[y_ok])
    trusted_t = np.sort(np.r_[ty[y_ok], tm[m_ok]])
    y_low = (cy[:, j] >= LOW_MIN_CONF) & ~y_ok & far_from(ty, trusted_t)
    m_low = (cm[:, j] >= LOW_MIN_CONF) & (cm[:, j] < MP_MIN_VIS) & far_from(tm, np.sort(np.r_[trusted_t, ty[y_low]]))
    t = np.r_[ty[y_ok], tm[m_ok], ty[y_low], tm[m_low]]
    pts = np.r_[xy[y_ok, j], xm[m_ok, j], xy[y_low, j], xm[m_low, j]]
    conf = np.r_[cy[y_ok, j], cm[m_ok, j], np.full(y_low.sum(), LOW_WEIGHT), np.full(m_low.sum(), LOW_WEIGHT)]
    order = np.argsort(t)
    return t[order], pts[order], conf[order]


def clean_keypoints(t_grid, offset, A, mediapipe, yolo=None):
    """Keypoints in the reference view on t_grid with per-joint weights. offset: pc = video + offset."""
    Y = np.zeros((len(t_grid), NUM_JOINTS, 2), np.float32)
    W = np.zeros((len(t_grid), NUM_JOINTS), np.float32)
    for j in range(NUM_JOINTS):
        vt, xy, conf = merge_joint(j, yolo, mediapipe)
        if len(vt) < 10:
            continue
        xy = xy @ A[:2, :2].T + A[:2, 2]
        pc_t = vt + offset
        ok = np.ones(len(pc_t), bool)
        for c in range(2):
            ok &= np.abs(xy[:, c] - median_filter(xy[:, c], size=5, mode="nearest")) < MAX_JUMP_PX
        tj = pc_t[ok]
        pos = np.clip(np.searchsorted(tj, t_grid), 1, len(tj) - 1)
        gap = np.minimum(np.abs(t_grid - tj[pos - 1]), np.abs(t_grid - tj[pos]))
        for c in range(2):
            Y[:, j, c] = gaussian_filter1d(np.interp(t_grid, tj, xy[ok, c]), SMOOTH_S * FEATURE_HZ, mode="nearest")
        W[:, j] = np.interp(t_grid, tj, conf[ok]) * (gap < MAX_GAP_S)
    return Y, W


def straighten_standing_legs(Y, W, act):
    """While standing, replace legs that are unreliable or far from under the hips with the session's
    typical straight leg, scaled by torso length. Returns the fraction of leg joints replaced."""
    stand = act == ACTIVITIES.index("stand")
    hips_ok = (W[:, HIPS] > TRUSTED_WEIGHT).all(1) & (W[:, SHOULDERS] > TRUSTED_WEIGHT).all(1)
    torso = np.linalg.norm(Y[:, HIPS].mean(1) - Y[:, SHOULDERS].mean(1), axis=1)
    usable = stand & hips_ok
    replaced = total = 0
    for j, hip in LEG_TO_HIP.items():
        offset = (Y[:, j] - Y[:, hip]) / np.maximum(torso, 1.0)[:, None]
        straight = np.abs(Y[:, j, 0] - Y[:, hip, 0]) < MAX_LEG_LEAN_PX
        good = usable & (W[:, j] > TRUSTED_WEIGHT) & straight
        typical = np.median(offset[good], axis=0)
        bad = usable & ~good
        Y[bad, j] = Y[bad, hip] + typical * torso[bad, None]
        W[bad, j] = LOW_WEIGHT
        replaced += int(bad.sum())
        total += int(usable.sum())
    return replaced / max(total, 1)


def activity_track(labels, t_grid):
    act = np.full(len(t_grid), ACTIVITIES.index("other"), np.int64)
    event = np.full(len(t_grid), -1, np.int64)
    for i, r in enumerate(labels.itertuples()):
        m = (t_grid >= r.pc_start) & (t_grid < r.pc_end)
        act[m] = ACTIVITIES.index(r.activity)
        event[m] = i
    return act, event


def csi_motion(X):
    m = gaussian_filter1d(np.abs(np.diff(X[..., :-1], axis=0)).mean((1, 2)), 3)
    return (m - m.mean()) / m.std()


def pose_motion(mediapipe, step=1.0 / FEATURE_HZ):
    """Motion of the confident joints on a regular video-time grid starting at 0."""
    t, xy, vis = mediapipe
    grid = np.arange(0, t[-1], step)
    speeds = []
    for j in range(NUM_JOINTS):
        ok = vis[:, j] >= MP_MIN_VIS
        if ok.sum() < 10:
            continue
        s = np.abs(np.diff(np.interp(grid, t[ok], xy[ok, j, 1]))) + np.abs(np.diff(np.interp(grid, t[ok], xy[ok, j, 0])))
        speeds.append(s)
    m = gaussian_filter1d(np.mean(speeds, axis=0), 3)
    return (m - m.mean()) / m.std()


def estimate_video_start(csi_m, pose_m, max_shift_s=150.0):
    """CSI start in video time by cross-correlation. Returns seconds, peak, runner-up outside +-5 s."""
    best = []
    for k in range(0, min(int(max_shift_s * FEATURE_HZ), len(pose_m) - 2000)):
        n = min(len(csi_m), len(pose_m) - k)
        best.append(float(np.mean(csi_m[:n] * pose_m[k:k + n])))
    best = np.array(best)
    k = int(best.argmax())
    away = np.abs(np.arange(len(best)) - k) > 5 * FEATURE_HZ
    return k / FEATURE_HZ, float(best[k]), float(best[away].max())


def main():
    out = OUT / "dataset"
    out.mkdir(parents=True, exist_ok=True)
    for s in SESSIONS:
        labels = load_labels(s)
        offset = video_to_pc_offset(labels)
        frames = load_recording(csi_path(s))
        t0 = float(frames.t[0])
        n = int((frames.t[-1] - t0) * FEATURE_HZ)
        X, observed = resample(frames, t0, n)
        t_grid = t0 + (np.arange(n) + 1) / FEATURE_HZ  # features of a bin are known at its end
        mp = load_mediapipe(f"train_0{s}")
        yolo = load_yolo(s)
        Y, W = clean_keypoints(t_grid, offset, camera_matrix(s), mp, yolo)
        act, event = activity_track(labels, t_grid)
        replaced = straighten_standing_legs(Y, W, act)
        np.savez_compressed(out / f"session{s}.npz", X=X, Y=Y, W=W, activity=act, event=event, t=t_grid)
        m = act == ACTIVITIES.index("stand")
        lean = np.abs(Y[m][:, [11, 12], 0] - Y[m][:, HIPS, 0])
        print(f"   standing: legs replaced {replaced:.3f}, ankle-under-hip >80px {(lean > 80).mean():.3f}, "
              f"leg joints with weight {(W[m][:, list(LEG_TO_HIP)] > 0).mean():.3f}; "
              f"all frames, leg joints with weight {(W[:, list(LEG_TO_HIP)] > 0).mean():.3f}")

        agree = np.array([np.nan])
        if yolo is not None:
            i = np.clip(np.searchsorted(mp[0], yolo[0]), 0, len(mp[0]) - 1)
            both = (mp[2][i] > MP_MIN_VIS) & (yolo[2] > YOLO_MIN_CONF) & (np.abs(mp[0][i] - yolo[0]) < 0.06)[:, None]
            agree = np.linalg.norm(mp[1][i] - yolo[1], axis=-1)[both]
        true_start, est = t0 - offset, estimate_video_start(csi_motion(X), pose_motion(mp))
        print(f"session {s}: T={n} ({n / FEATURE_HZ:.0f}s) links-observed {observed.mean():.3f} joint-coverage {(W > 0).mean():.3f} "
              f"YOLO-vs-MediaPipe median {np.median(agree):.0f}px yolo={'yes' if yolo is not None else 'no'}")
        print(f"   CSI start in video: labels {true_start:.2f}s, motion-correlation {est[0]:.2f}s (peak {est[1]:.2f}, runner-up {est[2]:.2f})")
        print("   coverage by activity:", {ACTIVITIES[a]: round(float((W[act == a] > 0).mean()), 2) for a in range(len(ACTIVITIES)) if (act == a).any()}, flush=True)

    # Test recording: evaluation only. Its camera view is unknown; it was recorded right after session 5.
    if not (DATA / "pose" / "test_01_pose.npy").exists():
        print("test: data/pose/test_01_pose.npy not found, keeping any existing test.npz", flush=True)
        return
    frames = load_recording(TEST_RECORDING)
    t0 = float(frames.t[0])
    n = int((frames.t[-1] - t0) * FEATURE_HZ)
    X, observed = resample(frames, t0, n)
    t_grid = t0 + (np.arange(n) + 1) / FEATURE_HZ
    mp = load_mediapipe("test_01")
    start, peak, runner = estimate_video_start(csi_motion(X), pose_motion(mp))
    Y, W = clean_keypoints(t_grid, t0 - start, camera_matrix(5), mp)
    np.savez_compressed(out / "test.npz", X=X, Y=Y, W=W, t=t_grid, video_start=start, sync_peak=peak, sync_runner=runner)
    print(f"test: T={n} ({n / FEATURE_HZ:.0f}s) links-observed {observed.mean():.3f} joint-coverage {(W > 0).mean():.3f} "
          f"pose span {mp[0][-1]:.0f}s, CSI start in video {start:.2f}s (peak {peak:.2f}, runner-up {runner:.2f})", flush=True)


if __name__ == "__main__":
    main()
