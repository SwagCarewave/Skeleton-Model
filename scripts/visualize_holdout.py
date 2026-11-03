"""Draw CSI-predicted skeletons on the real video of a held-out session.

Green = prediction from CSI only. Orange = video pose reference. The prediction lives in the
reference camera view and is mapped back to this session's view for drawing.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from csipose.calibration import recording_offset
from csipose.metrics import predict_session
from csipose.model import load_checkpoint
from csipose.sessions import ACTIVITIES, OUT, load_labels, video_path, video_to_pc_offset
from csipose.video import to_h264

BONES = [(1, 3), (3, 5), (2, 4), (4, 6), (1, 2), (1, 7), (2, 8), (7, 8), (7, 9), (9, 11), (8, 10), (10, 12), (0, 1), (0, 2)]


def to_session_view(points, A):
    R, t = A[:2, :2], A[:2, 2]
    return (points - t) @ np.linalg.inv(R).T


def draw(img, pts, color, thick):
    p = pts.astype(int)
    for a, b in BONES:
        cv2.line(img, tuple(p[a]), tuple(p[b]), color, thick, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", type=int, default=5)
    ap.add_argument("--run", default="fold5")
    ap.add_argument("--out", required=True)
    ap.add_argument("--video", help="also write an mp4 of the whole session here")
    a = ap.parse_args()
    torch.set_num_threads(2)

    model, ckpt = load_checkpoint(OUT / "runs" / a.run / "model.pt")
    z = np.load(OUT / "dataset" / f"session{a.session}.npz")
    X = z["X"] - recording_offset(z["X"], ckpt["args"])
    pose, probs = predict_session(model, X)
    A = np.load(OUT / "camera" / f"session{a.session}.npz")["A"]
    labels = load_labels(a.session)
    offset = video_to_pc_offset(labels)
    t, Y, W = z["t"], z["Y"], z["W"]
    cap = cv2.VideoCapture(str(video_path(a.session)))

    def panel(vt, title):
        i = int(np.clip(np.searchsorted(t, vt + offset), 0, len(t) - 1))
        cap.set(cv2.CAP_PROP_POS_MSEC, vt * 1000)
        ok, img = cap.read()
        draw(img, to_session_view(pose[i], A), (0, 255, 0), 8)
        draw(img, to_session_view(Y[i], A), (0, 140, 255), 4)
        cv2.putText(img, f"{title} t={vt:.1f}s pred={ACTIVITIES[int(probs[i].argmax())]}", (20, 80), 0, 1.9, (255, 0, 0), 5, cv2.LINE_AA)
        return cv2.resize(img, (640, 360))

    def nth(label, k):
        return labels[labels.label == label].iloc[k]

    tiles = []
    r = nth("stand", 3); tiles.append(panel((r.video_start_s + r.video_end_s) / 2, "stand"))
    r = nth("walk", 1); tiles.append(panel(r.video_start_s + 5, "walk"))
    r = nth("walk", 2); tiles.append(panel(r.video_start_s + 9, "walk"))
    r = nth("lie", 2); tiles.append(panel((r.video_start_s + r.video_end_s) / 2, "lie"))
    r = nth("fall", 1)
    for q, name in ((-0.5, "before fall"), (0.35, "falling"), (0.75, "falling"), (1.0, "fall end")):
        tiles.append(panel(r.video_start_s + q * (r.video_end_s - r.video_start_s) if q > 0 else r.video_start_s + q, name))
    r = nth("slow_lie", 2)
    for q in (0.1, 0.4, 0.7, 1.0):
        tiles.append(panel(r.video_start_s + q * (r.video_end_s - r.video_start_s), "slow_lie"))
    cv2.imwrite(a.out, np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))

    if a.video:
        fps = 10
        writer = cv2.VideoWriter(a.video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (960, 540))
        cap.set(cv2.CAP_PROP_POS_MSEC, (t[0] - offset) * 1000)
        step = int(round(cap.get(cv2.CAP_PROP_FPS) / fps))
        n = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        while n < total:
            ok, img = cap.read()
            if not ok:
                break
            n += 1
            if n % step:
                continue
            vt = n / cap.get(cv2.CAP_PROP_FPS)
            i = int(np.clip(np.searchsorted(t, vt + offset), 0, len(t) - 1))
            draw(img, to_session_view(pose[i], A), (0, 255, 0), 8)
            draw(img, to_session_view(Y[i], A), (0, 140, 255), 4)
            cv2.putText(img, f"pred:{ACTIVITIES[int(probs[i].argmax())]}  true: {ACTIVITIES[int(z['activity'][i])]}", (20, 80), 0, 2, (255, 0, 0), 5, cv2.LINE_AA)
            writer.write(cv2.resize(img, (960, 540)))
        writer.release()
        to_h264(a.video)


if __name__ == "__main__":
    main()
