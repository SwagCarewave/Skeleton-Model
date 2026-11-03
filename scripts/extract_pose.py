"""Step 1: pseudo ground truth. Run a pose detector on the videos, tracking the one subject.

Samples frames sparsely in general and densely around falls and lie-downs. Progress is
saved regularly, and re-running continues from where it stopped.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from csipose.sessions import OUT, SESSIONS, WEIGHTS, load_labels, video_path

BASE_HZ = 5.0
DENSE_HZ = 15.0
DENSE_LABELS = {"fall", "lie_down", "slow_lie"}
DENSE_MARGIN_S = 1.0
TORSO = [5, 6, 11, 12]


def frame_plan(labels, fps, n_frames):
    """Frame indices to process: BASE_HZ everywhere, DENSE_HZ around the fast transitions."""
    dur = n_frames / fps
    times = list(np.arange(0, dur, 1 / BASE_HZ))
    for r in labels[labels.label.isin(DENSE_LABELS)].itertuples():
        times += list(np.arange(max(0, r.video_start_s - DENSE_MARGIN_S), min(dur, r.video_end_s + DENSE_MARGIN_S), 1 / DENSE_HZ))
    start = labels[labels.label == "before_start"].video_end_s.max()  # CSI capture starts here
    idx = np.unique(np.round(np.array(times) * fps).astype(int))
    return idx[(idx < n_frames) & (idx >= int((start - 1) * fps))]


def pick_person(result, last_center, offset):
    """Choose the subject. The operator's hand and phone at the left edge must not win."""
    if result.keypoints is None or len(result.boxes) == 0:
        return None
    boxes = result.boxes.xyxy.cpu().numpy() + np.r_[offset, offset]
    confs = result.boxes.conf.cpu().numpy()
    kps = result.keypoints.data.cpu().numpy().copy()
    kps[..., :2] += offset
    best, best_score = None, -1.0
    for b, c, k in zip(boxes, confs, kps):
        if (k[TORSO, 2] > 0.5).sum() < 2 or (k[:, 2] > 0.3).sum() < 5:
            continue
        if b[0] < 8 and c < 0.8:  # touches the left border: the operator
            continue
        center = (b[:2] + b[2:]) / 2
        score = float(c)
        if last_center is not None:
            score *= np.exp(-np.linalg.norm(center - last_center) / 400.0)
        if score > best_score:
            best, best_score = (b, c, k), score
    return best


def crop_around(box, shape, scale=1.7, min_side=640):
    h, w = shape[:2]
    side = int(max(min_side, max(box[2] - box[0], box[3] - box[1]) * scale))
    side = min(side, h, w)
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    x0 = int(np.clip(cx - side / 2, 0, w - side))
    y0 = int(np.clip(cy - side / 2, 0, h - side))
    return x0, y0, side


def low_postures_only(plan, labels, fps):
    """Keep frames near falling and lying, where MediaPipe alone has poor coverage."""
    t = plan / fps
    keep = np.zeros(len(plan), bool)
    for r in labels[labels.label.isin(DENSE_LABELS | {"lie"})].itertuples():
        keep |= (t >= r.video_start_s - DENSE_MARGIN_S) & (t < r.video_end_s + DENSE_MARGIN_S)
    return plan[keep]


def process(session, model, crop_imgsz, full_imgsz, max_frames=None, debug_dir=None, low_only=False):
    labels = load_labels(session)
    cap = cv2.VideoCapture(str(video_path(session)))
    fps, n_frames = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    plan = frame_plan(labels, fps, n_frames)
    if low_only:
        plan = low_postures_only(plan, labels, fps)
    out_path = OUT / "pose_raw" / f"session{session}.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    frames, kps, boxes, last_box, miss = [], [], [], None, 0
    if out_path.exists():
        with np.load(out_path) as z:  # must be closed, or Windows refuses to replace the file later
            frames, kps, boxes = list(z["frame"]), list(z["kps"]), list(z["box"])
        valid = [b for b in boxes if not np.isnan(b[0])]
        last_box = valid[-1][:4] if valid else None
    done = set(int(f) for f in frames)
    todo = [int(f) for f in plan if int(f) not in done]
    if max_frames:
        todo = todo[:max_frames]
    print(f"session {session}: {len(plan)} planned, {len(done)} done, {len(todo)} to do", flush=True)
    if not todo:
        return

    def save():
        order = np.argsort(frames)
        tmp = out_path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, frame=np.array(frames)[order], kps=np.array(kps)[order],
                            box=np.array(boxes)[order], fps=fps)
        tmp.replace(out_path)

    pos, stop = todo[0], todo[-1]
    cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
    want = set(todo)
    since_save = 0
    while pos <= stop:
        if pos not in want:
            cap.grab()
            pos += 1
            continue
        ok, img = cap.read()
        if not ok:
            break
        found = None
        if last_box is not None and miss < 8:
            x0, y0, side = crop_around(last_box, img.shape)
            res = model.predict(img[y0:y0 + side, x0:x0 + side], imgsz=crop_imgsz, conf=0.2, verbose=False, device="cpu")[0]
            found = pick_person(res, (last_box[:2] + last_box[2:]) / 2, np.array([x0, y0], np.float32))
        if found is None:
            res = model.predict(img, imgsz=full_imgsz, conf=0.2, verbose=False, device="cpu")[0]
            last_c = None if last_box is None else (last_box[:2] + last_box[2:]) / 2
            found = pick_person(res, last_c, np.zeros(2, np.float32))
        if found is None:
            miss += 1
            kps.append(np.full((17, 3), np.nan, np.float32))
            boxes.append(np.full(5, np.nan, np.float32))
        else:
            miss = 0
            last_box = found[0]
            kps.append(found[2].astype(np.float32))
            boxes.append(np.r_[found[0], found[1]].astype(np.float32))
        frames.append(pos)
        if debug_dir is not None and len(frames) % 25 == 0:
            cv2.imwrite(str(Path(debug_dir) / f"s{session}_{pos:06d}.jpg"), cv2.resize(res.plot(), (640, 640)))
        since_save += 1
        if since_save >= 200:
            save()
            since_save = 0
            print(f"session {session}: {len(frames)}/{len(plan)}", flush=True)
        pos += 1
    save()
    print(f"session {session}: finished, {len(frames)} frames, missing {int(np.isnan(np.array(boxes)[:, 0]).sum())}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", type=int, nargs="*", default=list(SESSIONS))
    ap.add_argument("--model", default="yolo11s-pose.pt")
    ap.add_argument("--crop-imgsz", type=int, default=416)
    ap.add_argument("--full-imgsz", type=int, default=640)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--debug-dir")
    ap.add_argument("--low-only", action="store_true", help="only frames near falling and lying")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    model = YOLO(str(WEIGHTS / a.model))
    for s in a.sessions:
        process(s, model, a.crop_imgsz, a.full_imgsz, a.max_frames, a.debug_dir, a.low_only)


if __name__ == "__main__":
    main()
