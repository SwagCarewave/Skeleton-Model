"""Step 2: the camera was moved between sessions (and is static within each one).

Estimates one similarity transform per session into the reference view (session 1). The camera
also translated, so walls and foreground need different transforms. Only the mid-field scenery,
at about the subject's depth, is used. Features are pooled over many frames of each video.
Also saves weights/reference_view.jpg, a median image of session 1 without people.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from csipose.sessions import OUT, SESSIONS, WEIGHTS, video_path

NUM_FRAMES = 24
WIDTH = 960  # registration runs at half resolution


def sample_frames(session, count):
    cap = cv2.VideoCapture(str(video_path(session)))
    fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for t in np.linspace(0.05, 0.97, count) * n / fps:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, img = cap.read()
        if ok:
            out.append(img)
    return out


def midfield_mask(h, w):
    m = np.zeros((h, w), np.uint8)
    m[int(h * 0.50):int(h * 0.82), int(w * 0.14):] = 255
    return m


def features(frames, sift):
    points, descriptors = [], []
    for img in frames:
        g = cv2.cvtColor(cv2.resize(img, (WIDTH, WIDTH * img.shape[0] // img.shape[1])), cv2.COLOR_BGR2GRAY)
        kp, de = sift.detectAndCompute(g, midfield_mask(*g.shape))
        points.append(np.float32([k.pt for k in kp]))
        descriptors.append(de)
    return points, descriptors


def main():
    cv2.setNumThreads(2)
    sift = cv2.SIFT_create(1500)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    out_dir = OUT / "camera"
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_frames = sample_frames(1, NUM_FRAMES)
    reference = np.median(np.stack([cv2.resize(f, (960, 540)) for f in ref_frames]), axis=0).astype(np.uint8)
    WEIGHTS.mkdir(exist_ok=True)
    cv2.imwrite(str(WEIGHTS / "reference_view.jpg"), reference)
    ref_pts, ref_des = features(ref_frames, sift)
    ref_pts, ref_des = np.concatenate(ref_pts), np.concatenate(ref_des)
    scale_up = ref_frames[0].shape[1] / WIDTH

    tiles = []
    for s in SESSIONS:
        frames = ref_frames if s == 1 else sample_frames(s, NUM_FRAMES)
        src, dst = [], []
        pts, des = features(frames, sift)
        for p, d in zip(pts, des):
            for m in matcher.knnMatch(d, ref_des, k=2):
                if len(m) == 2 and m[0].distance < 0.75 * m[1].distance:
                    src.append(p[m[0].queryIdx])
                    dst.append(ref_pts[m[0].trainIdx])
        src, dst = np.float32(src), np.float32(dst)
        A, inl = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=2.5, maxIters=20000, confidence=0.999)
        A[:, 2] *= scale_up
        if s == 1:
            A = np.array([[1, 0, 0], [0, 1, 0]], np.float64)  # the reference itself
        np.savez(out_dir / f"session{s}.npz", A=A, inliers=int(inl.sum()), matches=len(src))
        print(f"session {s}: scale {np.hypot(A[0, 0], A[1, 0]):.3f} rot {np.degrees(np.arctan2(A[1, 0], A[0, 0])):+.2f} "
              f"dx {A[0, 2]:+.1f} dy {A[1, 2]:+.1f} inliers {int(inl.sum())}/{len(src)}", flush=True)
        warped = cv2.warpAffine(frames[len(frames) // 2], A, (1920, 1080))
        tiles.append(cv2.addWeighted(reference, 0.5, cv2.resize(warped, (960, 540)), 0.5, 0))
    while len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(out_dir / "overlay.jpg"), np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]))


if __name__ == "__main__":
    main()
