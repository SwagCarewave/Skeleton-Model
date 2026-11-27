"""On-site adaptation: fine-tune a trained model with a voice-guided recording made on the day.

The recording has no video, so its labels come from the voice cues (events.csv: marker, server_ts)
and only the activity head is trained on it directly; the pose is pulled toward the mean training pose
of the same activity (standing or lying) so the skeleton follows the decision. Training sessions keep
being mixed in so nothing already learned is forgotten.

  python scripts/adapt.py --raw data/csi/adapt_01_raw.bin --events outputs/live/adapt_01_events.csv --name v6_adapt
"""
import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from csipose.calibration import recording_offset
from csipose.csi_format import load_recording
from csipose.features import FEATURE_HZ, resample
from csipose.metrics import FALL_HOLD_FRAMES, FALL_THRESHOLD, evaluate_arrays, predict_session
from csipose.model import WINDOW, load_checkpoint, save_checkpoint
from csipose.sessions import ACTIVITIES, OUT

IGNORE = -100
A = {c: i for i, c in enumerate(ACTIVITIES)}
LOSS_FRAMES = 12


def cue_labels(kind, dur):
    """(start_s, end_s, activity) pieces inside one voice cue, measured from the cue.
    Movement starts ~1.5-2 s after a cue (speech + reaction); measured on adapt_01 from the motion energy."""
    if kind in ("stand", "side"):
        return [(2.0, dur, "stand")]
    if kind == "go":                       # two steps along the line
        return [(1.8, dur, "walk")]
    if kind == "fall":                     # drop at ~1.5-3.5 s, then on the floor
        return [(1.5, 3.5, "fall"), (4.5, dur, "lie")]
    if kind in ("fallen", "slowlying"):
        return [(0.0, dur, "lie")]
    if kind == "lie":                      # walk to the mat and lie down, then still
        return [(10.0, dur, "lie")]
    if kind == "slowlie":                  # counting to five while lying down
        return [(3.0, dur, "slow_lie")]
    if kind == "getup":                    # ~4 s to get up, then walk back to the centre
        return [(2.5, 6.0, "other"), (6.5, dur, "walk")]
    if kind == "walk":
        return [(2.0, dur, "walk")]
    if kind == "walkstop":
        return [(3.0, dur, "stand")]
    if kind == "enter":                    # walking into the area
        return [(2.0, dur, "walk")]
    if kind == "liehere":                  # lying down on the spot after two steps, then still
        return [(5.0, dur, "lie")]
    return []


def cue_presence(kind, dur):
    """(start_s, end_s, present) inside one cue for the person-in-area detector; None = not used."""
    if kind.startswith("out") or kind.startswith("empty"):
        return (3.0, dur, 0)
    if kind.startswith("leave") or kind in ("ready", "end", "stop"):
        return None
    if kind == "enter":
        return (3.0, dur, 1)
    return (0.0, dur, 1)


def build_day(raw, events_csv, empty_override=None):
    frames = load_recording(raw)
    t0 = float(frames.t[0])
    n = int((frames.t[-1] - t0) * FEATURE_HZ)
    X, _ = resample(frames, t0, n)
    ev = [(r["marker"], float(r["server_ts"])) for r in csv.DictReader(open(events_csv, encoding="utf-8"))]
    act = np.full(n, IGNORE, np.int64)
    rep = np.zeros(n, np.int64)
    pres = np.full(n, -1, np.int64)
    for (name, ts), (_, nxt) in zip(ev, ev[1:]):
        kind = re.sub(r"_?[a-z]?\d+$", "", name)
        kind = re.sub(r"_e$", "", kind)
        m = re.search(r"(\d+)$", name)
        dur = nxt - ts
        r_ = int(m.group(1)) if m else 0
        for a, b, c in cue_labels(kind, dur):
            i, j = int((ts + a - t0) * FEATURE_HZ), int((ts + min(b, dur) - t0) * FEATURE_HZ)
            act[max(i, 0):max(j, 0)] = A[c]
            rep[max(i, 0):max(j, 0)] = r_
        pp = cue_presence(kind, dur)
        if pp:
            i, j = int((ts + pp[0] - t0) * FEATURE_HZ), int((ts + min(pp[1], dur) - t0) * FEATURE_HZ)
            pres[max(i, 0):max(j, 0)] = pp[2]
            rep[max(i, 0):max(j, 0)] = np.where(rep[max(i, 0):max(j, 0)] == 0, r_, rep[max(i, 0):max(j, 0)])
    # empty room: the stillest 100 s before the plan started (the person was outside the room)
    ready = int((ev[0][1] - t0) * FEATURE_HZ)
    motion = np.abs(np.diff(X, axis=0)).mean(axis=(1, 2))
    span = int(100 * FEATURE_HZ)
    marks = dict(ev)
    if empty_override:
        a, b = (int(float(v) * FEATURE_HZ) for v in empty_override.split(":"))
    elif "empty_1" in marks:               # the server calibrated on the 120 s after this cue
        nxt = min([ts for _, ts in ev if ts > marks["empty_1"]] or [marks["empty_1"] + 118])
        a = int((marks["empty_1"] - t0) * FEATURE_HZ); b = a + int(min(118.0, nxt - marks["empty_1"] - 2) * FEATURE_HZ)
    else:
        c = np.convolve(motion[:max(ready - int(10 * FEATURE_HZ), span + 1)], np.ones(span) / span, "valid")
        a = int(np.argmin(c)); b = a + span
    offset = X[a:b].mean(0)
    info = {"seconds": round(n / FEATURE_HZ, 1), "empty_window_s": [round(a / FEATURE_HZ, 1), round(b / FEATURE_HZ, 1)],
            "plan_start_s": round(ready / FEATURE_HZ, 1), "empty_motion": round(float(motion[a:b].mean()), 4),
            "plan_motion": round(float(motion[ready:].mean()), 4),
            "labelled_frames": {c: int((act == i).sum()) for c, i in A.items()}}
    info["presence_frames"] = {"absent": int((pres == 0).sum()), "present": int((pres == 1).sum())}
    return X - offset[None], act, rep, info, pres


def day_report(model, X, act, mask):
    _, probs = predict_session(model, X)
    pred = probs.argmax(1)
    out = {}
    for c, i in A.items():
        sel = mask & (act == i)
        if sel.any():
            out[c] = {"frames": int(sel.sum()), "recall": round(float((pred[sel] == i).mean()), 3)}
    run, alarms, alarm_at = 0, 0, []
    for k, p in enumerate(probs[:, A["fall"]]):
        run = run + 1 if p > FALL_THRESHOLD else 0
        if run == FALL_HOLD_FRAMES and mask[k]:
            alarms += 1; alarm_at.append(int(act[k]))
    out["fall_alarms"] = {"total": alarms, "during_fall_or_lie": sum(a in (A["fall"], A["lie"]) for a in alarm_at)}
    low = np.isin(pred, [A["lie"], A["slow_lie"], A["fall"]])
    up_sel = mask & np.isin(act, [A["stand"], A["walk"]])
    lie_sel = mask & (act == A["lie"])
    out["upright_called_low"] = round(float(low[up_sel].mean()), 3) if up_sel.any() else None
    out["lie_called_upright"] = round(float(np.isin(pred[lie_sel], [A["stand"], A["walk"]]).mean()), 3) if lie_sel.any() else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--events", required=True)
    ap.add_argument("--base", default=str(OUT / "runs" / "v5_drift" / "model.pt"))
    ap.add_argument("--name", default="v6_adapt")
    ap.add_argument("--holdout-rep", type=int, default=3, help="repetition kept out for checking (0 = train on all)")
    ap.add_argument("--empty", help="empty-room window in seconds from the start, a:b (default: found automatically)")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--day-share", type=float, default=0.5)
    ap.add_argument("--pose-weight", type=float, default=0.3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--slow-lie-boost", type=float, default=3.0)
    ap.add_argument("--height-weight", type=float, default=0.0,
                    help="penalty for low-posture probability on standing/walking frames and the reverse")
    a = ap.parse_args()
    torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(a.threads)

    model, ckpt = load_checkpoint(a.base)
    args = ckpt["args"]
    parts = [build_day(r, e, a.empty if k == 0 else None)
             for k, (r, e) in enumerate(zip(a.raw.split(","), a.events.split(",")))]
    info = {"recordings": [p_[3] for p_ in parts]}
    xs, acts, reps, press = [], [], [], []
    for X_, act_, rep_, _, pres_ in parts:
        act_, pres_ = act_.copy(), pres_.copy()
        if xs:                                   # windows must not reach back into the previous recording
            act_[:WINDOW] = IGNORE; pres_[:WINDOW] = -1
        xs.append(X_); acts.append(act_); reps.append(rep_); press.append(pres_)
    Xd, act_d, rep_d, pres_d = np.concatenate(xs), np.concatenate(acts), np.concatenate(reps), np.concatenate(press)
    print("day", json.dumps(info), flush=True)
    hold = (rep_d == a.holdout_rep) if a.holdout_rep else np.zeros(len(act_d), bool)
    train_mask = (act_d != IGNORE) & ~hold
    check_mask = (act_d != IGNORE) & hold

    sess = {}
    for s in args["train"] + [args["val"]]:
        z = np.load(OUT / "dataset" / f"session{s}.npz")
        d = {k: z[k] for k in ("X", "Y", "W", "activity", "event", "t")}
        d["X"] = d["X"] - recording_offset(d["X"], args)
        sess[s] = d
    tr = args["train"]
    # mean training pose per activity: the pose target for the day's standing and lying frames
    Yc = np.concatenate([sess[s]["Y"] for s in tr]); Wc = np.concatenate([sess[s]["W"] for s in tr])
    Ac = np.concatenate([sess[s]["activity"] for s in tr])
    mean_pose = {}
    for c in ("stand", "lie"):
        m = Ac == A[c]; w = Wc[m][..., None]
        mean_pose[A[c]] = (Yc[m] * w).sum(0) / np.maximum(w.sum(0), 1e-3)
    del Yc, Wc, Ac
    Yd = np.zeros((len(act_d), *model.pose_mean.shape), np.float32)
    Wd = np.zeros((len(act_d), model.pose_mean.shape[0]), np.float32)
    for i, p in mean_pose.items():
        Yd[act_d == i] = p; Wd[act_d == i] = a.pose_weight

    boost = np.array([{"stand": 2.0, "walk": 1.0, "fall": 6.0, "lie": 1.5, "slow_lie": a.slow_lie_boost, "other": 0.5}[c] for c in ACTIVITIES])
    s_index, s_w = [], []
    counts = np.bincount(np.concatenate([sess[s]["activity"] for s in tr]), minlength=len(ACTIVITIES))
    for s in tr:
        ends = np.arange(WINDOW, len(sess[s]["activity"]))
        s_index.append(np.stack([np.full(len(ends), s), ends], 1))
        s_w.append(boost[sess[s]["activity"][ends]] / counts[sess[s]["activity"][ends]])
    s_index = np.concatenate(s_index); s_w = np.concatenate(s_w); s_w /= s_w.sum()
    d_ends = np.where(train_mask)[0]; d_ends = d_ends[d_ends >= WINDOW]
    dc = np.bincount(act_d[d_ends], minlength=len(ACTIVITIES))
    d_w = boost[act_d[d_ends]] / np.maximum(dc[act_d[d_ends]], 1); d_w /= d_w.sum()

    T = {s: {k: torch.from_numpy(sess[s][k]) for k in ("X", "Y", "W", "activity")} for s in tr}
    T["day"] = {"X": torch.from_numpy(Xd.astype(np.float32)), "Y": torch.from_numpy(Yd), "W": torch.from_numpy(Wd),
                "activity": torch.from_numpy(np.where(train_mask, act_d, IGNORE))}
    stand_i = A["stand"]
    means = [sess[s]["X"][sess[s]["activity"] == stand_i].mean(0) for s in args.get("drift_sessions") or tr]
    drift = torch.tensor(np.stack([m1 - m2 for i, m1 in enumerate(means) for m2 in means[i + 1:]]) / model.feat_std.numpy(),
                         dtype=torch.float32)
    class_w = torch.tensor(np.sqrt(boost), dtype=torch.float32)

    def batch():
        nd = int(a.batch * a.day_share)
        picks = [("day", int(e)) for e in np.random.choice(d_ends, nd, p=d_w)]
        picks += [(int(s), int(e)) for s, e in s_index[np.random.choice(len(s_index), a.batch - nd, p=s_w)]]
        xs, ys, ws, acts = [], [], [], []
        for key, end in picks:
            d = T[key]
            xs.append(d["X"][end - WINDOW:end]); ys.append(d["Y"][end - WINDOW:end])
            ws.append(d["W"][end - WINDOW:end]); acts.append(d["activity"][end - WINDOW:end])
        return torch.stack(xs), torch.stack(ys), torch.stack(ws), torch.stack(acts)

    run_dir = OUT / "runs" / a.name; run_dir.mkdir(parents=True, exist_ok=True)
    report = {"day": info, "before": {"day_check": day_report(model, Xd, act_d, check_mask if check_mask.any() else train_mask)}}
    v = sess[args["val"]]
    pose, probs = predict_session(model, v["X"]); r = evaluate_arrays(pose, probs, v, model.pose_mean.numpy())
    report["before"]["val_session"] = r["overall"]
    print("before", json.dumps(report["before"]), flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs * a.steps)
    t_start = time.time(); best = None
    for epoch in range(a.epochs):
        model.train(); tot = 0.0
        for _ in range(a.steps):
            x, y, wt, act = batch()
            x = model.normalize(x)
            x = x + torch.randn(x.shape[0], 1, *x.shape[2:]) * args["noise"] + torch.randn_like(x) * args["noise"] * 0.25
            pick = drift[torch.randint(len(drift), (x.shape[0],))]
            x = x + pick[:, None] * (torch.rand(x.shape[0], 1, 1, 1) * 2 - 1) * args["drift_aug"]
            x = x * (torch.rand(x.shape[0], 1, x.shape[2], 1) > args["link_drop"])
            pose, logits = model(x)
            pose, logits = pose[:, -LOSS_FRAMES:], logits[:, -LOSS_FRAMES:]
            y, wt, act = y[:, -LOSS_FRAMES:], wt[:, -LOSS_FRAMES:], act[:, -LOSS_FRAMES:]
            safe = act.clamp(min=0)
            sw = class_w[safe][..., None] * (act >= 0)[..., None]
            err = F.smooth_l1_loss(pose / model.pose_std, y / model.pose_std, beta=0.3, reduction="none").sum(-1)
            loss_pose = (err * wt * sw).sum() / ((wt * sw).sum() + 1e-6)
            loss_act = F.cross_entropy(logits.reshape(-1, len(ACTIVITIES)), act.reshape(-1), weight=class_w, ignore_index=IGNORE)
            p = logits.softmax(-1)
            lying, walking = (act == A["lie"]).float(), (act == A["walk"]).float()
            loss_conf = (p[..., A["walk"]] * lying).sum() / (lying.sum() + 1) + (p[..., A["lie"]] * walking).sum() / (walking.sum() + 1)
            upright = ((act == A["stand"]) | (act == A["walk"])).float()
            p_low = p[..., A["lie"]] + p[..., A["slow_lie"]] + p[..., A["fall"]]
            loss_height = (p_low * upright).sum() / (upright.sum() + 1) + ((p[..., A["stand"]] + p[..., A["walk"]]) * lying).sum() / (lying.sum() + 1)
            loss = loss_pose + args["act_weight"] * (loss_act + args.get("confusion_weight", 0) * loss_conf
                                                     + a.height_weight * loss_height)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step(); sched.step()
            tot += loss.item()
        model.eval()
        dc_ = day_report(model, Xd, act_d, check_mask if check_mask.any() else train_mask)
        pose, probs = predict_session(model, v["X"]); r = evaluate_arrays(pose, probs, v, model.pose_mean.numpy())
        recalls = [dc_[c]["recall"] for c in ("stand", "walk", "lie", "fall", "slow_lie") if c in dc_]
        score = float(np.mean(recalls)) - 0.1 * (dc_["fall_alarms"]["total"] - dc_["fall_alarms"]["during_fall_or_lie"]) \
            + 0.5 * r["overall"]["macro_f1"] - (dc_["upright_called_low"] or 0) - (dc_["lie_called_upright"] or 0)
        print(f"epoch {epoch + 1}/{a.epochs} loss {tot / a.steps:.4f} t={time.time() - t_start:.0f}s day {json.dumps(dc_)} "
              f"val MPJPE {r['overall']['mpjpe_px']} F1 {r['overall']['macro_f1']} score {score:.3f}", flush=True)
        if best is None or score > best[0]:
            best = (score, epoch + 1, dc_, r["overall"])
            save_checkpoint(model, run_dir / "model.pt", args={**args, "adapt": vars(a), "norm": "empty"}, epoch=epoch + 1)
    report["after"] = {"epoch": best[1], "day_check": best[2], "val_session": best[3]}
    report["presence"] = fit_presence(Xd, pres_d, hold, run_dir)
    json.dump(report, open(run_dir / "result.json", "w"), indent=1)
    print("BEST", json.dumps(report["after"]), flush=True)


PRESENCE_AVG_SEC = 0.5


def presence_features(X, avg_sec=PRESENCE_AVG_SEC):
    """Per-link distance from the empty-room baseline, causal mean over avg_sec (same as the server)."""
    d = np.abs(X).mean(axis=2)                                   # X is already baseline-subtracted
    k = max(1, int(round(avg_sec * FEATURE_HZ)))
    c = np.cumsum(np.vstack([np.zeros((1, d.shape[1])), d]), axis=0)
    out = np.empty_like(d)
    for t in range(len(d)):
        lo = max(0, t + 1 - k)
        out[t] = (c[t + 1] - c[lo]) / (t + 1 - lo)
    return out


def fit_presence(X, pres, hold, run_dir):
    """Logistic regression 'someone inside the area' on per-link baseline distance."""
    from sklearn.linear_model import LogisticRegression
    F_ = presence_features(X)
    lab = (pres >= 0)
    tr, te = lab & ~hold, lab & hold
    if not te.any():
        te = tr
    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(F_[tr], pres[tr])
    prob = clf.predict_proba(F_)[:, 1]

    def rates(mask):
        y, p = pres[mask], prob[mask] >= 0.5
        return {"absent_frames": int((y == 0).sum()), "present_frames": int((y == 1).sum()),
                "absent_correct": round(float((~p[y == 0]).mean()), 3) if (y == 0).any() else None,
                "present_correct": round(float(p[y == 1].mean()), 3) if (y == 1).any() else None}
    mean_score = F_.mean(1)
    thr = {}
    for t in (0.04, 0.06, 0.08, 0.10, 0.12):
        y = pres[te]; p = mean_score[te] >= t
        thr[str(t)] = {"absent_correct": round(float((~p[y == 0]).mean()), 3), "present_correct": round(float(p[y == 1].mean()), 3)}
    res = {"model": {"weights": [round(float(w), 5) for w in clf.coef_[0]], "bias": round(float(clf.intercept_[0]), 5),
                     "avg_sec": PRESENCE_AVG_SEC},
           "train": rates(tr), "check": rates(te), "mean_score_threshold_check": thr,
           "mean_score_by_label": {k: [round(float(np.percentile(mean_score[pres == v], q)), 4) for q in (5, 50, 95)]
                                   for k, v in (("absent", 0), ("present", 1)) if (pres == v).any()}}
    json.dump(res, open(run_dir / "presence.json", "w"), indent=1)
    print("PRESENCE", json.dumps({k: v for k, v in res.items() if k != "model"}), flush=True)
    return {k: v for k, v in res.items() if k != "model"}


if __name__ == "__main__":
    main()
