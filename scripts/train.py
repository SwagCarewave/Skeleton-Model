"""Step 4: train.

  --train 1 2 3 4 --val 5   train on sessions 1-4; keep the epoch that scores best on session 5
  --holdout N               (older protocol) train on the other sessions, evaluate on N at the end
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from csipose.calibration import recording_offset
from csipose.metrics import evaluate_arrays, predict_session
from csipose.model import WINDOW, CsiPoseNet, save_checkpoint
from csipose.sessions import ACTIVITIES, OUT, SESSIONS

# Sampling and loss emphasis for the activities the project cares about.
CLASS_BOOST = {"stand": 2.0, "walk": 1.0, "fall": 6.0, "lie": 1.5, "slow_lie": 3.0, "other": 0.5}
CALIB_S = 10.0
LOSS_FRAMES = 12  # the loss covers the last frames of each window


def load_session(s):
    z = np.load(OUT / "dataset" / f"session{s}.npz")
    return {k: z[k] for k in ("X", "Y", "W", "activity", "event", "t")}


def session_offset(X, a):
    """Per-session shift of the features; see csipose/calibration.py."""
    return recording_offset(X, vars(a))


def val_score(result):
    """Lower is better: pose error, activity errors, and walking called on a lying body counted twice."""
    o = result["overall"]
    return o["mpjpe_px"] / 100.0 + (1.0 - o["macro_f1"]) + 2.0 * (o["walk_while_lying"] or 0.0) + (o.get("lie_while_walking") or 0.0)


def run(a):
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.set_num_threads(a.threads)
    data = {s: load_session(s) for s in SESSIONS}
    train_ids = a.train or [s for s in SESSIONS if s != a.holdout]
    eval_id = a.val or a.holdout
    assert eval_id not in train_ids, "the validation session must not be trained on"
    for d in data.values():
        d["X"] = d["X"] - session_offset(d["X"], a)

    Xc = np.concatenate([data[s]["X"] for s in train_ids])
    Yc = np.concatenate([data[s]["Y"] for s in train_ids])
    Wc = np.concatenate([data[s]["W"] for s in train_ids])
    model = CsiPoseNet(hidden=a.hidden, dropout=a.dropout, motion_input=a.motion_input, posture_head=a.posture_head)
    model.feat_mean[:] = torch.tensor(Xc.mean(0))
    model.feat_std[:] = torch.tensor(Xc.std(0) + 1e-4)
    w = Wc[..., None]
    pose_mean = (Yc * w).sum(0) / np.maximum(w.sum(0), 1e-3)
    model.pose_mean[:] = torch.tensor(pose_mean, dtype=torch.float32)
    model.pose_std[:] = float(np.sqrt((((Yc - pose_mean) ** 2) * w).sum() / (2 * w.sum())))
    del Xc, Yc, Wc

    # windows are drawn per activity so that rare, short events are seen often enough
    index, weights = [], []
    boost = np.array([CLASS_BOOST[c] for c in ACTIVITIES])
    for s in train_ids:
        act = data[s]["activity"]
        ends = np.arange(WINDOW, len(act))
        counts = np.bincount(np.concatenate([data[k]["activity"] for k in train_ids]), minlength=len(ACTIVITIES))
        index.append(np.stack([np.full(len(ends), s), ends], 1))
        weights.append(boost[act[ends]] / np.maximum(counts[act[ends]], 1))
    index, weights = np.concatenate(index), np.concatenate(weights)
    weights = weights / weights.sum()
    steps = a.steps_per_epoch

    device = "cpu"
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * steps, pct_start=0.1)
    class_w = torch.tensor(np.sqrt(boost), dtype=torch.float32)
    walk_i, lie_i = ACTIVITIES.index("walk"), ACTIVITIES.index("lie")
    # Real baseline drift: how standing still differs between recordings. Lying is a smaller change
    # than this drift, so the model must learn to see it through a shifted baseline.
    drift = None
    if a.drift_aug:
        stand_i = ACTIVITIES.index("stand")
        src = a.drift_sessions or train_ids
        means = [data[s]["X"][data[s]["activity"] == stand_i].mean(0) for s in src]
        vecs = [m1 - m2 for i, m1 in enumerate(means) for m2 in means[i + 1:]]
        drift = torch.tensor(np.stack(vecs) / model.feat_std.numpy(), dtype=torch.float32)
        print(f"[{a.name}] drift augmentation from sessions {src}: {len(vecs)} vectors, up to x{a.drift_aug}", flush=True)
    tensors = {s: {k: torch.from_numpy(data[s][k]) for k in ("X", "Y", "W", "activity")} for s in train_ids}

    def batch():
        chosen = index[np.random.choice(len(index), a.batch, p=weights)]
        xs, ys, ws, acts = [], [], [], []
        for s, end in chosen:
            d, start = tensors[int(s)], end - WINDOW
            xs.append(d["X"][start:end]); ys.append(d["Y"][start:end]); ws.append(d["W"][start:end]); acts.append(d["activity"][start:end])
        return torch.stack(xs), torch.stack(ys), torch.stack(ws), torch.stack(acts)

    name = a.name or f"holdout{a.holdout}"
    run_dir = OUT / "runs" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    best, history = None, []

    def evaluate_now():
        d = data[eval_id]
        pose, probs = predict_session(model, d["X"])
        return evaluate_arrays(pose, probs, d, model.pose_mean.numpy())

    for epoch in range(a.epochs):
        model.train()
        pose_sum = act_sum = conf_sum = 0.0
        for _ in range(steps):
            x, y, wt, act = batch()
            x = model.normalize(x)
            if a.motion_input or a.posture_head:
                # mostly a constant offset per window (like a calibration error): independent noise per
                # frame would look like movement to the motion features
                x = x + torch.randn(x.shape[0], 1, *x.shape[2:]) * a.noise + torch.randn_like(x) * a.noise * 0.25
            else:
                x = x + torch.randn_like(x) * a.noise
            if drift is not None:  # one random drift per window, random size and sign
                pick = drift[torch.randint(len(drift), (x.shape[0],))]
                x = x + pick[:, None] * (torch.rand(x.shape[0], 1, 1, 1) * 2 - 1) * a.drift_aug
            # randomly silence whole links: packet loss happens in live use
            x = x * (torch.rand(x.shape[0], 1, x.shape[2], 1) > a.link_drop)
            pose, logits = model(x)
            pose, logits = pose[:, -LOSS_FRAMES:], logits[:, -LOSS_FRAMES:]
            y, wt, act = y[:, -LOSS_FRAMES:], wt[:, -LOSS_FRAMES:], act[:, -LOSS_FRAMES:]
            sw = class_w[act][..., None]
            err = F.smooth_l1_loss(pose / model.pose_std, y / model.pose_std, beta=0.3, reduction="none").sum(-1)
            loss_pose = (err * wt * sw).sum() / ((wt * sw).sum() + 1e-6)
            loss_act = F.cross_entropy(logits.reshape(-1, len(ACTIVITIES)), act.reshape(-1), weight=class_w)
            # walking and lying still differ in movement and in torso position: penalise mixing them up
            p = logits.softmax(-1)
            lying, walking = (act == lie_i).float(), (act == walk_i).float()
            loss_conf = (p[..., walk_i] * lying).sum() / (lying.sum() + 1) + (p[..., lie_i] * walking).sum() / (walking.sum() + 1)
            loss = loss_pose + a.act_weight * (loss_act + a.confusion_weight * loss_conf)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            pose_sum += loss_pose.item(); act_sum += loss_act.item(); conf_sum += loss_conf.item()
        msg = (f"[{name}] epoch {epoch + 1}/{a.epochs} pose {pose_sum / steps:.4f} act {act_sum / steps:.4f} "
               f"walk/lie {conf_sum / steps:.4f} t={time.time() - t_start:.0f}s")
        if a.val and ((epoch + 1) % a.val_every == 0 or epoch + 1 == a.epochs):
            r = evaluate_now()
            score = val_score(r)
            history.append({"epoch": epoch + 1, "score": round(score, 4), **r["overall"]})
            msg += (f" | val MPJPE {r['overall']['mpjpe_px']} macro-F1 {r['overall']['macro_f1']} "
                    f"walk-while-lying {r['overall']['walk_while_lying']} score {score:.3f}")
            if best is None or score < best[0]:
                best = (score, epoch + 1, r)
                save_checkpoint(model, run_dir / "model.pt", args=vars(a), epoch=epoch + 1)
                msg += " *best*"
        elif not a.val:
            save_checkpoint(model, run_dir / "model.pt", args=vars(a), epoch=epoch + 1)
        print(msg, flush=True)

    result = {}
    if a.val:
        result = best[2]
        print(f"[{name}] BEST epoch {best[1]} VAL " + json.dumps(result["overall"]), flush=True)
    elif a.holdout:
        result = evaluate_now()
        print(f"[{name}] RESULT " + json.dumps(result["overall"]), flush=True)
    json.dump({"args": vars(a), "result": result, "best_epoch": best[1] if best else a.epochs, "val_history": history,
               "seconds": time.time() - t_start}, open(run_dir / "result.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", type=int, default=0)
    ap.add_argument("--train", type=int, nargs="*", help="sessions to train on")
    ap.add_argument("--val", type=int, default=0, help="validation session for choosing the epoch")
    ap.add_argument("--val-every", type=int, default=2)
    ap.add_argument("--motion-input", action="store_true")
    ap.add_argument("--posture-head", action="store_true")
    ap.add_argument("--confusion-weight", type=float, default=0.0)
    ap.add_argument("--name")
    ap.add_argument("--norm", default="calib", choices=["global", "session", "calib", "empty"])
    ap.add_argument("--empty-file", help="with --norm empty: empty-room recording of the training day")
    ap.add_argument("--drift-aug", type=float, default=0.0, help="add real between-recording drift, up to this many times")
    ap.add_argument("--drift-sessions", type=int, nargs="*", help="sessions whose differences define the drift (default: train)")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--steps-per-epoch", type=int, default=200)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--noise", type=float, default=0.1)
    ap.add_argument("--link-drop", type=float, default=0.05)
    ap.add_argument("--act-weight", type=float, default=0.3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    run(ap.parse_args())
