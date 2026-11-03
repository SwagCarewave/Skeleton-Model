"""Streaming inference: raw packets in, one skeleton per 50 ms out. No GUI or transport code here."""
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch

from .csi_format import NUM_LINKS, decode_entries, parse_packet
from .features import FEATURE_HZ, NUM_FEATURES, resample
from .metrics import FALL_HOLD_FRAMES, FALL_THRESHOLD
from .model import WINDOW
from .sessions import ACTIVITIES

CALIB_S = 10.0


@dataclass
class PoseOutput:
    t: float                # end of the feature bin this output belongs to
    keypoints: np.ndarray   # (13, 2) pixels in the reference camera view
    probs: np.ndarray       # activity probabilities
    activity: str
    fall_alarm: bool
    links_seen: int         # links with at least one frame in the bin


class StreamingPipeline:
    """Feed packets with push(t, packet), collect finished outputs from drain(now)."""

    def __init__(self, model, smooth=0.35, late_s=0.03, offset=None):
        """offset: a known feature shift (e.g. from an empty-room recording). Without it, the first
        10 s of the stream are the calibration and a person must stand still meanwhile."""
        if getattr(model, "norm", "calib") == "empty" and offset is None:
            raise ValueError("this model (v5) needs offset=empty_room_baseline(<today's empty-room .bin>); "
                             "the 10 s stand-still calibration would give wrong results")
        self.model = model
        self.fixed_offset = offset is not None
        self.smooth = smooth
        self.late_s = late_s  # wait this long after a bin ends for late packets
        self.dt = 1.0 / FEATURE_HZ
        self.t0 = None
        self.next_bin = 0
        self.pending = []
        self.last = np.array(model.feat_mean[None].numpy(), np.float32)[0]
        self.calib = []
        self.calib_frames = int(CALIB_S * FEATURE_HZ)
        self.offset = None if offset is None else np.asarray(offset, np.float32).reshape(self.last.shape)
        self.history = deque(maxlen=WINDOW)
        self.ema = None
        self.fall_run = 0
        self.bins_since_infer = 0

    @property
    def calibrating(self):
        """True until outputs can start: calibration, or filling the first window with a fixed offset."""
        return self.offset is None or (self.fixed_offset and len(self.history) < WINDOW)

    @property
    def calib_progress(self):
        if self.fixed_offset:
            return min(1.0, len(self.history) / WINDOW)
        return min(1.0, len(self.calib) / self.calib_frames)

    def push(self, t, packet):
        for rx, entry in parse_packet(packet):
            if self.t0 is None:
                self.t0 = t
            self.pending.append((t, rx, entry))

    def drain(self, now, behind=False):
        """Process every bin that has fully elapsed at time `now`.

        Only the newest bin runs the model, so a slow machine lowers the output rate instead of
        building up delay. Older bins still update the feature history. `behind` skips the model
        entirely, for a replay that has to catch up with the clock.
        """
        outputs = []
        if self.t0 is None:
            return outputs
        target = int(np.floor((now - self.late_s - self.t0) * FEATURE_HZ))
        while self.next_bin < target:
            out = self._step(self.next_bin, infer=not behind and self.next_bin == target - 1)
            if out is not None:
                outputs.append(out)
            self.next_bin += 1
        return outputs

    def _step(self, b, infer=True):
        start = self.t0 + b * self.dt
        end = start + self.dt
        now_items = [p for p in self.pending if p[0] < end]
        self.pending = [p for p in self.pending if p[0] >= end]
        frames = decode_entries([p[0] for p in now_items], [p[1] for p in now_items], [p[2] for p in now_items])
        feats, observed = resample(frames, start, 1)
        self.last = np.where(observed[0, :, None], feats[0], self.last)
        links_seen = int(observed.sum())

        if self.offset is None:
            self.calib.append(self.last.copy())
            if len(self.calib) >= self.calib_frames:
                self.offset = np.mean(self.calib, axis=0, keepdims=True)[0]
            self.history.append(self.last.copy())
            return None
        self.history.append(self.last.copy())
        self.bins_since_infer += 1
        if not infer or (self.fixed_offset and len(self.history) < WINDOW):
            return None
        window = np.stack(self.history)
        with torch.inference_mode():
            x = self.model.normalize(torch.from_numpy(window - self.offset))[None]
            pose, logits = self.model(x)
        kp = pose[0, -1].numpy()
        probs = logits[0, -1].softmax(-1).numpy()
        self.ema = kp if self.ema is None else self.smooth * kp + (1 - self.smooth) * self.ema
        # counted in bins of time, so the alarm delay does not depend on the output rate
        self.fall_run = self.fall_run + self.bins_since_infer if probs[ACTIVITIES.index("fall")] > FALL_THRESHOLD else 0
        self.bins_since_infer = 0
        return PoseOutput(end, self.ema.copy(), probs, ACTIVITIES[int(probs.argmax())],
                          self.fall_run >= FALL_HOLD_FRAMES, links_seen)
