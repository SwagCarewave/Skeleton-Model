"""Streaming inference: raw packets in, one skeleton per 50 ms out. No GUI or transport code here."""
import struct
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

    def __init__(self, model, smooth=0.35, late_s=0.03, offset=None, calibrate_on_request=False):
        """offset: a known feature shift, e.g. empty_room_baseline(<today's empty-room .bin>).

        Without an offset the pipeline has to calibrate first, and nothing is output until then:
          stand-still models (v3): 10 s with a person standing still; starts at once, or only after
            request_stand_calibration() when calibrate_on_request is True
          empty-room models (v5): waits for request_empty_room(), which gives the person time to
            leave and then measures the empty room
        """
        self.model = model
        self.needs_empty_room = getattr(model, "norm", "calib") == "empty"
        self.fixed_offset = offset is not None
        self.phase = "warmup" if offset is not None else (
            "waiting" if (calibrate_on_request or self.needs_empty_room) else "stand_calib")
        self.phase_until = None      # stream time when the empty-room countdown ends
        self.capture_bins = 0        # length of the empty-room measurement, in bins
        self.capture = []            # features measured so far (stand-still or empty room)
        self.capture_packets = []    # raw packets of the empty room, for saving
        self.smooth = smooth
        self.late_s = late_s  # wait this long after a bin ends for late packets
        self.dt = 1.0 / FEATURE_HZ
        self.t0 = None
        self.next_bin = 0
        self.pending = []
        self.last = np.array(model.feat_mean[None].numpy(), np.float32)[0]
        self.calib_frames = int(CALIB_S * FEATURE_HZ)
        self.offset = None if offset is None else np.asarray(offset, np.float32).reshape(self.last.shape)
        self.last_t = None
        self.links_seen = 0
        self.link_last_seen = np.full(NUM_LINKS, -np.inf)
        self.history = deque(maxlen=WINDOW)
        self.ema = None
        self.fall_run = 0
        self.bins_since_infer = 0

    # ---- calibration control (call these from a key press, a button, a network command ...)

    def request_stand_calibration(self):
        """Stand-still models: start (or redo) the 10 s calibration now. The person should already be
        standing still at the usual spot."""
        if self.needs_empty_room:
            raise ValueError("this model is calibrated with an empty room: use request_empty_room()")
        self.offset, self.capture, self.phase = None, [], "stand_calib"

    def request_empty_room(self, wait_s=30.0, seconds=120.0):
        """Empty-room models: wait_s to leave the room, then measure the empty room for `seconds`."""
        if not self.needs_empty_room:
            raise ValueError("this model calibrates on a person standing still: use request_stand_calibration()")
        self.offset, self.capture, self.capture_packets = None, [], []
        self.capture_bins = int(seconds * FEATURE_HZ)
        self.wait_s = wait_s
        self.phase_until = None  # set from the stream clock at the next time bin
        self.phase = "empty_wait"

    def save_empty_room(self, path):
        """Write the measured empty room as a .bin (same layout as the recordings), for reuse."""
        with open(path, "wb") as f:
            for t, packet in self.capture_packets:
                f.write(struct.pack("<dH", t, len(packet)) + packet)

    def links_recent(self, seconds=1.0):
        """Links heard from in the last `seconds` (a 50 ms bin often misses one or two by chance)."""
        if self.last_t is None:
            return 0
        return int((self.link_last_seen > self.last_t - seconds).sum())

    @property
    def running(self):
        return self.phase == "running"

    @property
    def calibrating(self):
        return not self.running

    def status(self):
        """(message, progress 0..1) while not running."""
        if self.phase == "waiting":
            key = "E, then leave the room" if self.needs_empty_room else "C when standing still at the centre"
            return f"Ready? Press {key}", 0.0
        if self.phase == "empty_wait":
            left = self.wait_s if self.phase_until is None else max(0.0, self.phase_until - (self.last_t or 0))
            return f"Leave the room: empty-room measurement starts in {left:.0f} s", 0.0
        if self.phase == "empty_capture":
            return "Measuring the empty room: stay outside", len(self.capture) / max(self.capture_bins, 1)
        if self.phase == "stand_calib":
            return "Calibrating: stand still", len(self.capture) / self.calib_frames
        if self.phase == "warmup":
            return "Starting", len(self.history) / WINDOW
        return "", 1.0

    @property
    def calib_progress(self):
        return min(1.0, self.status()[1])

    def push(self, t, packet):
        self.last_t = t
        if self.phase == "empty_capture":
            self.capture_packets.append((t, packet))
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
        self.links_seen = links_seen  # also known while waiting or calibrating
        self.link_last_seen[observed[0]] = end

        self.history.append(self.last.copy())
        if self.phase == "empty_wait" and self.phase_until is None:
            self.phase_until = end + self.wait_s
        if self.phase == "empty_wait" and end >= self.phase_until:
            self.phase, self.capture, self.capture_packets = "empty_capture", [], []
        elif self.phase in ("stand_calib", "empty_capture"):
            self.capture.append(self.last.copy())
            done = self.calib_frames if self.phase == "stand_calib" else self.capture_bins
            if len(self.capture) >= done:
                self.offset = np.mean(self.capture, axis=0)
                self.phase = "warmup"
        if self.phase == "warmup" and len(self.history) >= WINDOW:
            self.phase = "running"
        if self.phase != "running":
            return None
        self.bins_since_infer += 1
        if not infer:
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
