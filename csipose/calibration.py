"""The per-recording shift subtracted from the features before they reach the model.

  calib   the first 10 s of the recording, with a person standing still (v1-v3)
  empty   an empty-room recording of the same day: only the room and the boards' state is removed
"""
from functools import lru_cache

import numpy as np

from .csi_format import load_recording
from .features import FEATURE_HZ, resample

CALIB_S = 10.0


@lru_cache(maxsize=8)
def empty_room_baseline(path):
    """Mean feature vector (links, features) of an empty-room recording."""
    frames = load_recording(path)
    n = int((frames.t[-1] - frames.t[0]) * FEATURE_HZ)
    X, _ = resample(frames, float(frames.t[0]), n)
    return X.mean(0)


def recording_offset(X, args, empty_file=None):
    """Shift for a whole recording X (T, links, features), following the model's training args.
    empty_file overrides the empty-room recording named in args (use the one from the same day)."""
    mode = args.get("norm", "calib")
    if mode == "empty":
        return empty_room_baseline(str(empty_file or args["empty_file"]))[None]
    if mode == "global":
        return np.zeros((1, *X.shape[1:]), np.float32)
    if mode == "session":
        return X.mean(0, keepdims=True)
    return X[:int(CALIB_S * FEATURE_HZ)].mean(0, keepdims=True)
