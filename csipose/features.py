"""CSI frames -> fixed-rate feature tensor. Used identically offline and in real time."""
import numpy as np

from .csi_format import CsiFrames, NUM_LINKS, NUM_SUBCARRIERS

FEATURE_HZ = 20.0
SUBCARRIER_GROUP = 4
NUM_GROUPS = NUM_SUBCARRIERS // SUBCARRIER_GROUP
# per link: normalised amplitude per subcarrier group, plus one RSSI channel
NUM_FEATURES = NUM_GROUPS + 1
GOOD_KIND = 6


def frame_features(csi, rssi):
    """(N, 56) complex, (N,) rssi -> (N, NUM_FEATURES).

    Each frame is divided by its own mean amplitude, which removes the receiver's automatic
    gain changes. The overall level is kept separately through RSSI.
    """
    amp = np.abs(csi)
    amp = amp / np.maximum(amp.mean(axis=1, keepdims=True), 1e-3)
    grouped = amp[:, :NUM_GROUPS * SUBCARRIER_GROUP].reshape(len(amp), NUM_GROUPS, SUBCARRIER_GROUP).mean(axis=2)
    return np.concatenate([grouped, rssi[:, None] / 50.0 + 1.0], axis=1).astype(np.float32)


def resample(frames: CsiFrames, t_start, n_steps):
    """Average the frames of each link in each 1/FEATURE_HZ bin, holding the last value in gaps.

    Returns (n_steps, NUM_LINKS, NUM_FEATURES) and a (n_steps, NUM_LINKS) bool 'observed' mask.
    """
    out = np.zeros((n_steps, NUM_LINKS, NUM_FEATURES), np.float32)
    count = np.zeros((n_steps, NUM_LINKS), np.int32)
    keep = frames.kind == GOOD_KIND
    bins = np.floor((frames.t[keep] - t_start) * FEATURE_HZ).astype(np.int64)
    ok = (bins >= 0) & (bins < n_steps)
    feats = frame_features(frames.csi[keep][ok], frames.rssi[keep][ok])
    bins, links = bins[ok], frames.link[keep][ok]
    np.add.at(out, (bins, links), feats)
    np.add.at(count, (bins, links), 1)
    observed = count > 0
    out[observed] /= count[observed][:, None]
    for li in range(NUM_LINKS):
        idx = np.where(observed[:, li], np.arange(n_steps), -1)
        idx = np.maximum.accumulate(idx)
        have = idx >= 0
        out[have, li] = out[idx[have], li]
        if have.any():
            out[~have, li] = out[np.argmax(have), li]
    return out, observed
