"""Causal temporal convolutional network: CSI window -> skeleton + activity."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .csi_format import NUM_LINKS
from .features import NUM_FEATURES
from .sessions import ACTIVITIES, NUM_JOINTS

WINDOW = 64  # frames at 20 Hz, 3.2 s
SHOULDERS, HIPS = [1, 2], [7, 8]
NUM_POSTURE = 11
SMOOTH_FRAMES = 10


class CausalBlock(nn.Module):
    def __init__(self, ch, dilation, dropout):
        super().__init__()
        self.pad = 2 * dilation
        self.conv1 = nn.Conv1d(ch, ch, 3, dilation=dilation)
        self.conv2 = nn.Conv1d(ch, ch, 1)
        self.norm = nn.GroupNorm(8, ch)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        y = self.conv1(F.pad(x, (self.pad, 0)))
        y = self.drop(F.gelu(self.norm(y)))
        return x + self.conv2(y)


def causal_mean(x, frames=SMOOTH_FRAMES):
    """(B, T) -> (B, T) mean over the current and previous frames."""
    return F.avg_pool1d(F.pad(x[:, None], (frames - 1, 0), mode="replicate"), frames, stride=1)[:, 0]


def frame_diff(x):
    """Change from the previous frame along time (dim 1); zero for the first frame."""
    return torch.cat([torch.zeros_like(x[:, :1]), x[:, 1:] - x[:, :-1]], dim=1)


class CsiPoseNet(nn.Module):
    """motion_input: each link also sees how much its CSI changed since the previous frame.
    posture_head: the activity head also sees the posture and movement of the predicted skeleton
    (torso tilt, body centre, extent, joint speed) and the overall CSI motion, so that a lying,
    still skeleton cannot easily be called walking."""

    def __init__(self, hidden=128, link_dim=12, dropout=0.15, motion_input=False, posture_head=False):
        super().__init__()
        self.motion_input = motion_input
        self.posture_head = posture_head
        link_in = NUM_FEATURES * (2 if motion_input else 1)
        self.link_mlp = nn.Sequential(nn.Linear(link_in, 24), nn.GELU(), nn.Linear(24, link_dim))
        self.link_bias = nn.Parameter(torch.zeros(NUM_LINKS, link_dim))
        self.proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(NUM_LINKS * link_dim, hidden), nn.GELU())
        self.tcn = nn.Sequential(*[CausalBlock(hidden, d, dropout) for d in (1, 2, 4, 8, 16)])
        self.pose = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, NUM_JOINTS * 2))
        act_in = hidden + (NUM_POSTURE if posture_head else 0)
        self.activity = nn.Sequential(nn.Linear(act_in, 64), nn.GELU(), nn.Linear(64, len(ACTIVITIES)))
        self.register_buffer("feat_mean", torch.zeros(NUM_LINKS, NUM_FEATURES))
        self.register_buffer("feat_std", torch.ones(NUM_LINKS, NUM_FEATURES))
        self.register_buffer("pose_mean", torch.zeros(NUM_JOINTS, 2))
        self.register_buffer("pose_std", torch.ones(1))

    def normalize(self, x):
        return (x - self.feat_mean) / self.feat_std

    def posture_features(self, pose, x):
        """(B, T, NUM_POSTURE) from the predicted pose (not back-propagated into) and the input."""
        raw = pose.detach()
        norm = (raw - self.pose_mean) / self.pose_std
        torso = raw[:, :, HIPS].mean(2) - raw[:, :, SHOULDERS].mean(2)
        length = torso.norm(dim=-1, keepdim=True)
        direction = torso / (length + 1e-3)  # (0, 1) upright, (+-1, 0) lying
        speed = frame_diff(raw).norm(dim=-1).mean(-1) / self.pose_std
        motion = frame_diff(x).abs().mean((2, 3))
        return torch.cat([
            direction, length / self.pose_std, norm.mean(2), norm.amax(2) - norm.amin(2),
            speed[..., None], causal_mean(speed)[..., None], motion[..., None], causal_mean(motion)[..., None],
        ], dim=-1)

    def forward(self, x):
        """x: (B, T, links, features), already normalised.
        Returns pose (B, T, joints, 2) in pixels of the reference view and activity logits (B, T, C)."""
        b, t = x.shape[:2]
        inp = torch.cat([x, frame_diff(x).abs()], dim=-1) if self.motion_input else x
        h = self.link_mlp(inp) + self.link_bias
        h = self.proj(h.reshape(b, t, -1)).transpose(1, 2)
        h = self.tcn(h).transpose(1, 2)
        pose = self.pose(h).reshape(b, t, NUM_JOINTS, 2) * self.pose_std + self.pose_mean
        act_in = torch.cat([h, self.posture_features(pose, x)], dim=-1) if self.posture_head else h
        return pose, self.activity(act_in)


def save_checkpoint(model, path, **extra):
    torch.save({"state": model.state_dict(), **extra}, path)


def load_checkpoint(path, map_location="cpu"):
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    args = ckpt.get("args", {})
    model = CsiPoseNet(hidden=args.get("hidden", 128), dropout=args.get("dropout", 0.15),
                       motion_input=args.get("motion_input", False), posture_head=args.get("posture_head", False))
    model.load_state_dict(ckpt["state"])
    model.eval()
    model.norm = args.get("norm", "calib")  # how its input must be calibrated, see calibration.py
    return model, ckpt
