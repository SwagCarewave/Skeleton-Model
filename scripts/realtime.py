"""Step 5: live demo.

  Live, next to an existing collector:  python scripts/realtime.py --follow <the .bin it is writing, or its folder>
  Replay a recording in real time:      python scripts/realtime.py --replay data/csi/23_test_01_raw.bin
  Listen for live packets on UDP:       python scripts/realtime.py --udp 5005 --record outputs/live.bin
  Send a recording to that port:        python scripts/realtime.py --send data/csi/23_test_01_raw.bin --udp 5005

--follow reads the file the collecting program is writing, so the collector keeps running and keeps
recording; nothing about the ESP side changes. A UDP datagram must contain one raw packet
(magic 0xC5B7...), the part after [pc_time][length] in a .bin.
The first 10 seconds calibrate: the subject should stand still in the room.
"""
import argparse
import json
import socket
import struct
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from csipose.calibration import empty_room_baseline
from csipose.csi_format import MAGIC, iter_file_packets
from csipose.model import load_checkpoint
from csipose.realtime import StreamingPipeline
from csipose.sessions import OUT, ROOT
from csipose.video import to_h264

BONES = [(1, 3), (3, 5), (2, 4), (4, 6), (1, 2), (1, 7), (2, 8), (7, 8), (7, 9), (9, 11), (8, 10), (10, 12), (0, 1), (0, 2)]
VIEW = (960, 540)
COLORS = {"stand": (120, 200, 90), "walk": (220, 170, 60), "fall": (40, 40, 240), "lie": (200, 90, 200),
          "slow_lie": (40, 170, 240), "other": (150, 150, 150)}


def draw(background, out, pipeline, latency_ms):
    img = background.copy()
    scale = VIEW[0] / 1920.0
    if pipeline.calibrating:
        text = "Starting" if pipeline.fixed_offset else "Calibrating: stand still"
        cv2.putText(img, f"{text} ({pipeline.calib_progress * 100:.0f}%)", (20, 40), 0, 0.9, (0, 200, 255), 2)
        return img
    if out is None:
        return img
    color = COLORS[out.activity]
    pts = (out.keypoints * scale).astype(int)
    for a, b in BONES:
        cv2.line(img, tuple(pts[a]), tuple(pts[b]), color, 3, cv2.LINE_AA)
    for p in pts:
        cv2.circle(img, tuple(p), 4, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.putText(img, f"{out.activity} {out.probs.max() * 100:.0f}%", (20, 40), 0, 1.0, color, 2, cv2.LINE_AA)
    cv2.putText(img, f"links {out.links_seen}/30  inference {latency_ms:.1f} ms", (20, 70), 0, 0.6, (230, 230, 230), 1, cv2.LINE_AA)
    if out.fall_alarm:
        cv2.rectangle(img, (0, 0), (VIEW[0] - 1, VIEW[1] - 1), (0, 0, 255), 10)
        cv2.putText(img, "FALL DETECTED", (VIEW[0] // 2 - 170, 60), 0, 1.4, (0, 0, 255), 3, cv2.LINE_AA)
    return img


def send_udp(path, port, speed):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1 << 22)
    start = base = None
    n = 0
    for t, packet in iter_file_packets(path):
        if start is None:
            start, base = time.perf_counter(), t
        wait = (t - base) / speed - (time.perf_counter() - start)
        if wait > 0:
            time.sleep(wait)
        sock.sendto(packet, ("127.0.0.1", port))
        n += 1
    print(f"sent {n} packets", flush=True)


def replay_stream(path, speed):
    """Yields (time, packet or None), pacing by the recorded times when speed > 0."""
    start = base = None
    for t, packet in iter_file_packets(path):
        if start is None:
            start, base = time.perf_counter(), t
        if speed > 0:
            wait = (t - base) / speed - (time.perf_counter() - start)
            if wait > 0:
                time.sleep(wait)
        yield t, packet


class RollingRecorder:
    """Saves received packets in one-minute .bin files and deletes files older than keep_minutes."""

    def __init__(self, folder, keep_minutes):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.keep_s = keep_minutes * 60.0
        self.file, self.file_start = None, 0.0

    def write(self, data):
        now = time.time()
        if self.file is None or now - self.file_start >= 60.0:
            self.close()
            self.file_start = now
            self.file = open(self.folder / time.strftime("live_%Y%m%d_%H%M%S_raw.bin"), "ab")
            for old in self.folder.glob("live_*_raw.bin"):
                if now - old.stat().st_mtime > self.keep_s:
                    old.unlink(missing_ok=True)
        self.file.write(data)

    def close(self):
        if self.file is not None:
            self.file.close()
            self.file = None


def udp_stream(port, idle_timeout, recorder=None, forward=None):
    """forward: (host, port) that receives a copy of every datagram, unchanged (e.g. a server)."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 24)
    sock.bind(("0.0.0.0", port))
    sock.settimeout(0.02)
    fwd_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if forward else None
    last = time.time()
    while True:
        try:
            packet, _ = sock.recvfrom(4096)
            last = time.time()
            if fwd_sock is not None:
                try:
                    fwd_sock.sendto(packet, forward)
                except OSError:
                    pass  # the local model must keep running if the server is unreachable
            if recorder is not None:  # same layout as the training recordings
                recorder.write(struct.pack("<dH", last, len(packet)) + packet)
            yield last, packet
        except socket.timeout:
            if idle_timeout and time.time() - last > idle_timeout:
                return
            yield time.time(), None


def newest_recording(path):
    path = Path(path)
    if path.is_dir():
        files = sorted(path.glob("*.bin"), key=lambda p: p.stat().st_mtime)
        if not files:
            raise SystemExit(f"no .bin file in {path}")
        return files[-1]
    return path


def find_record_start(buf, start=0):
    """Offset of the next [pc_time][length][0xC5B7...] record header in buf, or -1."""
    i = buf.find(MAGIC, start + 10)
    while i >= 0:
        t, length = struct.unpack_from("<dH", buf, i - 10)
        if 1.5e9 < t < 2.2e9 and 8 <= length <= 4096:
            return i - 10
        i = buf.find(MAGIC, i + 1)
    return -1


def follow_stream(path, from_start, idle_timeout):
    """Read a .bin that another program is still writing. Times come from that program's records,
    exactly like the training data. Starts at the end of the file unless from_start."""
    path = newest_recording(path)
    print(f"following {path}", flush=True)
    f = open(path, "rb")
    if not from_start:
        f.seek(0, 2)
    buf, synced, last = b"", from_start, time.time()
    while True:
        chunk = f.read()
        if chunk:
            buf += chunk
            last = time.time()
        if not synced:  # we joined in the middle of a record
            s = find_record_start(buf)
            if s < 0:
                buf = buf[-16:]
            else:
                buf, synced = buf[s:], True
        produced = False
        while synced and len(buf) >= 10:
            t, length = struct.unpack_from("<dH", buf, 0)
            if not (1.5e9 < t < 2.2e9 and length <= 4096):
                synced = False  # corrupt record: look for the next header
                buf = buf[1:]
                break
            if len(buf) < 10 + length:
                break
            yield t, buf[10:10 + length]
            buf = buf[10 + length:]
            produced = True
        if not produced:
            if idle_timeout and time.time() - last > idle_timeout:
                return
            time.sleep(0.005)
            yield time.time(), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay")
    ap.add_argument("--follow", help="a .bin being written by the collector, or the folder it writes into")
    ap.add_argument("--from-start", action="store_true", help="with --follow: read the file from the beginning")
    ap.add_argument("--record", help="with --udp: save the received packets into this folder as one-minute .bin files")
    ap.add_argument("--keep-minutes", type=float, default=10, help="with --record: delete files older than this")
    ap.add_argument("--forward", help="with --udp: host:port to send a copy of every datagram to, e.g. the AWS server")
    ap.add_argument("--empty-room", help="for an empty-room calibrated model (v4): today's empty-room recording (.bin)")
    ap.add_argument("--late", type=float, default=0.1, help="seconds to wait for late packets before a time bin is used")
    ap.add_argument("--send")
    ap.add_argument("--udp", type=int)
    ap.add_argument("--speed", type=float, default=1.0, help="replay speed; 0 = as fast as possible")
    ap.add_argument("--model", default=str(OUT / "runs" / "v5_drift" / "model.pt"))
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--save-video")
    ap.add_argument("--save-json")
    ap.add_argument("--seconds", type=float)
    ap.add_argument("--idle-timeout", type=float, default=0)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()

    if a.send:
        send_udp(a.send, a.udp, a.speed or 1.0)
        return

    torch.set_num_threads(a.threads)
    model, ckpt = load_checkpoint(a.model)
    offset = None
    if ckpt["args"].get("norm") == "empty":
        if not a.empty_room:
            raise SystemExit("this model is calibrated with an empty room: give today's empty-room .bin with --empty-room")
        offset = empty_room_baseline(str(Path(a.empty_room).resolve()))
        print(f"empty-room calibration from {a.empty_room}", flush=True)
    pipe = StreamingPipeline(model, late_s=a.late if not a.replay else 0.03, offset=offset)
    bg_path = ROOT / "weights" / "reference_view.jpg"
    bg = cv2.imread(str(bg_path)) if bg_path.exists() else None
    background = cv2.resize(bg, VIEW) if bg is not None else np.full((VIEW[1], VIEW[0], 3), 40, np.uint8)
    writer = cv2.VideoWriter(a.save_video, cv2.VideoWriter_fourcc(*"mp4v"), 20, VIEW) if a.save_video else None

    recorder = RollingRecorder(a.record, a.keep_minutes) if a.record else None
    if a.replay:
        source = replay_stream(a.replay, a.speed)
    elif a.follow:
        source = follow_stream(a.follow, a.from_start, a.idle_timeout)
    else:
        forward = None
        if a.forward:
            host, port = a.forward.rsplit(":", 1)
            forward = (host, int(port))
        source = udp_stream(a.udp, a.idle_timeout, recorder, forward)
    latencies, delays, log = [], [], []
    last_out, n_alarm, first_t = None, 0, None
    wall_start, last_draw, max_behind = None, 0.0, 0.0
    for t, packet in source:
        if packet is not None:
            pipe.push(t, packet)
        first_t = first_t or t
        wall_start = wall_start or time.perf_counter()
        if a.seconds and t - first_t > a.seconds:
            break
        t0 = time.perf_counter()
        behind = 0.0
        if a.replay and a.speed > 0:  # is the loop keeping up with the wall clock?
            behind = (t0 - wall_start) - (t - first_t) / a.speed
            max_behind = max(max_behind, behind)
        outs = pipe.drain(t, behind=behind > 0.1)
        if not outs and not (pipe.calibrating and t0 - last_draw > 0.1):
            continue
        last_draw = t0
        step_ms = (time.perf_counter() - t0) * 1000 / max(len(outs), 1)
        for out in outs:
            latencies.append(step_ms)
            delays.append((time.time() if a.follow or a.udp else t) - out.t)
            n_alarm += out.fall_alarm
            last_out = out
            if a.save_json:
                log.append({"t": out.t, "activity": out.activity, "alarm": bool(out.fall_alarm),
                            "kp": np.round(out.keypoints, 1).tolist(), "probs": np.round(out.probs, 3).tolist()})
            if writer is not None:
                writer.write(draw(background, out, pipe, step_ms))
        if not a.no_window:
            cv2.imshow("CSI skeleton", draw(background, last_out, pipe, step_ms))
            if cv2.waitKey(1) & 0xFF == 27:
                break
    if recorder is not None:
        recorder.close()
    if writer is not None:
        writer.release()
        to_h264(a.save_video)
    if not a.no_window:
        cv2.destroyAllWindows()
    if a.save_json:
        json.dump(log, open(a.save_json, "w"))
    if latencies:
        lat = np.array(latencies); d = np.array(delays)
        print(f"outputs {len(lat)}, inference ms mean {lat.mean():.1f} p99 {np.percentile(lat, 99):.1f}, "
              f"output delay after bin end ms mean {d.mean() * 1000:.0f} p99 {np.percentile(d, 99) * 1000:.0f}, "
              f"alarm frames {n_alarm}, replay fell behind by at most {max_behind:.2f} s", flush=True)
    else:
        print("no outputs: no packets, or calibration did not finish", flush=True)


if __name__ == "__main__":
    main()
