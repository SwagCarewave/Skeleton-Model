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
import base64
import json
import socket
import struct
import subprocess
import sys
import threading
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


def draw(background, out, pipeline, latency_ms, note=None):
    img = background.copy()
    scale = VIEW[0] / 1920.0
    if not pipeline.running:
        text, progress = pipeline.status()
        if note:
            text, progress = note, 0
        if progress > 0:
            text += f" ({min(progress, 1.0) * 100:.0f}%)"
        cv2.putText(img, text, (20, 40), 0, 0.8, (0, 200, 255), 2, cv2.LINE_AA)
        if pipeline.running is False and pipeline.phase != "waiting":
            cv2.putText(img, "C: recalibrate (v3)   E: measure empty room (v5)   ESC: quit", (20, 70), 0, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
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


class Speaker:
    """Spoken announcements through Windows speech (Korean voice if installed). Never blocks."""

    SCRIPT = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
              "try { $s.SelectVoiceByHints('NotSet', 'NotSet', 0, [Globalization.CultureInfo]'ko-KR') } catch {}; "
              "$s.Rate = 1; while (($l = [Console]::In.ReadLine()) -ne $null) { "
              "$s.Speak([Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($l))) }")

    def __init__(self, enabled=True):
        self.proc = None
        if enabled and sys.platform == "win32":
            try:
                self.proc = subprocess.Popen(["powershell", "-NoProfile", "-Command", self.SCRIPT], stdin=subprocess.PIPE,
                                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except OSError:
                self.proc = None

    def say(self, text):
        print(f"[{time.strftime('%H:%M:%S')}] (voice) {text}", flush=True)
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.stdin.write(base64.b64encode(text.encode("utf-8")) + b"\n")
                self.proc.stdin.flush()
            except OSError:
                pass

    def close(self):
        if self.proc is not None:
            try:
                self.proc.stdin.close()
                self.proc.wait(timeout=15)
            except (OSError, subprocess.TimeoutExpired):
                self.proc.kill()


class Guide:
    """Voice guidance and the hands-free stand-still calibration.

    Stand-still models (v3): once every link is in (the last board is plugged in), announce, wait
    calib_delay seconds for the person to reach the centre, then calibrate for 10 s.
    Empty-room models (v5): the measurement still starts with E; the voice tells when to come back.
    """

    def __init__(self, pipe, speaker, a):
        self.pipe, self.speaker, self.a = pipe, speaker, a
        self.full_since = None   # stream time since when all links have been seen
        self.calib_at = None     # stream time when the automatic calibration starts
        self.said_ready = False
        self.prev_phase = pipe.phase
        self.low_links_since = None
        self.last_link_warning = -1e9

    def update(self, t):
        pipe, a = self.pipe, self.a
        links = pipe.links_recent(1.0)
        full = links >= a.calib_links
        self.full_since = (self.full_since or t) if full else None
        all_in = self.full_since is not None and t - self.full_since >= 2.0

        if pipe.phase == "waiting" and all_in and not self.said_ready:
            self.said_ready = True
            if pipe.needs_empty_room:
                self.speaker.say("모든 ESP가 연결됐습니다. 준비되면 E 키를 누르고 방에서 나가 주세요.")
            elif a.auto_stand:
                self.calib_at = t + a.calib_delay
                self.speaker.say(f"모든 ESP가 연결됐습니다. {a.calib_delay:.0f}초 후에 보정을 시작합니다. 가운데로 가서 서 주세요.")
        if self.calib_at is not None and pipe.phase == "waiting" and t >= self.calib_at:
            self.calib_at = None
            pipe.request_stand_calibration()

        if pipe.phase != self.prev_phase:
            self.on_phase(self.prev_phase, pipe.phase)
            self.prev_phase = pipe.phase

        if pipe.running:  # a board dropping out silently ruins the input
            low = links < a.calib_links
            self.low_links_since = (self.low_links_since or t) if low else None
            if self.low_links_since is not None and t - self.low_links_since > 3 and t - self.last_link_warning > 30:
                self.last_link_warning = t
                self.speaker.say(f"ESP 연결이 끊겼습니다. 링크 {links}개만 들어옵니다.")

    def note(self, t):
        """Screen text that replaces the pipeline status while waiting for the boards or the countdown."""
        if self.pipe.phase != "waiting":
            return None
        if self.calib_at is not None:
            return f"Calibration starts in {max(0.0, self.calib_at - t):.0f} s: go to the centre and stand still"
        links = self.pipe.links_recent(1.0)
        if links < self.a.calib_links:
            return f"Waiting for the boards: links {links}/30"
        return None

    def on_phase(self, old, new):
        say = self.speaker.say
        if new == "stand_calib":
            say("보정을 시작합니다. 10초 동안 가만히 서 계세요.")
        elif new == "empty_wait":
            say(f"{self.a.empty_wait:.0f}초 안에 방에서 나가 주세요.")
        elif new == "empty_capture":
            say(f"빈 방 측정을 시작합니다. {self.a.empty_seconds / 60:.0f}분 동안 들어오지 마세요.")
        elif old == "stand_calib":
            say("보정이 끝났습니다. 움직이셔도 됩니다.")
        elif old == "empty_capture":
            say("빈 방 측정이 끝났습니다. 들어오셔도 됩니다.")


def start_command_reader():
    """Lines typed in the terminal (c / e + Enter) arrive in the returned list; works without a window."""
    commands = []
    if sys.stdin is None or not sys.stdin.isatty():
        return commands

    def read():
        for line in sys.stdin:
            if line.strip():
                commands.append(line.strip()[0])

    threading.Thread(target=read, daemon=True).start()
    return commands


def handle_key(key, pipe, a):
    key = key.lower()
    try:
        if key == "c":
            pipe.request_stand_calibration()
        elif key == "e":
            pipe.request_empty_room(a.empty_wait, a.empty_seconds)
            pipe.fixed_offset = False
    except ValueError as err:
        print(f"ignored '{key}': {err}", flush=True)


def save_empty_room(pipe, a):
    folder = OUT / "empty_room"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / time.strftime("empty_%Y%m%d_%H%M%S_raw.bin")
    pipe.save_empty_room(path)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay")
    ap.add_argument("--follow", help="a .bin being written by the collector, or the folder it writes into")
    ap.add_argument("--from-start", action="store_true", help="with --follow: read the file from the beginning")
    ap.add_argument("--record", help="with --udp: save the received packets into this folder as one-minute .bin files")
    ap.add_argument("--keep-minutes", type=float, default=10, help="with --record: delete files older than this")
    ap.add_argument("--forward", help="with --udp: host:port to send a copy of every datagram to, e.g. the AWS server")
    ap.add_argument("--empty-room", help="v5: today's empty-room recording (.bin). Without it, press E (or type e + Enter) when ready")
    ap.add_argument("--empty-wait", type=float, default=30, help="v5: seconds to leave the room after pressing E")
    ap.add_argument("--empty-seconds", type=float, default=120, help="v5: length of the empty-room measurement")
    ap.add_argument("--auto-calib", action="store_true",
                    help="v3: calibrate as soon as data arrives instead of waiting for C (always on with --replay)")
    ap.add_argument("--no-auto-stand", dest="auto_stand", action="store_false",
                    help="v3: do not start the calibration by itself once every board is connected (use C instead)")
    ap.add_argument("--calib-delay", type=float, default=10, help="v3: seconds between 'all boards connected' and the calibration")
    ap.add_argument("--calib-links", type=int, default=30, help="links that must be in before the boards count as connected")
    ap.add_argument("--no-voice", action="store_true", help="no spoken announcements")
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
    if ckpt["args"].get("norm") == "empty" and a.empty_room:
        offset = empty_room_baseline(str(Path(a.empty_room).resolve()))
        print(f"empty-room calibration from {a.empty_room}", flush=True)
    pipe = StreamingPipeline(model, late_s=a.late if not a.replay else 0.03, offset=offset,
                             calibrate_on_request=not (a.auto_calib or a.replay))
    commands = start_command_reader()
    announced = None
    speaker = Speaker(enabled=not (a.no_voice or a.replay))
    guide = Guide(pipe, speaker, a)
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
        while commands:  # typed in the terminal: c / e + Enter
            handle_key(commands.pop(0), pipe, a)
        guide.update(t)
        if pipe.phase == "running" and pipe.needs_empty_room and pipe.capture_packets and not pipe.fixed_offset:
            path = save_empty_room(pipe, a)
            pipe.capture_packets = []
            print(f"empty room measured and saved to {path} (reuse it with --empty-room)", flush=True)
        if pipe.phase != announced:
            announced = pipe.phase
            print(f"[{time.strftime('%H:%M:%S')}] {pipe.status()[0] or 'running'}", flush=True)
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
            cv2.imshow("CSI skeleton", draw(background, last_out if pipe.running else None, pipe, step_ms, guide.note(t)))
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            if key != 255:
                handle_key(chr(key), pipe, a)
    speaker.close()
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
