"""Voice-guided recording on the team server: starts an observation session, does the empty-room
calibration, speaks the plan, then stops the session and downloads the raw .bin.

  python scripts/guided_session.py --plan plans/venue_adapt.csv --out outputs/live/venue_01 \
      --raw data/csi/venue_01_raw.bin --model csipose_tcn_v5_drift

Writes <out>_events.csv (marker, server_ts) used by scripts/adapt.py, and <out>_outputs.txt
(the server's live predictions during the session). The plan's 'ready' and 'empty_1' rows are
replaced by the calibration step: the server averages the 120 s after POST /api/pose/calibration.
"""
import argparse
import csv
import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from realtime import Speaker

ap = argparse.ArgumentParser()
ap.add_argument("--plan", required=True)
ap.add_argument("--out", required=True, help="prefix for _events.csv and _outputs.txt")
ap.add_argument("--raw", required=True, help="where to save the downloaded recording")
ap.add_argument("--model", default="csipose_tcn_v5_drift")
ap.add_argument("--api", default="https://api.leewatertrue.site")
a = ap.parse_args()


def api(method, path, body=None):
    req = urllib.request.Request(a.api + path, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
        return json.loads(data) if r.headers.get_content_type() == "application/json" else data


log = open(a.out + "_outputs.txt", "w", encoding="utf-8")
events, marker, done, clock = [], ["setup"], threading.Event(), {"offset": 0.0}


def mark(name):
    marker[0] = name
    events.append((name, time.time() + clock["offset"]))


def watch():
    last = None
    while not done.is_set():
        try:
            t0 = time.time(); l = api("GET", "/api/pose/latest")["latest"]
            if l and l["ts"] != last:
                last = l["ts"]; clock["offset"] = l["ts"] - (t0 + time.time()) / 2 + 0.1
                log.write(f"{l['ts']:.2f} [{marker[0]:12s}] {l['action']['code']:8s} {l['posture']['code']:9s} "
                          + " ".join(f"{k}={v:.2f}" for k, v in l["probabilities"].items())
                          + f" alarm={l['fall_alarm']} present={l.get('person_present')} pscore={l.get('presence_score')}\n")
                log.flush()
        except Exception as e:
            log.write(f"err {e}\n")
        time.sleep(0.3)


sp = Speaker()
assert a.model in [m["name"] for m in api("GET", "/api/pose/models")], "model not on the server"
for s in api("GET", "/api/sessions?status=running"):
    api("POST", f"/api/sessions/{s['id']}/stop")
sid = api("POST", "/api/sessions")["id"]
threading.Thread(target=watch, daemon=True).start()
api("PUT", "/api/pose/models/active", {"name": a.model})
mark("ready"); sp.say("녹화를 시작합니다. 측정 영역 밖으로 나가 주세요. 15초 후에 빈 방 측정을 시작합니다."); time.sleep(15)
mark("empty_1"); api("POST", "/api/pose/calibration")
sp.say("빈 방 측정을 시작합니다. 2분 동안 영역 안에 들어오지 마세요.")
t_start, said = time.time(), False
while True:
    time.sleep(2)
    c = api("GET", "/api/pose/status").get("calibration") or {}
    if not said and time.time() - t_start > 60:
        sp.say("1분 남았습니다."); said = True
    if (c and not c.get("active")) or time.time() - t_start > 200:
        break
for row in csv.DictReader(open(a.plan, encoding="utf-8")):
    if row["marker"] in ("ready", "empty_1"):
        continue
    mark(row["marker"]); sp.say(row["say"]); time.sleep(float(row["seconds"]))
mark("stop"); time.sleep(2); done.set()
with open(a.out + "_events.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["marker", "server_ts"]); w.writerows(events)
api("POST", f"/api/sessions/{sid}/stop"); time.sleep(3)
data = api("GET", f"/api/sessions/{sid}/recording/csv")   # must be fetched within 5 minutes of stopping
Path(a.raw).write_bytes(data); print("saved", a.raw, len(data), "bytes", flush=True)
sp.say("모두 끝났습니다."); time.sleep(4); sp.close()
