"""Copy a trained run into the team server repository (CareWave-Motion-State) as models/pose/<name>/.

  python scripts/export_server_model.py --run v7_venue --name csipose_tcn_v7_venue \
      --server ../CareWave-Motion-State --title "ESP 6대 전신 13관절 + 행동 6종 (TCN v7_venue 전시장 적응)"

The manifest starts from the v5 manifest already on the server (same features, links, joints and
classes). The weights' sha256 is updated, and when the run has presence.json (made by adapt.py)
its learned person-in-area weights are written to "presence" with a 1 s hold and threshold 0.5.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True, help="folder under outputs/runs")
ap.add_argument("--name", required=True, help="model folder name on the server")
ap.add_argument("--server", required=True, help="path to a CareWave-Motion-State checkout")
ap.add_argument("--title", required=True)
ap.add_argument("--template", default="csipose_tcn_v5_drift")
a = ap.parse_args()

run = Path(__file__).resolve().parent.parent / "outputs" / "runs" / a.run
dst = Path(a.server) / "models" / "pose" / a.name
dst.mkdir(parents=True, exist_ok=True)
shutil.copy(run / "model.pt", dst / "model.pt")
m = json.loads((Path(a.server) / "models" / "pose" / a.template / "manifest.json").read_text(encoding="utf-8"))
m["name"], m["title"] = a.name, a.title
m["source"] = f"SwagCarewave/Skeleton-Model outputs/runs/{a.run}/model.pt"
m["weights"] = [{"file": "model.pt", "sha256": hashlib.sha256((dst / "model.pt").read_bytes()).hexdigest()}]
if (run / "presence.json").exists():
    p = json.loads((run / "presence.json").read_text(encoding="utf-8"))["model"]
    m["presence"] = {"weights": p["weights"], "bias": p["bias"], "avg_sec": p["avg_sec"], "absent_sec": 1.0, "threshold": 0.5}
(dst / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
print(dst, m["weights"][0]["sha256"])
