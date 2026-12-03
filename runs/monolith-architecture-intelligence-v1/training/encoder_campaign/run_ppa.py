"""Run the substantial three-seed comparison serially after prerequisite validation."""
import subprocess
import sys
import time
from common import RUN, HERE, read
last = RUN / "training/encoder-structural-mps-v2/D-37/result.json"
while not last.exists(): time.sleep(2)
for arm in ("C", "D"):
    for seed in (11, 23, 37):
        path = RUN / f"training/encoder-structural-mps-{'v2' if arm == 'D' else 'v1'}/{arm}-{seed}/result.json"
        if read(path)["status"] != "completed": raise ValueError("Structural training is incomplete")
preflight = RUN / "training/encoder-backend-preflight-v1/result.json"
if not preflight.exists(): subprocess.run([sys.executable, str(HERE / "preflight_backend.py")], check=True)
if read(preflight)["status"] != "passed": raise ValueError("Full-graph MPS gate failed")
for seed in (11, 23, 37):
    for arm in ("B", "C", "D"):
        out = RUN / f"training/encoder-ppa-mps-v1/{arm}-{seed}"
        subprocess.run([sys.executable, str(HERE / "train_ppa.py"), "--arm", arm, "--seed", str(seed), "--out", str(out)], check=True)
