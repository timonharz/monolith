"""Resume completed arms and preserve the active legacy fit; then use exact faster D execution."""
import subprocess
import sys
import time
from common import RUN, HERE, read
while not (RUN / "training/encoder-ppa-mps-v1/C-11/result.json").exists(): time.sleep(2)
for path in ("encoder-backend-preflight-v1/result.json", "encoder-dense-preflight-v1/result.json"):
    if read(RUN / "training" / path)["status"] != "passed": raise ValueError("Full-graph MPS gate failed")
for seed in (11, 23, 37):
    for arm in ("B", "C", "D"):
        out = RUN / f"training/encoder-ppa-mps-v1/{arm}-{seed}"
        if (out / "result.json").exists():
            if read(out / "result.json")["status"] != "completed": raise ValueError("Invalid completed arm")
            continue
        if out.exists(): raise ValueError("Incomplete run requires explicit recovery")
        script = HERE / ("train_ppa_v2.py" if arm == "D" else "train_ppa.py")
        subprocess.run([sys.executable, str(script), "--arm", arm, "--seed", str(seed), "--out", str(out)], check=True)
