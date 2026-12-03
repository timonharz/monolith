"""Sequential native-MPS campaign; no overlapping GPU jobs or overwritten experiments."""
import subprocess
import sys
from common import RUN, HERE, read
dataset = RUN / "dataset/encoder-structural-training-v5/manifest.json"
root = RUN / "training/encoder-structural-mps-v1"
for representation, arm in [("old", "C"), ("source", "D")]:
    for seed in (11, 23, 37):
        out = root / f"{arm}-{seed}"
        if (out / "result.json").exists():
            assert read(out / "result.json")["status"] == "completed"
            continue
        if out.exists(): raise ValueError(f"Incomplete run requires explicit recovery: {out}")
        script = HERE / ("train_structure.py" if arm == "C" else "train_structure_v2.py")
        subprocess.run([sys.executable, str(script), "--manifest", str(dataset), "--representation", representation,
                        "--seed", str(seed), "--out", str(out)], check=True)
