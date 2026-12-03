"""Three source-aware seeds after explicit missing-geometry handling."""
import subprocess
import sys
from common import RUN, HERE
dataset = RUN / "dataset/encoder-structural-training-v5/manifest.json"
for seed in (11, 23, 37):
    out = RUN / f"training/encoder-structural-mps-v2/D-{seed}"
    subprocess.run([sys.executable, str(HERE / "train_structure_v3.py"), "--manifest", str(dataset),
                    "--representation", "source", "--seed", str(seed), "--out", str(out)], check=True)
