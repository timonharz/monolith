"""Versioned campaign utilities; original experiment modules remain immutable."""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parent
RUN = TRAIN.parent
ROOT = RUN.parents[1]
sys.path.insert(0, str(TRAIN))
sys.path.insert(0, str(ROOT))
from build_n4_verified_v18 import checked, read, ref, save


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def torch_save(path, value):
    import torch
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temp)
    temp.replace(path)
