#!/usr/bin/env python3
"""Issue additive FIFO qualification v2 receipts with exact module parameters."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "runs/monolith-architecture-intelligence-v1/source-expansion"
PAIRS = {
    "pulp-fifo-pair-v1": {
        "generic": {"DATA_WIDTH": 32, "DATA_DEPTH": 8},
        "v3": {"FALL_THROUGH": False, "DATA_WIDTH": 32, "DEPTH": 8},
    },
    "zprize-pulp-fifo-d1-v1": {
        "zprize": {"DATA_t": "logic [31:0]", "DEPTH": 1,
                   "RESET": True, "SYNC_RESET": False},
        "pulp": {"FALL_THROUGH": False, "DATA_WIDTH": 32, "DEPTH": 1},
    },
}
EXPECTED_DECLARATIONS = {
    ("pulp-fifo-pair-v1", "generic"): ("DATA_WIDTH", "DATA_DEPTH"),
    ("pulp-fifo-pair-v1", "v3"): ("FALL_THROUGH", "DATA_WIDTH", "DEPTH"),
    ("zprize-pulp-fifo-d1-v1", "zprize"): ("DATA_t", "DEPTH", "RESET", "SYNC_RESET"),
    ("zprize-pulp-fifo-d1-v1", "pulp"): ("FALL_THROUGH", "DATA_WIDTH", "DEPTH"),
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ref(path: Path) -> dict:
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)}


def save(path: Path, value: dict) -> None:
    body = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text() != body:
            raise FileExistsError(f"Refusing to overwrite changed qualification: {path}")
    else:
        path.write_text(body)


def main() -> None:
    for pair, corrected in PAIRS.items():
        root = BASE / pair
        old_path = root / "qualification-v1/result.json"
        old = json.loads(old_path.read_text())
        out = root / "qualification-v2"
        out.mkdir(exist_ok=True)
        new = deepcopy(old)
        new["protocol"] = old["protocol"] + "-exact-parameters-v2"
        new["supersedes"] = ref(old_path)
        new["provenance_correction"] = (
            "The v1 source manifests mixed common contract settings with upstream module parameters. "
            "This additive receipt lists exact elaborated module parameters. Hardware outputs, graphs, "
            "proofs, timing, and performance labels are unchanged."
        )
        for name, parameters in corrected.items():
            old_manifest_path = root / "qualification-v1" / f"source-manifest-{name}.json"
            original = json.loads(old_manifest_path.read_text())
            upstream = ROOT / original["files"][0]["path"]
            body = upstream.read_text()
            for key in EXPECTED_DECLARATIONS[(pair, name)]:
                if f"{key}" not in body.split("module", 1)[-1][:2300]:
                    raise ValueError(f"Expected module parameter {key} missing in {upstream}")
            amended = deepcopy(original)
            amended["configuration"]["parameters"] = parameters
            amended["source_manifest_correction"] = ref(old_manifest_path)
            amended["configuration"]["contract_settings"] = (
                {"flush_i": False, "testmode_i": False} if name in ("v3", "pulp")
                else {"test_mode_i": False} if name == "generic" else {}
            )
            target = out / f"source-manifest-{name}.json"
            save(target, amended)
            new["candidates"][name]["source_manifest"] = ref(target)
        new["reproduction_command"] = (
            "./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/correct_fifo_source_manifests_v1.py"
        )
        save(out / "result.json", new)
    print(json.dumps({"status": "corrected", "pair_count": len(PAIRS),
                      "manifest_count": sum(map(len, PAIRS.values()))}, sort_keys=True))


if __name__ == "__main__":
    main()
