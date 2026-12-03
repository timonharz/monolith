#!/usr/bin/env python3
"""Replay pinned arbiter proofs into new directories and compare formal models."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[4]
RUN = Path(__file__).resolve().parent
SBY = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite/bin/sby"

JOBS = [
    ("pair", RUN, "arbiter_pair.sby", "proof-v3", "provenance-replay-pair-v1",
     "PASS", ["arbiter_pair_miter.sv", "sources.f", "arbiter_pair.sby"]),
    ("protocol", RUN, "protocol.sby", "protocol-proof-v1",
     "provenance-replay-protocol-v1", "PASS",
     ["arbiter_protocol_miter.sv", "protocol.f", "protocol.sby"]),
    ("cover", RUN, "protocol-cover.sby", "protocol-cover-v1",
     "provenance-replay-cover-v1", "PASS",
     ["arbiter_protocol_cover.sv", "protocol-cover.f", "protocol-cover.sby"]),
    ("mutant", RUN, "mutant.sby", "mutation-control-v1",
     "provenance-replay-mutant-v1", "FAIL",
     ["arbiter_pair_mutant.sv", "mutant.f", "mutant.sby"]),
]
for name in ("ppc", "tree"):
    base = RUN / "candidates" / name
    JOBS.append((
        f"{name}_source_to_map", base, "source-map-miter.sby",
        "source-map-miter-proof-v1", "provenance-replay-source-map-v1", "PASS",
        ["source_map_miter.v", "source-map-sources.f", "source-map-miter.sby",
         "synthesis/mapped.v"],
    ))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ref(path: Path) -> dict:
    path = path.resolve()
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)}


def main() -> None:
    if not SBY.is_file():
        raise FileNotFoundError(SBY)
    out = RUN / "proof-provenance-replay-v1"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite proof replay: {out}")
    out.mkdir()
    results = {}
    for label, base, config, original, replay, expected, materials in JOBS:
        original_dir = base / original
        replay_dir = base / replay
        if replay_dir.exists():
            if label != "pair":
                raise FileExistsError(f"Unexpected existing replay: {replay_dir}")
            code = 0
        else:
            process = subprocess.run(
                [str(SBY), "-d", replay, config], cwd=base,
                capture_output=True, text=True, timeout=120
            )
            code = process.returncode
            (out / f"{label}-driver.log").write_text(
                process.stdout + process.stderr
            )
        old_status = (original_dir / "status").read_text().split()[0]
        new_status = (replay_dir / "status").read_text().split()[0]
        if old_status != expected or new_status != expected:
            raise ValueError(f"{label} changed status: {old_status}, {new_status}")
        if (expected == "PASS" and code != 0) or (expected == "FAIL" and code != 2):
            raise ValueError(f"{label} replay returned unexpected exit code {code}")
        original_model = original_dir / "model/design.il"
        replay_model = replay_dir / "model/design.il"
        if sha(original_model) != sha(replay_model):
            raise ValueError(f"{label} replayed formal model differs")
        original_aig = original_dir / "model/design_aiger.aig"
        replay_aig = replay_dir / "model/design_aiger.aig"
        aig_equal = None
        if original_aig.is_file() and replay_aig.is_file():
            aig_equal = sha(original_aig) == sha(replay_aig)
            if not aig_equal:
                raise ValueError(f"{label} replayed AIG differs")
        material_refs = [ref(base / item) for item in materials]
        result = {
            "expected_status": expected.lower(),
            "observed_status": new_status.lower(),
            "original_status": ref(original_dir / "status"),
            "replay_status": ref(replay_dir / "status"),
            "original_model": ref(original_model),
            "replay_model": ref(replay_model),
            "original_aig": ref(original_aig) if original_aig.is_file() else None,
            "replay_aig": ref(replay_aig) if replay_aig.is_file() else None,
            "aig_byte_identical": aig_equal,
            "material_refs": material_refs,
            "original_config": ref(original_dir / "config.sby"),
            "replay_config": ref(replay_dir / "config.sby"),
            "original_design_script": ref(original_dir / "model/design.ys"),
            "replay_design_script": ref(replay_dir / "model/design.ys"),
            "replay_log": ref(replay_dir / "logfile.txt"),
        }
        results[label] = result
        print(json.dumps({"proof": label, "status": new_status,
                          "model_sha256": result["replay_model"]["sha256"]},
                         sort_keys=True))
    receipt = {
        "schema_version": "monolith-arbiter-formal-replay-v1",
        "status": "all_models_byte_identical",
        "tool": ref(SBY),
        "jobs": results,
        "interpretation": (
            "Fresh SBY runs from pinned formal harnesses reproduce every "
            "original formal model byte-for-byte, including the intentional "
            "failing mutant. Passing PDR proofs and reachable cover traces "
            "remain bound to the current source, filelists and mapped nets."
        ),
    }
    (out / "result.json").write_text(
        json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
