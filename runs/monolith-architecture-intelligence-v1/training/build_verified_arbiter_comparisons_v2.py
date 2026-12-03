#!/usr/bin/env python3
"""Pin formal sources and byte-identical proof replays onto frozen arbiter v1."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "runs/monolith-architecture-intelligence-v1"
PARENT = RUN / "dataset/verified-arbiter-comparisons-v1"
OUT = RUN / "dataset/verified-arbiter-comparisons-v2"
REPLAY = RUN / "source-expansion/opentitan-arbiter-pair-v1/proof-provenance-replay-v1/result.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ref(path: Path) -> dict:
    path = path.resolve()
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)}


def save(path: Path, value) -> None:
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite dataset: {OUT}")
    parent_manifest = json.loads((PARENT / "manifest.json").read_text())
    parent_audit = json.loads((PARENT / "quality-audit.json").read_text())
    replay = json.loads(REPLAY.read_text())
    if (parent_manifest["dataset_id"] != "verified-arbiter-comparisons-v1" or
            parent_audit["status"] != "passed" or parent_audit["checks_failed"] != 0 or
            replay["status"] != "all_models_byte_identical" or len(replay["jobs"]) != 6):
        raise ValueError("Frozen parent or formal replay is not qualified")
    for key in ("builder", "qualification", "source_manifest", "records", "summary"):
        source = parent_manifest[key]
        if sha(ROOT / source["path"]) != source["sha256"]:
            raise ValueError(f"Frozen parent {key} changed")
    old = json.loads((PARENT / "comparisons.jsonl").read_text())
    old["formal_replay"] = ref(REPLAY)
    summary = json.loads((PARENT / "summary.json").read_text())
    summary.update({
        "dataset_id": "verified-arbiter-comparisons-v2",
        "status": "complete_with_formal_provenance_replay",
        "parent_dataset": ref(PARENT / "manifest.json"),
        "formal_replay": ref(REPLAY),
        "training_ready": False,
        "claim_limit": (
            "One authentic same-spec pair has verified relative area and "
            "pre-layout period labels and byte-identical formal model replays. "
            "It is not a held-out training set or a Monolith-generated win."
        ),
    })
    OUT.mkdir(parents=True)
    records = OUT / "comparisons.jsonl"
    records.write_text(json.dumps(old, sort_keys=True, allow_nan=False) + "\n")
    save(OUT / "summary.json", summary)
    manifest = {
        "schema_version": "monolith-verified-arbiter-dataset-manifest-v2",
        "dataset_id": summary["dataset_id"],
        "builder": ref(Path(__file__)),
        "parent_artifacts": [
            ref(PARENT / name) for name in (
                "manifest.json", "comparisons.jsonl", "summary.json",
                "quality-audit.json"
            )
        ],
        "formal_replay": ref(REPLAY),
        "formal_replay_builder": ref(
            RUN / "source-expansion/opentitan-arbiter-pair-v1/replay_arbiter_proofs.py"
        ),
        "records": ref(records),
        "summary": ref(OUT / "summary.json"),
        "record_count": 1,
        "reproduction_command": (
            "./.venv/bin/python runs/monolith-architecture-intelligence-v1/"
            "training/build_verified_arbiter_comparisons_v2.py && "
            "./.venv/bin/python runs/monolith-architecture-intelligence-v1/"
            "training/validate_verified_arbiter_comparisons_v2.py"
        ),
    }
    save(OUT / "manifest.json", manifest)
    print(json.dumps({"dataset_id": summary["dataset_id"],
                      "formal_replay_jobs": len(replay["jobs"]),
                      "training_ready": False}, sort_keys=True))


if __name__ == "__main__":
    main()
