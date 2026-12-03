#!/usr/bin/env python3
"""Correct the frozen v15 task-group metadata without changing any labels."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

from build_verified_architecture_comparisons_v10 import json_text, ref, save, sha


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "runs/monolith-architecture-intelligence-v1"
PARENT = RUN / "dataset/verified-architecture-comparisons-v15"
OUT = RUN / "dataset/verified-architecture-comparisons-v16"
TIER = "A_authentic_open_source_same_spec_architecture_pair"


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite dataset: {OUT}")
    parent = json.loads((PARENT / "manifest.json").read_text())
    if parent["dataset_id"] != "verified-architecture-comparisons-v15":
        raise ValueError("Wrong frozen parent")
    for key in ("records", "summary", "quarantine"):
        if sha(ROOT / parent[f"{key}_path"]) != parent[f"{key}_sha256"]:
            raise ValueError(f"Frozen parent {key} bytes changed")
    for name in ("quality-audit.json", "quality-audit-v15.json"):
        audit = json.loads((PARENT / name).read_text())
        if audit["status"] != "passed" or audit["checks_failed"] != 0:
            raise ValueError(f"Frozen parent audit failed: {name}")
    admitted = rows(PARENT / "comparisons.jsonl")
    authentic = [row for row in admitted if row["provenance_tier"] == TIER]
    if len(admitted) != 8 or len(authentic) != 7:
        raise ValueError("Frozen row/tier population changed")
    groups = sorted({row["functional_task_group"] for row in authentic})
    families = sorted({candidate["source_family"] for row in authentic
                       for candidate in row["candidates"]})
    components: dict[str, list[str]] = {}
    for row in authentic:
        key = row["source_family_task_connected_component"]
        components.setdefault(key, []).append(row["comparison_id"])
    components = {key: sorted(value) for key, value in sorted(components.items())}
    old_summary = json.loads((PARENT / "summary.json").read_text())
    if (len(groups) != 5 or
            old_summary["authentic_functional_task_group_count"] != len(groups) or
            set(old_summary["authentic_functional_task_groups"]) == set(groups)):
        raise ValueError("Expected the documented missing-MAC-group metadata error")
    if (len(families) != 9 or len(components) != 3 or
            old_summary["authentic_source_families"] != families):
        raise ValueError("Unexpected source family or leakage component change")
    summary = deepcopy(old_summary)
    summary.update({
        "dataset_id": "verified-architecture-comparisons-v16",
        "status": "complete_with_task_group_metadata_correction",
        "authentic_functional_task_groups": groups,
        "authentic_functional_task_group_count": len(groups),
        "authentic_source_families": families,
        "authentic_source_family_count": len(families),
        "source_family_task_connected_components": components,
        "source_family_task_connected_component_count": len(components),
        "training_ready": False,
        "training_readiness_reason": "The corrected five task groups still form only three leakage-free source-family/task components across seven authentic pairs; ten-pair and held-out generalization gates remain unmet.",
        "metadata_correction": {
            "frozen_parent": "verified-architecture-comparisons-v15",
            "field": "authentic_functional_task_groups",
            "omitted_group": "u8_running_mac_mod256",
            "label_or_provenance_row_changed": False,
        },
        "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/build_verified_architecture_comparisons_v16.py && ./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/validate_verified_architecture_comparisons_v1.py --dataset runs/monolith-architecture-intelligence-v1/dataset/verified-architecture-comparisons-v16 && ./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/validate_verified_architecture_comparisons_v16.py",
    })
    OUT.mkdir()
    records_path = OUT / "comparisons.jsonl"
    quarantine_path = OUT / "quarantined-comparisons.jsonl"
    summary_path = OUT / "summary.json"
    save(records_path, (PARENT / "comparisons.jsonl").read_text())
    save(quarantine_path, (PARENT / "quarantined-comparisons.jsonl").read_text())
    save(summary_path, json_text(summary))
    manifest = {
        "schema_version": "monolith-verified-architecture-comparison-dataset-v1",
        "dataset_id": summary["dataset_id"],
        "builder_path": Path(__file__).resolve().relative_to(ROOT).as_posix(),
        "builder_sha256": sha(Path(__file__)),
        "records_path": records_path.relative_to(ROOT).as_posix(),
        "records_sha256": sha(records_path),
        "summary_path": summary_path.relative_to(ROOT).as_posix(),
        "summary_sha256": sha(summary_path),
        "quarantine_path": quarantine_path.relative_to(ROOT).as_posix(),
        "quarantine_sha256": sha(quarantine_path),
        "record_count": len(admitted),
        "parent_artifacts": [ref(PARENT / name) for name in
            ("manifest.json", "summary.json", "comparisons.jsonl",
             "quarantined-comparisons.jsonl", "quality-audit.json", "quality-audit-v15.json")],
        "correction_scope": "Metadata only: restore the omitted MAC functional task group in the summary; every comparison and quarantine row is byte-identical to frozen v15.",
    }
    save(OUT / "manifest.json", json_text(manifest))
    print(json.dumps({"dataset_id": summary["dataset_id"], "authentic_pairs": len(authentic),
                      "task_groups": len(groups), "components": len(components),
                      "training_ready": False}, sort_keys=True))


if __name__ == "__main__":
    main()
