#!/usr/bin/env python3
"""Freeze a response-depth-filtered dataset without altering v7 or its evidence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "runs/monolith-architecture-intelligence-v1/dataset"
PARENT = BASE / "verified-architecture-comparisons-v7"
AUDIT = BASE / "response-depth-audit-v1.json"
OUT = BASE / "verified-architecture-comparisons-v8"
BUILDER = Path(__file__).resolve()


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ref(path: Path) -> dict[str, str]:
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)}


def canonical_lines(rows: list[dict]) -> str:
    return "".join(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
                   for row in rows)


def save(path: Path, content: str) -> None:
    if path.exists():
        if path.read_text() != content:
            raise FileExistsError(f"Refusing to overwrite an existing dataset artifact: {path}")
    else:
        path.write_text(content)


def main() -> None:
    if not OUT.exists():
        OUT.mkdir(parents=True)
    audit = json.loads(AUDIT.read_text())
    parent_records = PARENT / "comparisons.jsonl"
    if audit["source_dataset"] != ref(parent_records):
        raise ValueError("Response-depth audit does not match the frozen v7 source rows")
    rows = [json.loads(line) for line in parent_records.read_text().splitlines() if line.strip()]
    retained = set(audit["retained_comparison_ids"])
    deferred = set(audit["deferred_comparison_ids"])
    authentic = {row["comparison_id"] for row in rows if row["provenance_tier"].startswith("A_")}
    if retained & deferred or retained | deferred != authentic:
        raise ValueError("Response-depth audit does not partition authentic v7 pairs exactly")
    admitted = [row for row in rows if row["comparison_id"] in retained or
                row["provenance_tier"].startswith("D_")]
    finding_map = {row["comparison_id"]: row for row in audit["findings"]}
    quarantined = [{
        "comparison_id": row["comparison_id"],
        "disposition": "deferred_from_ranker_training",
        "reason": "A candidate's bounded source-to-map proof ends before its first measured response can occur.",
        "response_depth_finding": finding_map[row["comparison_id"]],
        "frozen_v7_record": row,
    } for row in rows if row["comparison_id"] in deferred]
    if len(admitted) != 4 or len(quarantined) != 4:
        raise ValueError("Unexpected v8 admission and quarantine counts")
    record_path = OUT / "comparisons.jsonl"
    quarantine_path = OUT / "quarantined-comparisons.jsonl"
    save(record_path, canonical_lines(admitted))
    save(quarantine_path, canonical_lines(quarantined))
    admitted_authentic = [row for row in admitted if row["provenance_tier"].startswith("A_")]
    families = sorted({family for row in admitted_authentic for family in row["source_family_identity"]})
    task_groups = sorted({"u32_addition" if "add" in row["functional_contract"]["contract_id"]
                          else "u32_multiply_low_mod32" for row in admitted_authentic})
    summary = {
        "schema_version": "monolith-verified-architecture-comparison-dataset-v1",
        "dataset_id": "verified-architecture-comparisons-v8",
        "status": "complete_with_response_depth_quarantine",
        "record_count": len(admitted),
        "authentic_pair_count": len(admitted_authentic),
        "generated_diagnostic_pair_count": len(admitted) - len(admitted_authentic),
        "quarantined_authentic_pair_count": len(quarantined),
        "authentic_source_families": families,
        "authentic_source_family_count": len(families),
        "distinct_authentic_architectures": len({candidate["candidate_id"] for row in admitted_authentic
                                                 for candidate in row["candidates"]}),
        "authentic_functional_task_groups": task_groups,
        "authentic_functional_task_group_count": len(task_groups),
        "training_ready": False,
        "training_readiness_reason": "Only three authentic pairs across two independent task groups satisfy the necessary response-depth check. Four historical authentic pairs are quarantined; no held-out ranking claim is supported.",
        "training_split_policy": "All rows remain deferred. Group future splits jointly by functional task and source family; repeated Ibex and PicoRV32 sources cannot cross a split boundary.",
        "pareto_labels_preserve_objectives": True,
        "no_power_labels": True,
        "physical_or_silicon_ppa_claims": False,
        "qualification_note": "The depth condition is necessary, not sufficient, for a legal transaction to be exercised by symbolic SAT. Mapping proofs are bounded and functional tests are finite.",
        "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/audit_source_to_map_response_depth_v1.py && ./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/build_verified_architecture_comparisons_v8.py && ./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/validate_verified_architecture_comparisons_v1.py --dataset runs/monolith-architecture-intelligence-v1/dataset/verified-architecture-comparisons-v8",
    }
    summary_path = OUT / "summary.json"
    save(summary_path, json.dumps(summary, indent=2, sort_keys=True) + "\n")
    manifest = {
        "schema_version": "monolith-verified-architecture-comparison-dataset-v1",
        "dataset_id": summary["dataset_id"],
        "builder_path": BUILDER.relative_to(ROOT).as_posix(),
        "builder_sha256": sha(BUILDER),
        "records_path": record_path.relative_to(ROOT).as_posix(),
        "records_sha256": sha(record_path),
        "summary_path": summary_path.relative_to(ROOT).as_posix(),
        "summary_sha256": sha(summary_path),
        "quarantine_path": quarantine_path.relative_to(ROOT).as_posix(),
        "quarantine_sha256": sha(quarantine_path),
        "record_count": len(admitted),
        "parent_artifacts": [ref(PARENT / name) for name in ("manifest.json", "summary.json", "comparisons.jsonl")]
        + [ref(AUDIT)],
        "functional_task_group_rule": "The two admitted U32-add contracts share one task group, while low-multiply forms a second; source-family grouping is an additional split constraint.",
    }
    save(OUT / "manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: summary[key] for key in ("dataset_id", "authentic_pair_count",
                      "quarantined_authentic_pair_count", "authentic_functional_task_group_count",
                      "training_ready")}, indent=2))


if __name__ == "__main__":
    main()
