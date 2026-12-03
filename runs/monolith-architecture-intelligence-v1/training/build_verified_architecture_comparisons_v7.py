#!/usr/bin/env python3
"""Add explicit functional-task groups to v6 without changing its labels."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TRACK = ROOT / "runs/monolith-architecture-intelligence-v1"
PARENT = TRACK / "dataset/verified-architecture-comparisons-v6"
DATASET = TRACK / "dataset/verified-architecture-comparisons-v7"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def task_group(row: dict) -> str:
    contract = row["functional_contract"]["contract_id"]
    if contract.startswith("int8-signed-matmul") or contract.startswith("matmul-n4-"):
        return "int8_matmul_n4"
    if contract == "riscv-rv32m-pcpi-mul-subset-v1":
        return "rv32m_multiply_subset"
    if contract.startswith("u32-add-mod-"):
        return "u32_addition"
    if contract == "u32-multiply-low-mod32-v1":
        return "u32_multiply_low_mod32"
    if contract == "monolith-n2-signed-int8-acc32-v1":
        return "generated_n2_diagnostic"
    raise ValueError(f"No explicit task-group rule for contract {contract}")


def main() -> None:
    if DATASET.exists() and any(DATASET.iterdir()):
        raise FileExistsError(f"Refusing to overwrite frozen dataset: {DATASET}")
    parent_rows = [json.loads(line) for line in (PARENT / "comparisons.jsonl").read_text().splitlines() if line.strip()]
    rows = []
    for parent_row in parent_rows:
        row = dict(parent_row)
        row["functional_task_group"] = task_group(row)
        rows.append(row)
    authentic = [row for row in rows if row["provenance_tier"].startswith("A_")]
    families = sorted({family for row in authentic for family in row["source_family_identity"]})
    task_groups = sorted({row["functional_task_group"] for row in authentic})
    architecture_ids = {candidate["candidate_id"] for row in authentic for candidate in row["candidates"]}
    DATASET.mkdir(parents=True)
    records_path = DATASET / "comparisons.jsonl"
    records_path.write_text("".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows))
    summary = {
        "dataset_id": "verified-architecture-comparisons-v7",
        "schema_version": "monolith-verified-architecture-comparison-dataset-v1",
        "status": "complete", "record_count": len(rows), "authentic_pair_count": len(authentic),
        "generated_diagnostic_pair_count": sum(row["provenance_tier"].startswith("D_") for row in rows),
        "authentic_source_family_count": len(families), "authentic_source_families": families,
        "authentic_functional_task_group_count": len(task_groups), "authentic_functional_task_groups": task_groups,
        "distinct_authentic_architectures": len(architecture_ids),
        "training_ready": False,
        "training_readiness_reason": "Seven authentic comparison rows cover four distinct functional-contract groups and seven source families. The ten-pair and five-task gates remain unmet; the PicoRV32 multiplier groups overlap by source family and must stay together in any split.",
        "training_split_policy": "All rows remain deferred. Future splits must jointly group by functional task and source family; this holds the RV32M subset and low-multiply PicoRV32 comparisons together even though their functional contracts are distinct.",
        "pareto_labels_preserve_objectives": True, "physical_or_silicon_ppa_claims": False,
        "no_power_labels": True,
        "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/build_verified_architecture_comparisons_v7.py && ./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/validate_verified_architecture_comparisons_v1.py --dataset runs/monolith-architecture-intelligence-v1/dataset/verified-architecture-comparisons-v7",
    }
    summary_path = DATASET / "summary.json"
    write_json(summary_path, summary)
    parent_refs = [PARENT / "manifest.json", PARENT / "summary.json", PARENT / "comparisons.jsonl"]
    manifest = {
        "dataset_id": summary["dataset_id"], "schema_version": summary["schema_version"],
        "records_path": str(records_path.relative_to(ROOT)), "records_sha256": sha(records_path),
        "summary_path": str(summary_path.relative_to(ROOT)), "summary_sha256": sha(summary_path),
        "record_count": len(rows), "builder_path": str(Path(__file__).relative_to(ROOT)),
        "builder_sha256": sha(Path(__file__)),
        "parent_artifacts": [{"path": str(path.relative_to(ROOT)), "sha256": sha(path)} for path in parent_refs],
        "functional_task_group_rule": "Derived from the exact functional_contract.contract_id; source-family grouping remains a separate split constraint.",
    }
    write_json(DATASET / "manifest.json", manifest)
    print(json.dumps(summary, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
