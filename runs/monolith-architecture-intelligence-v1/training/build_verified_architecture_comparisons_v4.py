#!/usr/bin/env python3
"""Build comparison dataset v4 with one qualified ADAMS Bridge/Ibex task."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
TRACK = ROOT / "runs/monolith-architecture-intelligence-v1"
PARENT = TRACK / "dataset/verified-architecture-comparisons-v3"
DATASET = TRACK / "dataset/verified-architecture-comparisons-v4"
PAIR_RESULT = TRACK / "source-expansion/adams-ibex-u32-add-pair-v1/result.json"
PAIR_RUNNER = TRACK / "source-expansion/adams-ibex-u32-add-pair-v1/run_pair.py"
PAIR_RUN = PAIR_RESULT.parent
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
sys.path.insert(0, str(TRACK / "training"))
import build_verified_architecture_comparisons_v1 as base  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n")


def source_candidate(name: str, pair: dict) -> dict:
    result = pair["candidates"][name]
    functional_receipt = base.load_json(base.rooted(result["functional"]["receipt"]["path"]))
    timing, _ = base.point_from_opensta_receipt(result["timing"]["receipt"]["path"])
    period = timing["operating_period_ns"]
    latency = result["functional"]["metrics"]["measured_latency_cycles"]
    ii = result["functional"]["metrics"]["minimum_observed_initiation_interval_cycles"]
    technology = {
        "name": "Nangate45 typical",
        "library_sha256": pair["technology"]["library_sha256"],
        "library_artifact": pair["technology"]["library"],
    }
    repair = result.get("postmap_hold_repair")
    candidate = {
        "candidate_id": f"{result['family']}__{name}_u32_add",
        "architecture_name": {
            "adams": "ADAMS Bridge abr_adder RADIX=32 cin=0",
            "ibex": "Ibex ALU with ALU_ADD selected",
        }[name],
        "architecture_fingerprint": result["elaboration"]["hierarchical_graph"]["sha256"],
        "source_family": result["family"],
        "source_commit": result["commit"],
        "repository": result["repository"],
        "license_spdx": result["source_manifest_data"]["license_spdx"],
        "source_manifest": result["source_manifest"],
        "rtl_source_hashes": result["source_file_hashes"],
        "graph_reference": {**result["elaboration"]["hierarchical_graph"], "kind": "yosys_hierarchical_graph"},
        "outcome_artifact": base.artifact(PAIR_RESULT),
        "performance": {
            "mapped_area_library_units_after_buffer_repair": result["synthesis"]["mapped_area_library_units"],
            "minimum_period_ns": timing["minimum_period_ns"],
            "operating_period_ns": period,
            "mean_latency_cycles": latency,
            "mean_latency_ns": latency * period,
            "mean_initiation_interval_cycles": ii,
            "mean_sustained_operations_per_second": 1e9 / (ii * period),
            "transaction_count": result["functional"]["metrics"]["accepted_transactions"],
            "power_watts": None,
        },
        "technology": technology,
        "timing": timing,
        "verification": {
            "source_to_mapped": {
                "status": result["source_to_mapped"]["status"],
                "scope": result["source_to_mapped"]["method"],
                "receipt": result["source_to_mapped"]["receipt"],
            },
            "functional_simulation": {
                "status": functional_receipt["status"],
                "scope": functional_receipt["scope"],
                "receipt": result["functional"]["receipt"],
            },
            "postmap_hold_repair": ({
                "status": repair["status"],
                "repair_receipt": repair["receipt"],
                "equivalence_receipt": repair["equivalence_receipt"],
                "timing_constraints_modified": False,
            } if repair else None),
            "original_timing": result["timing_original"]["receipt"],
        },
        "provenance_tier": "A_authentic_open_source_same_spec_architecture_pair",
        "pair_result_eligible": True,
    }
    return candidate


def build_pair(pair: dict) -> dict:
    if pair.get("status") != "qualified":
        raise ValueError("ADAMS/Ibex campaign is not qualified")
    candidates = [source_candidate("adams", pair), source_candidate("ibex", pair)]
    specification = {
        "operation": "unsigned 32-bit addition modulo 2^32",
        "operand_width_bits": 32,
        "result_width_bits": 32,
        "input_domain": "All 32-bit unsigned operands are legal.",
        "interface": "One-stage registered request/response; request accepted every cycle with req_valid_i=1.",
        "reset": "Asynchronous active-low reset; clears response_valid and result.",
        "latency_cycles": 1,
        "initiation_interval_cycles": 1,
        "backpressure": "None.",
        "wrapper_policy": "Identical locally authored one-cycle shell around the unchanged upstream compute blocks.",
    }
    row = base.finalize_pair(
        "adams_bridge__ibex__u32_add_mod32",
        "A_authentic_open_source_same_spec_architecture_pair",
        "u32-add-mod-2^32-one-stage-valid-v1",
        specification,
        candidates,
        "u32_addition",
        "Pinned Apache-2.0 ADAMS Bridge abr_adder and Ibex ALU source blocks are compared under the same registered transaction shell. An unconstrained combinational SAT miter proves the source arithmetic equivalent for every pair of 32-bit operands. Both implementations pass 591 common finite transactions including reset, bubbles, and back-to-back acceptance; both source-to-mapped proofs pass and both Nangate45 timing runs close under the same policy.",
        "This is one independent arithmetic task group. Keep both alternatives together in any future family-held-out split.")
    row["pair_formal_equivalence"] = {
        "status": pair["arithmetic_equivalence"]["status"],
        "scope": pair["arithmetic_equivalence"]["scope"],
        "receipt": pair["arithmetic_equivalence"]["receipt"],
    }
    return row


def main() -> None:
    if DATASET.exists() and any(DATASET.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing comparison dataset: {DATASET}")
    if not PARENT.is_dir():
        raise FileNotFoundError(PARENT)
    pair = base.load_json(PAIR_RESULT)
    parent_rows = [json.loads(line) for line in (PARENT / "comparisons.jsonl").read_text().splitlines() if line.strip()]
    pair_row = build_pair(pair)
    records = parent_rows + [pair_row]
    DATASET.mkdir(parents=True)
    records_path = DATASET / "comparisons.jsonl"
    records_path.write_text("".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in records))
    authentic = [row for row in records if row["provenance_tier"].startswith("A_")]
    families = sorted({family for row in authentic for family in row["source_family_identity"]})
    groups = sorted({row["family_split_group"] for row in authentic})
    architectures = {candidate["candidate_id"] for row in authentic for candidate in row["candidates"]}
    summary = {
        "dataset_id": "verified-architecture-comparisons-v4",
        "schema_version": "monolith-verified-architecture-comparison-dataset-v1",
        "status": "complete",
        "record_count": len(records),
        "authentic_pair_count": len(authentic),
        "generated_diagnostic_pair_count": sum(row["provenance_tier"].startswith("D_") for row in records),
        "authentic_source_family_count": len(families),
        "authentic_source_families": families,
        "authentic_functional_task_group_count": len(groups),
        "authentic_functional_task_groups": groups,
        "authentic_comparison_ids": [row["comparison_id"] for row in authentic],
        "generated_comparison_ids": [row["comparison_id"] for row in records if row["provenance_tier"].startswith("D_")],
        "distinct_authentic_architectures": len(architectures),
        "training_ready": False,
        "training_readiness_reason": "Five authentic pair rows now cover five source families and three independent functional task groups. The ten-pair minimum and independent train/validation/test task-family groups are still unmet; do not fit or split a supervised ranker on these rows.",
        "training_split_policy": "Group by functional task and source family; every alternative under a common contract stays together. No random row split is allowed and no train/validation/test assignment is made at this data size.",
        "pareto_labels_preserve_objectives": True,
        "physical_or_silicon_ppa_claims": False,
        "no_power_labels": True,
        "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/build_verified_architecture_comparisons_v4.py && ./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/validate_verified_architecture_comparisons_v1.py --dataset runs/monolith-architecture-intelligence-v1/dataset/verified-architecture-comparisons-v4",
    }
    summary_path = DATASET / "summary.json"
    write_json(summary_path, summary)
    parent_artifacts = [
        base.artifact(PARENT / "manifest.json"), base.artifact(PARENT / "summary.json"),
        base.artifact(PARENT / "comparisons.jsonl"), base.artifact(PAIR_RESULT),
        base.artifact(PAIR_RUNNER), base.artifact(PAIR_RUN / "source-manifest.json"),
        base.artifact(PAIR_RUN / "functional-contract.json"), base.artifact(PAIR_RUN / "arithmetic_equivalence.sv"),
        base.artifact(PAIR_RUN / "candidate/adams/add32_top.sv"),
        base.artifact(PAIR_RUN / "candidate/ibex/add32_top.sv"),
        base.artifact(PAIR_RUN / "functional_tb.sv"), base.artifact(PAIR_RUN / "vectors.mem"),
        base.artifact(PAIR_RUN / "records/formal/arithmetic-equivalence-attempt-02/result.json"),
        base.artifact(LIBERTY),
    ]
    for candidate in pair["candidates"].values():
        for key in ("source_manifest",):
            parent_artifacts.append(candidate[key])
        parent_artifacts.extend([candidate["elaboration"]["result"], candidate["elaboration"]["hierarchical_graph"],
                                 candidate["synthesis"]["result"], candidate["functional"]["receipt"],
                                 candidate["source_to_mapped"]["receipt"], candidate["timing_original"]["receipt"],
                                 candidate["timing"]["receipt"]])
        if candidate["postmap_hold_repair"]:
            parent_artifacts.extend([candidate["postmap_hold_repair"]["receipt"],
                                     candidate["postmap_hold_repair"]["equivalence_receipt"]])
        parent_artifacts.extend(candidate["source_file_hashes"])
    # Keep parent-artifact declarations unique by path while preserving their first occurrence.
    unique = {row["path"]: row for row in parent_artifacts}
    manifest = {
        "dataset_id": summary["dataset_id"],
        "schema_version": summary["schema_version"],
        "records_path": str(records_path.relative_to(ROOT)),
        "records_sha256": sha(records_path),
        "summary_path": str(summary_path.relative_to(ROOT)),
        "summary_sha256": sha(summary_path),
        "record_count": len(records),
        "builder_path": str(Path(__file__).relative_to(ROOT)),
        "builder_sha256": sha(Path(__file__)),
        "parent_artifacts": list(unique.values()),
    }
    write_json(DATASET / "manifest.json", manifest)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
