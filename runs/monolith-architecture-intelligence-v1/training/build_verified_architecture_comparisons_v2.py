#!/usr/bin/env python3
"""Build comparison dataset v2 with an added cross-source N=4 matmul pair."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
TRACK = ROOT / "runs/monolith-architecture-intelligence-v1"
DATASET = TRACK / "dataset/verified-architecture-comparisons-v2"
TMS_OUTCOME = TRACK / "source-expansion/tms-systolic-array-source-outcomes-v2/tms_systolic_array__topSystolicArray__N4/architecture-outcome.json"
BG_OUTCOME = TRACK / "source-expansion/bgordeev-int8-matmul-source-outcomes-v2/bgordeev_int8_matmul__matmul_controller__N4/architecture-outcome.json"
TMS_QUALIFICATION = TRACK / "source-expansion/tms-bgordeev-cross-pair-v1/qualification-ii-sweep-v1/summary.json"
CROSS_SIM = TRACK / "source-expansion/tms-bgordeev-cross-pair-v1/shared-workload-simulation-v1/result.json"
TMS_IISWEEP_SCRIPT = TRACK / "training/qualify_tms_n4_transaction_measurement_v1.py"
CROSS_SIM_SCRIPT = TRACK / "training/qualify_tms_bgordeev_n4_cross_pair_v1.py"
CROSS_TB = TRACK / "source-expansion/tms-bgordeev-cross-pair-v1/tb_tms_bgordeev_n4_match.sv"
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
sys.path.insert(0, str(TRACK / "training"))
import build_verified_architecture_comparisons_v1 as base  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n")


def normalized_timing(candidate: dict) -> None:
    raw = candidate["timing"]["timing_policy"]
    binding = {key: raw[key] for key in ("clock_port", "reset_port", "reset_inactive_value")}
    normalized = dict(raw)
    normalized["clock_port"] = "candidate_clock_port"
    normalized["reset_port"] = "candidate_reset_port"
    normalized["reset_inactive_value"] = "candidate_specific_inactive_level"
    candidate["timing"]["native_port_binding"] = binding
    candidate["timing"]["timing_policy"] = normalized
    candidate["timing"]["timing_policy_sha256"] = base.canonical_sha(normalized)


def tms_candidate() -> dict:
    outcome = base.load_json(TMS_OUTCOME)
    result = base.load_json(CROSS_SIM)
    timing, _ = base.point_from_opensta_receipt(outcome["timing"]["receipt"])
    timing["qualification_status"] = "qualified"
    timing["electrical_violations"] = {
        "max_capacitance_violation_count": 0,
        "max_slew_violation_count": 0,
        "max_fanout_violation_count": 0,
    }
    ppa = outcome["ppa_outcome"]
    proof = outcome["verification"]["source_to_final_mapped_bounded_equivalence"]
    source = outcome["source"]
    behavior = base.artifact(CROSS_SIM)
    graph = outcome["architecture_graph"]
    candidate = {
        "candidate_id": outcome["record_id"],
        "architecture_name": "TMS N=4 2D systolic array",
        "architecture_fingerprint": graph["sha256"],
        "source_family": source["family"],
        "source_commit": source["commit"],
        "repository": source["repository"],
        "license_spdx": source["license"],
        "source_manifest": base.artifact(source["manifest_path"], source["manifest_sha256"]),
        "rtl_source_hashes": source["source_files"],
        "graph_reference": base.artifact(graph["path"], graph["sha256"], kind="yosys_hierarchical_graph"),
        "outcome_artifact": base.artifact(TMS_OUTCOME),
        "performance": {
            "mapped_area_library_units_after_buffer_repair": ppa["mapped_cell_area_library_units_after_repair"],
            "minimum_period_ns": timing["minimum_period_ns"],
            "operating_period_ns": timing["operating_period_ns"],
            "mean_latency_cycles": 10.0,
            "mean_latency_ns": 10.0 * timing["operating_period_ns"],
            "mean_initiation_interval_cycles": 12.0,
            "mean_sustained_operations_per_second": 1e9 / (12.0 * timing["operating_period_ns"]),
            "transaction_count": 8,
            "power_watts": None,
        },
        "technology": {
            "name": "Nangate45 typical",
            "library_sha256": sha(LIBERTY),
            "library_artifact": base.artifact(LIBERTY),
        },
        "timing": timing,
        "verification": {
            "source_to_mapped": {
                "status": proof["status"],
                "scope": proof["scope"],
                "receipt": base.artifact(proof["log"], proof["log_sha256"], kind="bounded_source_to_final_mapping_proof"),
            },
            "functional_simulation": {
                "status": result["status"],
                "scope": result["proof_scope"],
                "receipt": behavior,
            },
            "safe_interval_sweep": base.artifact(TMS_QUALIFICATION),
        },
        "provenance_tier": "A_authentic_open_source_same_spec_architecture_pair",
        "pair_result_eligible": True,
    }
    normalized_timing(candidate)
    return candidate


def build_cross_pair() -> dict:
    bg_pair = base.build_bg()
    bg = copy.deepcopy(next(row for row in bg_pair["candidates"] if row["candidate_id"] == "bgordeev_int8_matmul__matmul_controller__N4"))
    bg["family_split_group"] = "matmul_n4"
    normalized_timing(bg)
    bg["performance"]["transaction_count"] = 8
    behavior_ref = base.artifact(CROSS_SIM)
    bg["verification"]["functional_simulation"] = {
        "status": "passed",
        "scope": "Eight simultaneous TMS/Bgordeev N=4 transactions, identical inputs in [0,127], independent golden matrix multiply, row-major outputs, 12-cycle input interval.",
        "receipt": behavior_ref,
    }
    tms = tms_candidate()
    spec = {
        "operation": "C=A*B matrix multiplication",
        "matrix_size": 4,
        "input_width_bits": 8,
        "input_domain": "All 16 elements of each input matrix are integers in [0,127].",
        "accumulator_width_bits": 32,
        "output_order": "Row-major 4x4 result matrix.",
        "transaction_semantics": "One input matrix pair produces one output matrix; candidate-specific start/valid and completion signals are recorded separately.",
        "arithmetic_note": "For inputs in [0,127], the TMS unsigned and Bgordeev signed 8-bit implementations have identical operand values and products.",
    }
    return base.finalize_pair(
        "tms_n4_systolic_vs_bgordeev_n4_systolic__nonnegative_int8",
        "A_authentic_open_source_same_spec_architecture_pair",
        "matmul-n4-nonnegative-int8-acc32-v1",
        spec,
        [tms, bg],
        "matmul_n4",
        "Pinned MIT TMS and Bgordeev N=4 systolic matrix multipliers compared under a shared nonnegative 8-bit input domain. Eight identical transactions passed in both candidates against an independent golden calculation; separate source-to-map proofs and same-library clean OpenSTA measurements are linked.",
        "This comparison shares the N=4 matmul workload group with the Bgordeev sequential-versus-systolic pair. Keep all matrix-pair variants in one group; do not split sibling alternatives across train, validation, and test.")


def main() -> None:
    if DATASET.exists() and any(DATASET.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing comparison dataset: {DATASET}")
    if base.load_json(CROSS_SIM)["status"] != "passed":
        raise ValueError("Shared-workload cross-design simulation has not passed")
    if base.load_json(TMS_QUALIFICATION)["status"] != "passed":
        raise ValueError("TMS repeated-transaction interval sweep has not passed")
    DATASET.mkdir(parents=True)
    bg_pair = base.build_bg()
    bg_pair["family_split_group"] = "matmul_n4"
    records = [bg_pair, base.build_pico(), base.build_generated(), build_cross_pair()]
    records_path = DATASET / "comparisons.jsonl"
    records_path.write_text("".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in records))
    authentic = [row for row in records if row["provenance_tier"].startswith("A_")]
    authentic_families = sorted({family for row in authentic for family in row["source_family_identity"]})
    task_groups = sorted({row["family_split_group"] for row in authentic})
    summary = {
        "dataset_id": "verified-architecture-comparisons-v2",
        "schema_version": "monolith-verified-architecture-comparison-dataset-v1",
        "status": "complete",
        "record_count": len(records),
        "authentic_pair_count": len(authentic),
        "generated_diagnostic_pair_count": sum(row["provenance_tier"].startswith("D_") for row in records),
        "authentic_source_family_count": len(authentic_families),
        "authentic_source_families": authentic_families,
        "authentic_functional_task_group_count": len(task_groups),
        "authentic_functional_task_groups": task_groups,
        "authentic_comparison_ids": [row["comparison_id"] for row in authentic],
        "generated_comparison_ids": [row["comparison_id"] for row in records if row["provenance_tier"].startswith("D_")],
        "training_ready": False,
        "training_readiness_reason": "Three authentic pair records involve three source families but only two independent functional task groups. All same-task alternatives must stay in one family-level split group; the minimum study gate of ten authentic pairs and five source families remains unmet.",
        "training_split_policy": "Family/task-group split; every architecture alternative for a common functional task remains together. No record is assigned to train, validation, or test at this data size.",
        "pareto_labels_preserve_objectives": True,
        "physical_or_silicon_ppa_claims": False,
        "no_power_labels": True,
        "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/build_verified_architecture_comparisons_v2.py && ./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/validate_verified_architecture_comparisons_v1.py --dataset runs/monolith-architecture-intelligence-v1/dataset/verified-architecture-comparisons-v2",
    }
    summary_path = DATASET / "summary.json"
    write_json(summary_path, summary)
    source_v1 = TRACK / "training/build_verified_architecture_comparisons_v1.py"
    source_graphs = TRACK / "dataset/source-architecture/graphs.jsonl"
    graph_manifest = TRACK / "dataset/source-architecture/manifest.json"
    parent_artifacts = [base.artifact(source_v1), base.artifact(source_graphs), base.artifact(graph_manifest),
                        base.artifact(base.OUTCOMES), base.artifact(base.PICO_RESULT), base.artifact(base.BG_PAIR),
                        base.artifact(base.BG_II), base.artifact(base.GENERATED), base.artifact(TMS_OUTCOME),
                        base.artifact(TMS_QUALIFICATION), base.artifact(CROSS_SIM), base.artifact(TMS_IISWEEP_SCRIPT),
                        base.artifact(CROSS_SIM_SCRIPT), base.artifact(CROSS_TB), base.artifact(LIBERTY)]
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
        "parent_artifacts": parent_artifacts,
    }
    write_json(DATASET / "manifest.json", manifest)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
