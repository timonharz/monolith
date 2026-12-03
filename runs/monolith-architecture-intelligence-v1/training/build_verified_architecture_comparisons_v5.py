#!/usr/bin/env python3
"""Build comparison dataset v5 with a verified SERV serial-add alternative."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
TRACK = ROOT / "runs/monolith-architecture-intelligence-v1"
PARENT = TRACK / "dataset/verified-architecture-comparisons-v4"
DATASET = TRACK / "dataset/verified-architecture-comparisons-v5"
PAIR_RESULT = TRACK / "source-expansion/serv-ibex-u32-add-pair-v2/result.json"
PAIR_RUN = PAIR_RESULT.parent
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
sys.path.insert(0, str(TRACK / "training"))
import build_verified_architecture_comparisons_v1 as base  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n")


def candidate_from_serv_pair(name: str, pair: dict) -> dict:
    item = pair["candidates"][name]
    function_receipt = base.load_json(base.rooted(item["functional"]["receipt"]["path"]))
    timing, _ = base.point_from_opensta_receipt(item["timing"]["receipt"]["path"])
    period = timing["operating_period_ns"]
    perf = item["functional"]["metrics"]
    architecture_label = "Ibex parallel ALU with ALU_ADD selected" if name == "ibex" else "SERV W=1 serial ALU under a 32-bit transaction adapter"
    candidate_id = "ibex__ibex_add_rv" if name == "ibex" else "serv__serv_serial_add32_rv"
    verification = {
        "source_to_mapped": {
            "status": item["source_to_mapped"]["status"],
            "scope": item["source_to_mapped"]["claim_limit"],
            "receipt": item["source_to_mapped"]["receipt"],
        },
        "functional_simulation": {
            "status": function_receipt["status"],
            "scope": function_receipt["scope"],
            "receipt": item["functional"]["receipt"],
        },
        "original_timing": item["timing_original"]["receipt"],
    }
    if item["postmap_hold_repair"]:
        verification["postmap_hold_repair"] = {
            "status": item["postmap_hold_repair"]["status"],
            "repair_receipt": item["postmap_hold_repair"]["receipt"],
            "equivalence_receipt": item["postmap_hold_repair"]["equivalence_receipt"],
            "timing_constraints_modified": False,
        }
    return {
        "candidate_id": candidate_id,
        "architecture_name": architecture_label,
        "architecture_fingerprint": item["elaboration"]["hierarchical_graph"]["sha256"],
        "source_family": item["family"],
        "source_commit": item["commit"],
        "repository": item["repository"],
        "license_spdx": item["license_spdx"],
        "source_manifest": item["source_manifest"],
        "rtl_source_hashes": item["source_file_hashes"],
        "graph_reference": {**item["elaboration"]["hierarchical_graph"], "kind": "yosys_hierarchical_graph"},
        "outcome_artifact": base.artifact(PAIR_RESULT),
        "performance": {
            "mapped_area_library_units_after_buffer_repair": item["synthesis"]["mapped_area_library_units"],
            "minimum_period_ns": timing["minimum_period_ns"],
            "operating_period_ns": period,
            "mean_latency_cycles": perf["mean_latency_cycles"],
            "mean_latency_ns": perf["mean_latency_cycles"] * period,
            "mean_initiation_interval_cycles": perf["mean_initiation_interval_cycles"],
            "mean_sustained_operations_per_second": 1e9 / (perf["mean_initiation_interval_cycles"] * period),
            "transaction_count": perf["transaction_count"],
            "power_watts": None,
        },
        "technology": {"name": "Nangate45 typical", "library_sha256": pair["technology"]["library_sha256"],
                       "library_artifact": pair["technology"]["library"]},
        "timing": timing,
        "verification": verification,
        "provenance_tier": "A_authentic_open_source_same_spec_architecture_pair",
        "pair_result_eligible": True,
    }


def build_serv_pair(pair: dict) -> dict:
    if pair.get("status") != "qualified":
        raise ValueError("SERV/Ibex pair campaign is not qualified")
    candidates = [candidate_from_serv_pair("ibex", pair), candidate_from_serv_pair("serv", pair)]
    spec = {
        "operation": "unsigned 32-bit addition modulo 2^32",
        "operand_width_bits": 32,
        "result_width_bits": 32,
        "input_domain": "All 32-bit unsigned operands are legal.",
        "request_protocol": "Independent valid/ready input; a request transfers only when both are asserted.",
        "response_protocol": "Ordered response-valid pulse with no response backpressure.",
        "reset": "Asynchronous active-low reset; clears wrapper state; held through at least one rising edge.",
        "latency_requirement": "Candidate-specific positive latency is permitted and measured from acceptance to response.",
        "transaction_requirement": "Each candidate receives the same ordered operand sequence; no operation may be dropped, duplicated, or reordered.",
        "wrapper_note": "Ibex uses a one-stage parallel datapath. SERV W=1 is wrapped with 32-bit operand/result storage and an LSB-first serial controller so both expose the same 32-bit transaction contract.",
    }
    row = base.finalize_pair(
        pair["comparison_id"],
        "A_authentic_open_source_same_spec_architecture_pair",
        pair["functional_contract"]["id"],
        spec,
        candidates,
        "u32_addition",
        "Pinned ISC SERV W=1 serial ALU and Apache-2.0 Ibex ALU are compared under the same 32-bit valid/ready addition contract. A local transaction adapter gives SERV LSB-first operation over 32 cycles; both consume the same ordered 256-operand stream, survive reset-abort/restart, and pass finite transaction verification. A 40-cycle bounded SAT miter checks one arbitrary operation and candidate-specific latency, and each source-to-mapped implementation passes a 40-cycle equivalence check. Nangate45 timing closes under the common policy.",
        "This is another comparison within the u32_addition task group. Keep it grouped with the ADAMS Bridge/Ibex addition comparison; do not count it as a new independent functional task.")
    row["pair_formal_equivalence"] = {
        "status": pair["pair_formal_equivalence"]["status"],
        "scope": pair["pair_formal_equivalence"]["scope"],
        "receipt": pair["pair_formal_equivalence"]["receipt"],
    }
    return row


def main() -> None:
    if DATASET.exists() and any(DATASET.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing comparison dataset: {DATASET}")
    parent_rows = [json.loads(line) for line in (PARENT / "comparisons.jsonl").read_text().splitlines() if line.strip()]
    pair = base.load_json(PAIR_RESULT)
    rows = parent_rows + [build_serv_pair(pair)]
    DATASET.mkdir(parents=True)
    records_path = DATASET / "comparisons.jsonl"
    records_path.write_text("".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows))
    authentic = [row for row in rows if row["provenance_tier"].startswith("A_")]
    families = sorted({family for row in authentic for family in row["source_family_identity"]})
    task_groups = sorted({row["family_split_group"] for row in authentic})
    architecture_ids = {candidate["candidate_id"] for row in authentic for candidate in row["candidates"]}
    summary = {
        "dataset_id": "verified-architecture-comparisons-v5",
        "schema_version": "monolith-verified-architecture-comparison-dataset-v1",
        "status": "complete",
        "record_count": len(rows),
        "authentic_pair_count": len(authentic),
        "generated_diagnostic_pair_count": sum(row["provenance_tier"].startswith("D_") for row in rows),
        "authentic_source_family_count": len(families),
        "authentic_source_families": families,
        "authentic_functional_task_group_count": len(task_groups),
        "authentic_functional_task_groups": task_groups,
        "authentic_comparison_ids": [row["comparison_id"] for row in authentic],
        "generated_comparison_ids": [row["comparison_id"] for row in rows if row["provenance_tier"].startswith("D_")],
        "distinct_authentic_architectures": len(architecture_ids),
        "training_ready": False,
        "training_readiness_reason": "Six authentic pair rows now cover six source families but only three independent functional task groups. The ten-pair/five-task gate and independent train/validation/test family-task groups remain unmet; no supervised ranker fitting or family generalization claim is justified.",
        "training_split_policy": "Group by functional task and source family; all variants, repository forks, and interface adaptations for the same task stay together. No random row split is allowed.",
        "pareto_labels_preserve_objectives": True,
        "physical_or_silicon_ppa_claims": False,
        "no_power_labels": True,
        "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/build_verified_architecture_comparisons_v5.py && ./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/validate_verified_architecture_comparisons_v1.py --dataset runs/monolith-architecture-intelligence-v1/dataset/verified-architecture-comparisons-v5",
    }
    summary_path = DATASET / "summary.json"
    write_json(summary_path, summary)
    parent_artifacts = [base.artifact(PARENT / "manifest.json"), base.artifact(PARENT / "summary.json"),
                        base.artifact(PARENT / "comparisons.jsonl"), base.artifact(PAIR_RESULT),
                        base.artifact(PAIR_RUN / "run_pair.py"), base.artifact(PAIR_RUN / "source-manifest.json"),
                        base.artifact(PAIR_RUN / "functional-contract.json"), base.artifact(PAIR_RUN / "arithmetic_formal.sv"),
                        base.artifact(PAIR_RUN / "candidate/ibex/add_stream.sv"),
                        base.artifact(PAIR_RUN / "candidate/serv/add_stream.sv"),
                        base.artifact(PAIR_RUN / "functional_tb.sv"), base.artifact(PAIR_RUN / "vectors.mem"),
                        pair["pair_formal_equivalence"]["receipt"],
                        base.artifact(PAIR_RUN / "records/functional-simulation-v1/result.json"), base.artifact(LIBERTY)]
    for item in pair["candidates"].values():
        parent_artifacts.extend([item["source_manifest"], item["elaboration"]["result"],
                                 item["elaboration"]["hierarchical_graph"], item["synthesis"]["result"],
                                 item["functional"]["receipt"], item["source_to_mapped"]["receipt"],
                                 item["timing_original"]["receipt"], item["timing"]["receipt"]])
        if item["postmap_hold_repair"]:
            parent_artifacts.extend([item["postmap_hold_repair"]["receipt"],
                                     item["postmap_hold_repair"]["equivalence_receipt"]])
        parent_artifacts.extend(item["source_file_hashes"])
    unique = {item["path"]: item for item in parent_artifacts}
    manifest = {
        "dataset_id": summary["dataset_id"], "schema_version": summary["schema_version"],
        "records_path": str(records_path.relative_to(ROOT)), "records_sha256": sha(records_path),
        "summary_path": str(summary_path.relative_to(ROOT)), "summary_sha256": sha(summary_path),
        "record_count": len(rows), "builder_path": str(Path(__file__).relative_to(ROOT)),
        "builder_sha256": sha(Path(__file__)), "parent_artifacts": list(unique.values()),
    }
    write_json(DATASET / "manifest.json", manifest)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
