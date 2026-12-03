#!/usr/bin/env python3
"""Add the qualified AlexDSP/PicoRV32 multiply comparison to frozen v5."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
TRACK = ROOT / "runs/monolith-architecture-intelligence-v1"
PARENT = TRACK / "dataset/verified-architecture-comparisons-v5"
DATASET = TRACK / "dataset/verified-architecture-comparisons-v6"
PAIR_RUN = TRACK / "source-expansion/alexdsp-picorv32-mul-pair-v1"
PAIR_RESULT = PAIR_RUN / "result-v2.json"
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
sys.path.insert(0, str(TRACK / "training"))
import build_verified_architecture_comparisons_v1 as base  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n")


def candidate(name: str, pair: dict) -> dict:
    item = pair["candidates"][name]
    timing, _ = base.point_from_opensta_receipt(item["timing"]["receipt"]["path"])
    functional = item["functional"]["metrics"]
    functional_receipt = base.load_json(base.rooted(item["functional"]["receipt"]["path"]))
    period = timing["operating_period_ns"]
    is_alex = name == "alexdsp"
    repair_ref = item["synthesis"].get("postmap_hold_repair")
    repair = None
    if repair_ref:
        repair_data = base.load_json(base.rooted(repair_ref["path"]))
        if repair_data.get("status") != "pass":
            raise ValueError(f"Post-map repair is not fully qualified for {name}")
        repair = {
            "status": "pass", "repair_receipt": repair_ref,
            "equivalence_receipt": repair_data["equivalence_receipt"],
            "timing_constraints_modified": False,
        }
    return {
        "candidate_id": "alexforencich_dsp__dsp_mult_width32_u32_low" if is_alex else "picorv32__pcpi_fast_mul_stream_u32_low",
        "architecture_name": "Alex Forencich dsp_mult WIDTH=32 four-stage signed product pipeline" if is_alex else "PicoRV32 PCPI fast multiply implementation under a one-request-at-a-time shell",
        "architecture_fingerprint": item["elaboration"]["hierarchical_graph"]["sha256"],
        "source_family": item["family"], "source_commit": item["commit"],
        "repository": item["repository"], "license_spdx": item["license_spdx"],
        "source_manifest": item["source_manifest"], "rtl_source_hashes": item["source_file_hashes"],
        "graph_reference": {**item["elaboration"]["hierarchical_graph"], "kind": "yosys_hierarchical_graph"},
        "outcome_artifact": base.artifact(PAIR_RESULT),
        "performance": {
            "mapped_area_library_units_after_buffer_repair": item["synthesis"]["mapped_area_library_units"],
            "minimum_period_ns": timing["minimum_period_ns"], "operating_period_ns": period,
            "mean_latency_cycles": functional["mean_latency_cycles"],
            "mean_latency_ns": functional["mean_latency_cycles"] * period,
            "mean_initiation_interval_cycles": functional["minimum_initiation_interval_cycles"],
            "mean_sustained_operations_per_second": 1e9 / (functional["minimum_initiation_interval_cycles"] * period),
            "transaction_count": functional["accepted_transactions"], "power_watts": None,
        },
        "technology": {"name": "Nangate45 typical", "library_sha256": pair["technology"]["library"]["sha256"],
                       "library_artifact": pair["technology"]["library"]},
        "timing": timing,
        "verification": {
            "source_to_mapped": {
                "status": item["source_to_mapped"]["status"],
                "scope": item["source_to_mapped"]["scope"],
                "receipt": item["source_to_mapped"]["receipt"],
            },
            "functional_simulation": {
                "status": functional_receipt["status"], "scope": functional_receipt["scope"],
                "receipt": item["functional"]["receipt"],
            },
            "postmap_hold_repair": repair,
            "original_timing": item["timing_original"]["receipt"],
        },
        "provenance_tier": "A_authentic_open_source_same_spec_architecture_pair", "pair_result_eligible": True,
    }


def build_pair(pair: dict) -> dict:
    if pair.get("status") != "qualified" or pair.get("result_revision") != 2:
        raise ValueError("The final AlexDSP/PicoRV32 qualification receipt is absent or unqualified")
    candidates = [candidate("alexdsp", pair), candidate("picorv32", pair)]
    spec = {
        "operation": "unsigned 32-bit multiplication modulo 2^32; return the low 32 product bits",
        "operand_width_bits": 32, "result_width_bits": 32,
        "input_domain": "All 32-bit operand bit patterns are legal. The low product bits are identical under signed and unsigned interpretation.",
        "request_protocol": "Request transfer occurs on a rising edge when valid and ready are both high.",
        "response_protocol": "Ordered one-cycle response-valid pulse; no response backpressure.",
        "reset": "Active-low reset held across at least one rising edge; aborts and flushes an in-flight request.",
        "latency_requirement": "Candidate-specific positive latency is allowed and measured from acceptance to response-valid assertion.",
        "transaction_requirement": "No request may be dropped, duplicated, or reordered; result=(a*b) mod 2^32.",
        "adapter_policy": "Both upstream compute blocks remain unmodified. The AlexDSP shell carries transaction-valid through the four arithmetic stages and drains in-flight data; the PicoRV32 shell pulses PCPI request and uses its native ready result.",
    }
    row = base.finalize_pair(
        "alexforencich_dsp__picorv32__u32_mul_low_mod32",
        "A_authentic_open_source_same_spec_architecture_pair",
        "u32-multiply-low-mod32-v1", spec, candidates, "picorv32",
        "Pinned MIT Alex Forencich DSP RTL and ISC PicoRV32 RTL implement the same low-32-bit 32x32 product contract through explicit transaction adapters. Each source candidate passes 256 ordered deterministic vectors with reset abort/flush, and each source-to-mapped bounded SAT proof reaches its response output (four cycles for AlexDSP and two for PicoRV32). Both independently mapped Nangate45 results have clean setup, hold, capacitance, fanout, and slew checks under the same constraints.",
        "This comparison shares the PicoRV32 family split group with the existing PCPI RV32M comparison. Keep those records together; the total remains below the ten-pair/five-task data gate and supports no generalization claim.")
    return row


def main() -> None:
    if DATASET.exists() and any(DATASET.iterdir()):
        raise FileExistsError(f"Refusing to overwrite frozen dataset: {DATASET}")
    parent_rows = [json.loads(line) for line in (PARENT / "comparisons.jsonl").read_text().splitlines() if line.strip()]
    pair = base.load_json(PAIR_RESULT)
    rows = parent_rows + [build_pair(pair)]
    DATASET.mkdir(parents=True)
    records_path = DATASET / "comparisons.jsonl"
    records_path.write_text("".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows))
    authentic = [row for row in rows if row["provenance_tier"].startswith("A_")]
    families = sorted({family for row in authentic for family in row["source_family_identity"]})
    groups = sorted({row["family_split_group"] for row in authentic})
    architectures = {candidate["candidate_id"] for row in authentic for candidate in row["candidates"]}
    summary = {
        "dataset_id": "verified-architecture-comparisons-v6",
        "schema_version": "monolith-verified-architecture-comparison-dataset-v1",
        "status": "complete", "record_count": len(rows), "authentic_pair_count": len(authentic),
        "generated_diagnostic_pair_count": sum(row["provenance_tier"].startswith("D_") for row in rows),
        "authentic_source_family_count": len(families), "authentic_source_families": families,
        "authentic_functional_task_group_count": len(groups), "authentic_functional_task_groups": groups,
        "authentic_comparison_ids": [row["comparison_id"] for row in authentic],
        "generated_comparison_ids": [row["comparison_id"] for row in rows if row["provenance_tier"].startswith("D_")],
        "distinct_authentic_architectures": len(architectures), "training_ready": False,
        "training_readiness_reason": "Seven authentic comparison rows cover seven source families but remain concentrated in three grouped tasks. The ten-pair and five-independent-task gates are unmet, so no supervised ranker fit, family holdout score, or generalization claim is justified.",
        "training_split_policy": "Defer all rows from train/validation/test splits. Any future split must group by functional task and source family; the new AlexDSP/PicoRV32 row stays with the existing PicoRV32 RV32M comparison.",
        "pareto_labels_preserve_objectives": True, "physical_or_silicon_ppa_claims": False,
        "no_power_labels": True,
        "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/alexdsp-picorv32-mul-pair-v1/finalize_result_v2.py && ./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/build_verified_architecture_comparisons_v6.py && ./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/validate_verified_architecture_comparisons_v1.py --dataset runs/monolith-architecture-intelligence-v1/dataset/verified-architecture-comparisons-v6",
    }
    summary_path = DATASET / "summary.json"
    write_json(summary_path, summary)

    parent_artifacts = [
        base.artifact(PARENT / "manifest.json"), base.artifact(PARENT / "summary.json"),
        base.artifact(PARENT / "comparisons.jsonl"), base.artifact(PAIR_RESULT),
        base.artifact(PAIR_RUN / "result.json"), base.artifact(PAIR_RUN / "finalize_result_v2.py"),
        base.artifact(PAIR_RUN / "run_pair.py"), base.artifact(PAIR_RUN / "source-manifest.json"),
        base.artifact(PAIR_RUN / "functional-contract.json"), base.artifact(PAIR_RUN / "candidate/alexdsp/mul32_stream.sv"),
        base.artifact(PAIR_RUN / "candidate/picorv32/mul32_stream.sv"),
        base.artifact(PAIR_RUN / "records/functional-simulation-v03/result.json"),
        base.artifact(PAIR_RUN / "records/functional-simulation-v03/functional_tb.sv"),
        base.artifact(PAIR_RUN / "records/alexdsp/source-to-mapped-async2sync-v03/result.json"),
        base.artifact(PAIR_RUN / "records/picorv32/source-to-mapped-async2sync-v01/result.json"),
        base.artifact(PAIR_RUN / "records/alexdsp/source-to-mapped-async2sync-v1/result.json"),
        base.artifact(PAIR_RUN / "records/functional-simulation-v1/result.json"),
        base.artifact(PAIR_RUN / "records/functional-simulation-v02/result.json"),
        base.artifact(ROOT / "runs/monolith-v0.3/sources/manifest.json"),
        base.artifact(ROOT / "runs/monolith-real-1/sources/manifest.json"), base.artifact(LIBERTY),
        pair["functional_simulation"],
    ]
    for item in pair["candidates"].values():
        parent_artifacts.extend([
            item["source_manifest"], item["elaboration"]["result"], item["elaboration"]["hierarchical_graph"],
            item["synthesis"]["result"], item["synthesis"]["mapped_json"], item["synthesis"]["mapped_verilog"],
            item["timing_original"]["receipt"], item["timing"]["receipt"], item["functional"]["receipt"],
            item["source_to_mapped"]["receipt"], *item["source_file_hashes"],
        ])
        if item["synthesis"]["postmap_hold_repair"]:
            repair = base.load_json(base.rooted(item["synthesis"]["postmap_hold_repair"]["path"]))
            parent_artifacts.extend([item["synthesis"]["postmap_hold_repair"], repair["equivalence_receipt"], repair["timing_receipt"]])
    unique = {item["path"]: item for item in parent_artifacts}
    manifest = {
        "dataset_id": summary["dataset_id"], "schema_version": summary["schema_version"],
        "records_path": str(records_path.relative_to(ROOT)), "records_sha256": sha(records_path),
        "summary_path": str(summary_path.relative_to(ROOT)), "summary_sha256": sha(summary_path),
        "record_count": len(rows), "builder_path": str(Path(__file__).relative_to(ROOT)),
        "builder_sha256": sha(Path(__file__)), "parent_artifacts": list(unique.values()),
        "excluded_attempts": [
            {"path": "runs/monolith-architecture-intelligence-v1/source-expansion/alexdsp-picorv32-mul-pair-v1/records/functional-simulation-v1/result.json", "reason": "DSP valid pipeline stopped on drain bubbles; preserved and excluded."},
            {"path": "runs/monolith-architecture-intelligence-v1/source-expansion/alexdsp-picorv32-mul-pair-v1/records/functional-simulation-v02/result.json", "reason": "Final three DSP responses were stale before the adapter drain fix; preserved and excluded."},
            {"path": "runs/monolith-architecture-intelligence-v1/source-expansion/alexdsp-picorv32-mul-pair-v1/records/alexdsp/source-to-mapped-async2sync-v1/result.json", "reason": "Six-cycle mapped-output proof timed out; a four-cycle proof reaches the response and passes."},
        ],
    }
    write_json(DATASET / "manifest.json", manifest)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
