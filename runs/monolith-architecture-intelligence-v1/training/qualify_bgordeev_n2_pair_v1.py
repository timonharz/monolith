#!/usr/bin/env python3
"""Audit the additive N=2 matrix pilot and quarantine unproved ranker labels."""

from __future__ import annotations

import json
from pathlib import Path

from run_bgordeev_n2_source_campaign_v1 import ROOT, TRACK, ref, sha


BASE = TRACK / "source-expansion/bgordeev-int8-matmul-n2-source-pair-v1"
OUT = BASE / "qualification-v1/result.json"
FLOWS = {
    "default_fsm_mapping": ("hardware-v1", "mapped-sim-v2"),
    "binary_fsm_mapping": ("hardware-v2-nofsm", "mapped-sim-v3-nofsm"),
}
PROOF_ATTEMPTS = [
    ("source-map-eqy-v1", "sequential"),
    ("source-map-eqy-v1", "systolic"),
    ("source-map-eqy-v2", "sequential"),
    ("source-map-eqy-v3", "sequential"),
    ("source-map-eqy-v4-nofsm", "sequential"),
    ("source-map-eqy-v5-nofsm", "sequential"),
]


def load_ref(path: Path) -> tuple[dict, dict]:
    return json.loads(path.read_text()), ref(path)


def check_ref(item: dict) -> bool:
    path = ROOT / item["path"]
    return path.is_file() and sha(path) == item["sha256"]


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite an existing qualification: {OUT}")
    source, source_ref = load_ref(BASE / "source-campaign.json")
    checks = {}
    checks["source_manifest_and_rtl_hashes"] = (
        check_ref(source["source"]["manifest"])
        and all(check_ref(item) for item in source["source"]["rtl"])
        and check_ref(source["source"]["upstream_testbench"]))
    checks["source_finite_oracle_and_both_engine_latency"] = (
        source["status"] == "passed" and source["simulation_test_count"] == 14
        and source["simulation_failed_count"] == 0 and source["independent_hex_oracle_pass"]
        and source["latency_cycles"] == {"sequential": 13, "systolic": 5})
    flows = {}
    for flow_name, (hardware_name, simulation_name) in FLOWS.items():
        hardware, hardware_ref = load_ref(BASE / hardware_name / "result.json")
        simulation, simulation_ref = load_ref(BASE / simulation_name / "result.json")
        checks[f"{flow_name}_same_library"] = check_ref(hardware["library"])
        checks[f"{flow_name}_mapped_finite"] = simulation["status"] == "pass" and all(
            row["status"] == "pass" and row["metrics"] == {
                "completed": 128, "errors": 0, "reset_inflight": 1,
                "latency_cycles": source["latency_cycles"][name]}
            and check_ref(row["final_mapped_netlist"])
            for name, row in simulation["variants"].items())
        variants = {}
        for name in ("sequential", "systolic"):
            row = hardware["variants"][name]
            timing = json.loads((ROOT / row["timing_receipt"]["path"]).read_text())
            checks[f"{flow_name}_{name}_pinned_refs"] = all(check_ref(item) for item in (
                *row["source_files"], row["architecture_graph"], row["elaboration_receipt"],
                row["synthesis_receipt"], row["original_mapped_netlist"],
                row["final_mapped_netlist"], row["timing_receipt"]))
            checks[f"{flow_name}_{name}_timing_and_electrical_checks"] = (
                hardware["status"] == "timing_qualified_pending_proof"
                and row["timing_status"] == timing["measurement_status"] == "measured"
                and timing["metrics"]["verified_setup_slack_ns"] > 0
                and timing["metrics"]["verified_hold_slack_ns"] > 0
                and all(repair["mapped_repair_equivalence"]["status"] == "pass"
                        and check_ref(repair["repair_receipt"])
                        and check_ref(repair["timing_receipt"])
                        for repair in row["electrical_repairs"]))
            checks[f"{flow_name}_{name}_simulated_final_map_matches_timed_map"] = (
                simulation["variants"][name]["final_mapped_netlist"] == row["final_mapped_netlist"])
            variants[name] = {
                "original_mapped_area_library_units": row["mapped_cell_area_library_units_before_repair"],
                "electrically_repaired_area_library_units": row["mapped_cell_area_library_units_after_repair"],
                "inserted_buffers": sum(r["inserted_buffer_count"] for r in row["electrical_repairs"]),
                "estimated_min_period_ns": row["timing_metrics"]["estimated_min_period_ns"],
                "operating_period_ns": row["timing_metrics"]["operating_period_ns"],
                "verified_setup_slack_ns": row["timing_metrics"]["verified_setup_slack_ns"],
                "verified_hold_slack_ns": row["timing_metrics"]["verified_hold_slack_ns"],
                "latency_cycles": source["latency_cycles"][name],
                "finite_mapped_transactions": simulation["variants"][name]["metrics"]["completed"],
                "graph": row["architecture_graph"], "final_map": row["final_mapped_netlist"],
                "hardware_evaluation_runtime_seconds": row["evaluation_runtime_seconds"],
                "mapped_simulation_runtime_seconds": simulation["variants"][name]["elapsed_seconds"],
            }
        seq, sys = variants["sequential"], variants["systolic"]
        flows[flow_name] = {
            "hardware_receipt": hardware_ref, "mapped_simulation_receipt": simulation_ref,
            "variants": variants,
            "provisional_tradeoff": {
                "systolic_area_ratio_to_sequential": sys["electrically_repaired_area_library_units"] / seq["electrically_repaired_area_library_units"],
                "systolic_min_period_ratio_to_sequential": sys["estimated_min_period_ns"] / seq["estimated_min_period_ns"],
                "sequential_latency_cycles_divided_by_systolic": seq["latency_cycles"] / sys["latency_cycles"],
                "systolic_transaction_time_ratio_to_sequential":
                    (sys["operating_period_ns"] * sys["latency_cycles"])
                    / (seq["operating_period_ns"] * seq["latency_cycles"]),
            },
        }
    spec_proofs = {}
    for name in ("sequential", "systolic"):
        attempt, attempt_ref = load_ref(BASE / "source-to-spec-bmc-v1" / name / "result.json")
        spec_proofs[name] = {"status": attempt["status"], "elapsed_seconds": attempt["elapsed_seconds"],
                             "depth_cycles": attempt.get("depth_cycles", 17), "receipt": attempt_ref}
    eqy = []
    for family, variant in PROOF_ATTEMPTS:
        attempt, attempt_ref = load_ref(BASE / family / variant / "result.json")
        eqy.append({"family": family, "variant": variant, "status": attempt["status"],
                    "elapsed_seconds": attempt["elapsed_seconds"], "receipt": attempt_ref})
    checks["no_full_source_to_final_map_proof"] = not any(item["status"] == "pass" for item in eqy)
    checks["source_spec_evidence_is_bounded_and_incomplete"] = (
        spec_proofs["systolic"]["status"] == "pass"
        and spec_proofs["sequential"]["status"] == "timeout")
    passed = all(checks.values())
    receipt = {
        "schema_version": "monolith-bgordeev-n2-pair-qualification-v1",
        "status": "quarantined_unproved_source_to_final_map" if passed else "audit_failed",
        "source_tier": "A_authentic_original_rtl",
        "ranking_label_tier": "quarantined_no_training_admission",
        "source_campaign": source_ref,
        "matched_specification": "N=2 signed INT8 matrix multiplication with INT32 accumulation, single start/done, row-major result",
        "source_family_split_group": "bgordeev_int8_matmul",
        "flows": flows, "source_to_spec_bmc": spec_proofs,
        "source_to_final_map_proof_attempts": eqy,
        "checks": checks, "checks_passed": sum(checks.values()), "checks_failed": sum(not x for x in checks.values()),
        "training_ready": False, "add_to_verified_architecture_comparisons_v14": False,
        "claim_limit": "Both original RTL engines pass finite source and final-map workloads, and their electrically repaired maps pass matched Nangate45 setup/hold/DRC checks. Systolic source passes one-transaction bounded symbolic specification. The sequential symbolic proof timed out and no full source-to-final-map EQY proof passed. Therefore neither flow yields an admitted architecture-ranking label.",
        "reproduction_commands": [
            "python3 runs/monolith-architecture-intelligence-v1/training/run_bgordeev_n2_source_campaign_v1.py",
            "python3 runs/monolith-architecture-intelligence-v1/training/run_bgordeev_n2_hardware_v1.py",
            "python3 runs/monolith-architecture-intelligence-v1/training/run_bgordeev_n2_mapped_sim_v2.py",
            "python3 runs/monolith-architecture-intelligence-v1/training/run_bgordeev_n2_hardware_v2_nofsm.py",
            "python3 runs/monolith-architecture-intelligence-v1/training/run_bgordeev_n2_mapped_sim_v3_nofsm.py",
            "python3 runs/monolith-architecture-intelligence-v1/training/run_bgordeev_n2_source_spec_v1.py systolic",
            "python3 runs/monolith-architecture-intelligence-v1/training/run_bgordeev_n2_source_spec_v1.py sequential",
        ],
        "qualification_script": ref(Path(__file__)),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": receipt["status"], "checks_passed": receipt["checks_passed"],
                      "checks_failed": receipt["checks_failed"], "training_ready": False}, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
