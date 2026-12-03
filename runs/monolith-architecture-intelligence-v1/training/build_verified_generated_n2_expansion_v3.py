#!/usr/bin/env python3
"""Build an additive v3 view of verified generated N=2 outcomes.

The existing v1 dataset and source-architecture corpus are left untouched.
This adds one separately provenance-tracked, reset-flush BMC-verified design.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


WORKSPACE = Path(__file__).resolve().parents[3]
RUN = WORKSPACE / "runs/monolith-architecture-intelligence-v1"
PARENT_PATH = RUN / "dataset/verified-generated-n2-outcomes-v1.json"
OUTPUT_PATH = RUN / "dataset/verified-generated-n2-outcomes-v3.json"
PILOT = RUN / "search/formal-expansion-seed11-pilot"
EVALUATION_PATH = PILOT / "candidate-evaluation.json"
FORMAL_ROOT = PILOT / "formal/phase-safe-reset-flush-two-transaction-v3"
TIMING_ROOT = PILOT / "timing-repair/d45d2f057ef420664f713388a287f71b99467630f7d05dac6f4a32c9b8c5f35b"
POOL = RUN / "search/transformer-prior-rerank-pilot/candidate-pools.jsonl"
POOL_EVALUATIONS = RUN / "search/transformer-prior-rerank-pilot/candidate-pool-evaluations.jsonl"
CAMPAIGN_SUMMARY = RUN / "search/transformer-prior-rerank-pilot/summary.json"


def digest_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest_file(path: Path) -> str:
    return digest_bytes(path.read_bytes())


def workspace_path(path: Path) -> str:
    return path.resolve().relative_to(WORKSPACE).as_posix()


def evidence(path: Path, expected_sha256: str | None = None) -> dict:
    actual = digest_file(path)
    if expected_sha256 is not None and actual != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected_sha256}, got {actual}")
    return {"path": workspace_path(path), "sha256": actual}


def find_line(path: Path, key: str, value: str) -> tuple[int, bytes, dict]:
    for number, line in enumerate(path.read_bytes().splitlines(), 1):
        row = json.loads(line)
        if row.get(key) == value:
            return number, line, row
    raise KeyError(f"No row with {key}={value} in {path}")


def check(checks: list[dict], name: str, passed: bool, detail: str) -> None:
    checks.append({"name": name, "passed": bool(passed), "detail": detail})
    if not passed:
        raise ValueError(f"Outcome admission check failed: {name}: {detail}")


def main() -> int:
    if OUTPUT_PATH.exists():
        raise SystemExit(f"Refusing to overwrite existing dataset: {OUTPUT_PATH}")

    parent = json.loads(PARENT_PATH.read_text())
    payload = json.loads(EVALUATION_PATH.read_text())
    evaluation = payload["evaluation"]
    fingerprint = payload["candidate_fingerprint"]
    candidate_id = payload["candidate_id"]
    cache_root = Path(evaluation["compilation"]["rtl_path"]).parents[1]
    compile_dir = cache_root / "compile"
    graph_path = compile_dir / "architecture.json"
    rtl_path = compile_dir / "architecture.v"
    primitive_path = compile_dir / "primitives.v"
    lowering_path = compile_dir / "lowering-trace.json"
    simulation_result = Path(evaluation["verification"]["simulation"]["log_path"]).parent / "result.json"
    simulation = json.loads(simulation_result.read_text())
    structural_path = PILOT / "formal/strict-structural-check/result.json"
    structural = json.loads(structural_path.read_text())
    repair_path = TIMING_ROOT / "repair-timing-result.json"
    repair = json.loads(repair_path.read_text())
    equivalence_path = TIMING_ROOT / "mapped-netlist-equivalence/result.json"
    equivalence = json.loads(equivalence_path.read_text())
    timing_reference_path = TIMING_ROOT / "opensta-recheck/reference/result.json"
    timing_verification_path = TIMING_ROOT / "opensta-recheck/verification/result.json"
    timing_reference = json.loads(timing_reference_path.read_text())
    timing_verification = json.loads(timing_verification_path.read_text())
    formal_summary_path = FORMAL_ROOT / "summary.json"
    formal_summary = json.loads(formal_summary_path.read_text())

    pool_line_no, pool_line, pool_row = find_line(POOL, "candidate_id", candidate_id)
    eval_line_no, eval_line, pool_eval_row = find_line(POOL_EVALUATIONS, "candidate_id", candidate_id)
    generator = pool_row["composer_provenance"]
    checkpoint_path = Path(generator["checkpoint"])
    proofs = []
    for proof in formal_summary["proofs"]:
        proof_path = Path(proof["receipt_dir"]) / "result.json"
        proof_result = json.loads(proof_path.read_text())
        proofs.append({
            "ready_schedule": proof["ready_schedule"],
            "status": proof["status"],
            "sby_status": proof["sby_status"],
            "expected_latency_cycles": proof_result["expected_latency_cycles"],
            "evidence": evidence(proof_path),
        })

    artifact_hashes = evaluation["artifact_hashes"]
    checks: list[dict] = []
    check(checks, "candidate_matches_source_pool",
          pool_row["architecture_fingerprint"] == fingerprint
          and pool_eval_row["architecture_fingerprint"] == fingerprint,
          "Source pool and its evaluation resolve to the identical compiled graph fingerprint.")
    check(checks, "candidate_retains_tier_d_provenance",
          pool_eval_row["provenance_tier"] == "D_generated_descendant_inference_only"
          and pool_eval_row["authentic_training_record"] is False,
          "Model-generated architecture remains separate from authentic source-RTL records.")
    check(checks, "compile_artifacts_match_evaluation_receipt",
          all(artifact_hashes.get(str(path.resolve())) == digest_file(path)
              for path in (graph_path, rtl_path, primitive_path, lowering_path)),
          "Architecture graph, emitted RTL, primitive bundle, and lowering trace match recorded hashes.")
    check(checks, "finite_functional_simulation",
          evaluation["functional_passed"] is True and simulation.get("returncode") == 0
          and simulation.get("status") in {"complete", "pass"},
          "Finite signed-int8 matrix and valid/ready simulation passed on the exact compiled RTL.")
    check(checks, "strict_structural_check", structural.get("status") == "pass",
          "Yosys strict structural check passed.")
    check(checks, "mapped_buffer_repair_equivalence",
          equivalence.get("status") == "pass"
          and repair["mapped_netlist_equivalence"]["status"] == "pass",
          "The post-map BUF_X1 repair is sequentially equivalent to the original mapped netlist.")
    reference_data = timing_reference["timing_data"]
    verify_data = timing_verification["timing_data"]
    zero_violations = all(reference_data.get(name) == 0 and verify_data.get(name) == 0
                          for name in ("max_capacitance_violation_count",
                                       "max_fanout_violation_count",
                                       "max_slew_violation_count"))
    check(checks, "valid_unchanged_nangate45_timing",
          repair["opensta_recheck"].get("measurement_status") == "measured"
          and timing_reference.get("status") == "complete"
          and timing_verification.get("status") == "complete"
          and repair.get("same_constraints_as_original") is True
          and repair["repair_receipt"].get("timing_constraints_modified") is False
          and zero_violations,
          "OpenSTA measured both the reference and derived operating period with zero electrical violations; SDC limits were unchanged.")
    check(checks, "phase_safe_reset_flush_formal",
          formal_summary.get("status") == "pass" and len(proofs) == 3
          and all(proof["status"] == "pass" for proof in proofs),
          "All three phase-safe fixed-ready proofs pass with reset flush, output order, stalls, exact latency, and bank-bound assertions.")

    parent_evidence = evidence(PARENT_PATH)
    previous_records = list(parent["records"])
    graph = json.loads(graph_path.read_text())
    timing = repair["opensta_recheck"]["metrics"]
    execution = evaluation["execution_metrics"]
    simulation_metrics = evaluation["verification"]["metrics"]
    repaired_netlist = Path(repair["mapped_netlist_equivalence"]["repaired_netlist"])
    liberty = Path(repair["mapped_netlist_equivalence"]["liberty"])
    evidence_files = [
        evidence(PARENT_PATH), evidence(EVALUATION_PATH), evidence(graph_path, artifact_hashes[str(graph_path.resolve())]),
        evidence(rtl_path, artifact_hashes[str(rtl_path.resolve())]),
        evidence(primitive_path, artifact_hashes[str(primitive_path.resolve())]),
        evidence(lowering_path, artifact_hashes[str(lowering_path.resolve())]),
        evidence(simulation_result), evidence(structural_path), evidence(repair_path),
        evidence(equivalence_path),
        evidence(repaired_netlist, repair["mapped_netlist_equivalence"]["repaired_sha256"]),
        evidence(timing_reference_path), evidence(timing_verification_path),
        evidence(formal_summary_path), evidence(CAMPAIGN_SUMMARY), evidence(checkpoint_path, generator["checkpoint_sha256"]),
        evidence(POOL), evidence(POOL_EVALUATIONS), evidence(liberty, repair["mapped_netlist_equivalence"]["liberty_sha256"]),
        *[proof["evidence"] for proof in proofs],
    ]
    newly_measured_tool_seconds = {
        "evaluation_cached_lookup": evaluation.get("elapsed_seconds_this_invocation"),
        "source_campaign_simulation": evaluation["verification"]["simulation"].get("elapsed_seconds"),
        "source_campaign_synthesis": evaluation["synthesis"].get("elapsed_seconds"),
        "source_campaign_rejected_timing_attempt": evaluation["timing"].get("elapsed_seconds"),
        "buffer_repair_opensta_reference_and_recheck": repair["opensta_recheck"].get("elapsed_seconds"),
        "phase_safe_formal_proofs": sum(proof.get("elapsed_seconds", 0.0)
                                         for proof in formal_summary["proofs"]),
    }
    throughput = 1_000_000_000 / (
        int(execution["observed_initiation_interval_cycles"]) * timing["operating_period_ns"]
    )
    new_record = {
        "candidate_fingerprint": fingerprint,
        "candidate_id": candidate_id,
        "source_candidate_id": candidate_id,
        "candidate_line_sha256": digest_bytes(eval_line),
        "candidate_pool_line": pool_line_no,
        "candidate_evaluation_line": eval_line_no,
        "candidate_pool_line_sha256": digest_bytes(pool_line),
        "candidate_provenance_tier": pool_eval_row["provenance_tier"],
        "candidate_generation": {
            "campaign": "transformer-prior-rerank-pilot",
            "campaign_receipt": evidence(CAMPAIGN_SUMMARY),
            "composer_method": pool_eval_row["composer_method"],
            "proposal_seed": pool_row["proposal_seed"],
            "proposal_slot": pool_row["slot"],
            "checkpoint": evidence(checkpoint_path, generator["checkpoint_sha256"]),
            "candidate_source_is_authentic_rtl": False,
            "training_eligible_at_proposal_time": pool_eval_row["training_eligible"],
        },
        "compiler_variant": evaluation["compiler_variant"],
        "architecture_graph_sha256": digest_file(graph_path),
        "architecture_graph": graph,
        "rtl_sha256": digest_file(rtl_path),
        "primitive_sha256": digest_file(primitive_path),
        "configuration_sha256": formal_summary["proofs"][0]["config_sha256"],
        "functional_status": "pass",
        "verification": {
            "finite_simulation": {
                "status": "pass",
                "transactions": simulation_metrics.get("completed_transactions"),
                "observed_latency_cycles": simulation_metrics.get("latency_cycles_mean"),
                "observed_initiation_interval_cycles": simulation_metrics.get("steady_state_output_interval_cycles"),
                "receipt": evidence(simulation_result),
                "scope": evaluation["verification"]["scope"],
            },
            "strict_structural_check": {"status": "pass", "receipt": evidence(structural_path)},
            "bounded_multi_transaction_formal": {
                "status": "pass",
                "protocol": formal_summary["protocol"],
                "fixed_reset_schedule": "initial reset at cycle 0; reset at cycle 5 after one accepted operation; then two ordered outputs",
                "symbolic_input_bits": 192,
                "post_reset_completed_transactions": 2,
                "expected_latency_cycles": evaluation["compilation"]["expected_latency_cycles"],
                "ready_schedule_proofs": proofs,
                "unbounded": False,
                "arbitrary_reset_schedules": False,
                "receipt": evidence(formal_summary_path),
                "claim_limit": formal_summary["claim_limit"],
            },
            "mapped_netlist_buffer_repair_equivalence": {
                "status": "pass",
                "protocol": equivalence["protocol"],
                "method": equivalence["method"],
                "original_netlist_sha256": equivalence["original_sha256"],
                "repaired_netlist_sha256": equivalence["repaired_sha256"],
                "receipt": evidence(equivalence_path),
            },
        },
        "hardware_outcome": {
            "technology": "Nangate45 typical",
            "technology_library_sha256": digest_file(liberty),
            "timing_scope": repair["opensta_recheck"]["interpretation"],
            "mapped_area_library_units_before_buffer_repair": repair["original_synthesis_area"],
            "mapped_area_library_units_after_buffer_repair": repair["repaired_synthesis_area"],
            "mapped_cell_count_before_buffer_repair": evaluation["metrics"]["cell_count"],
            "mapped_cell_count_after_buffer_repair": evaluation["metrics"]["cell_count"] + repair["repair_receipt"]["buffer_count"],
            "added_BUF_X1_cells": repair["repair_receipt"]["buffer_count"],
            "inserted_buffer_area_library_units": repair["inserted_buffer_area"],
            "latency_cycles": int(execution["observed_latency_cycles"]),
            "observed_latency_cycles": int(execution["observed_latency_cycles"]),
            "observed_initiation_interval_cycles": int(execution["observed_initiation_interval_cycles"]),
            "operating_period_ns": timing["operating_period_ns"],
            "estimated_min_period_ns": timing["estimated_min_period_ns"],
            "estimated_frequency_hz": timing["estimated_frequency_hz"],
            "throughput_matrices_per_second_derived": throughput,
            "latency_ns_derived": int(execution["observed_latency_cycles"]) * timing["operating_period_ns"],
            "area_times_period": repair["repaired_synthesis_area"] * timing["operating_period_ns"],
            "verified_setup_slack_ns": timing["verified_setup_slack_ns"],
            "verified_hold_slack_ns": timing["verified_hold_slack_ns"],
            "max_capacitance_violation_count": reference_data["max_capacitance_violation_count"],
            "max_fanout_violation_count": reference_data["max_fanout_violation_count"],
            "max_slew_violation_count": reference_data["max_slew_violation_count"],
            "constraints_digest": repair["opensta_recheck"]["constraints_digest"],
            "constraints_unchanged_by_repair": repair["same_constraints_as_original"],
            "pre_repair_timing_status": evaluation["timing"]["measurement_status"],
            "power_watts": None,
            "energy_joules": None,
            "placement_or_routing": False,
            "throughput_derivation": "1e9 / (observed initiation interval cycles × independently characterized pre-layout operating period); estimate only.",
        },
        "evaluation_runtime_seconds": newly_measured_tool_seconds,
        "evidence": evidence_files,
    }

    result = dict(parent)
    result["dataset_id"] = "verified-generated-n2-outcomes-v3"
    result["created_on"] = "2026-11-22"
    result["candidate_count"] = len(previous_records) + 1
    result["records"] = previous_records + [new_record]
    result["parent_dataset"] = parent_evidence
    result["incremental_expansion"] = {
        "candidate_fingerprint": fingerprint,
        "provenance_tier": "D_generated_descendant_inference_only",
        "measurement_complete_outcome_count_added": 1,
        "training_eligible": False,
        "candidate_evaluation": evidence(EVALUATION_PATH),
        "formal_summary": evidence(formal_summary_path),
        "timing_repair_receipt": evidence(repair_path),
        "checks": checks,
    }
    result["checks"] = list(parent.get("checks", [])) + checks
    result["training_eligible"] = False
    result["training_exclusion_reason"] = (
        "Three verified generated candidates remain concentrated in one N=2 matrix task family. "
        "The added design is a Tier D descendant from a learned VAE proposal, not authentic processor RTL. "
        "Keep it out of source-RTL family-held-out training and do not claim a learned-search advantage."
    )
    result["source_baseline_counts_unchanged"] = parent["source_baseline_counts_unchanged"]
    result["merged_into_source_baseline_corpus"] = False
    result["reproduction_command"] = (
        "python3 runs/monolith-architecture-intelligence-v1/training/build_verified_candidate_outcomes.py "
        "&& python3 monolith/phase_safe_multitransaction_formal.py --evaluation "
        "runs/monolith-architecture-intelligence-v1/search/formal-expansion-seed11-pilot/candidate-evaluation.json "
        "--output runs/monolith-architecture-intelligence-v1/search/formal-expansion-seed11-pilot/formal/phase-safe-reset-flush-two-transaction-v3 "
        "&& python3 runs/monolith-architecture-intelligence-v1/training/build_verified_generated_n2_expansion_v3.py"
    )
    OUTPUT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "dataset": workspace_path(OUTPUT_PATH),
        "candidate_count": result["candidate_count"],
        "new_candidate_fingerprint": fingerprint,
        "training_eligible": result["training_eligible"],
        "checks_passed": len(checks),
        "verified_area_after_buffers": repair["repaired_synthesis_area"],
        "valid_operating_period_ns": timing["operating_period_ns"],
        "derived_throughput_matrices_per_second": throughput,
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
