#!/usr/bin/env python3
"""Assemble a separate, receipt-linked dataset of verified generated N=2 designs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys


WORKSPACE = Path(__file__).resolve().parents[3]
RUN = WORKSPACE / "runs/monolith-architecture-intelligence-v1"
SEARCH = RUN / "search/typed-edit-decoder-sampling-seed23"
V1_RUN = SEARCH / "v1-range-complete-read-mux"
PHASE1 = RUN / "phase1-verification-timing-2026-11-19"
OUTPUT = RUN / "dataset/verified-generated-n2-outcomes-v1.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def workspace_path(path: Path) -> str:
    return path.resolve().relative_to(WORKSPACE).as_posix()


def evidence(path: Path, expected_sha256: str | None = None) -> dict:
    actual = sha256(path)
    if expected_sha256 is not None and actual != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected_sha256}, got {actual}")
    return {"path": workspace_path(path), "sha256": actual}


def percent_change(new: float, old: float) -> float:
    return (new / old - 1.0) * 100.0


def main() -> int:
    search_summary_path = V1_RUN / "summary.json"
    search_summary = read_json(search_summary_path)
    source_candidates_path = SEARCH / "candidate-evaluations.jsonl"
    if sha256(source_candidates_path) != search_summary["source_candidates_sha256"]:
        raise ValueError("The frozen seed-23 candidate-evaluations JSONL hash changed.")

    candidate_rows = {}
    candidate_line_hashes = {}
    for line in source_candidates_path.read_text().splitlines():
        row = json.loads(line)
        candidate_rows[row["candidate_id"]] = row
        candidate_line_hashes[row["candidate_id"]] = hashlib.sha256(line.encode()).hexdigest()

    milestone_path = PHASE1 / "milestone-summary.json"
    milestone = read_json(milestone_path)
    formal_followup_path = PHASE1 / "formal-followup-2026-11-22.json"
    formal_followup = read_json(formal_followup_path)
    fixed_formal_path = PHASE1 / "multitransaction-formal-summary.json"
    fixed_formal = read_json(fixed_formal_path)
    timing_run_receipt_path = RUN / milestone["nangate45_timing"]["receipt"]
    timing_run_receipt = read_json(timing_run_receipt_path)
    timing_summary = milestone["nangate45_timing"]
    stall_summary_path = RUN / formal_followup["exhaustive_stall_sweep"]["receipt"]
    stall_summary = read_json(stall_summary_path)

    checkpoint_rows = milestone["model_checkpoints"]
    checkpoint_evidence = []
    for checkpoint in checkpoint_rows:
        checkpoint_path = RUN / checkpoint["path"]
        checkpoint_evidence.append({
            "name": checkpoint["name"],
            "parameters": checkpoint["parameters"],
            "combined_with_encoder_parameters": checkpoint.get("combined_with_encoder_parameters"),
            "evidence": evidence(checkpoint_path, checkpoint["sha256"]),
        })

    timing_by_fingerprint = {
        row["candidate_fingerprint"]: row for row in timing_summary["results"]
    }
    outputs = []
    checks = []

    def check(name: str, passed: bool, detail: str) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})
        if not passed:
            raise ValueError(f"Verification check failed: {name}: {detail}")

    for candidate in search_summary["candidates"]:
        fingerprint = candidate["candidate_fingerprint"]
        source_candidate_id = candidate["source_candidate_id"]
        source_row = candidate_rows[source_candidate_id]
        check(
            f"source_candidate_link_{fingerprint[:12]}",
            source_row["candidate_fingerprint"] == fingerprint,
            f"{source_candidate_id} resolves to the same architecture fingerprint",
        )

        artifact_paths = {Path(name).name: Path(name) for name in candidate["evaluation_artifact_hashes"]}
        required = {
            "architecture.json",
            "architecture.v",
            "lowering-trace.json",
            "primitives.v",
        }
        check(
            f"compiled_artifacts_present_{fingerprint[:12]}",
            required.issubset(artifact_paths),
            f"required graph, RTL, lowering, and primitive files: {sorted(required)}",
        )
        for artifact_path_text, expected_hash in candidate["evaluation_artifact_hashes"].items():
            artifact_path = Path(artifact_path_text)
            evidence(artifact_path, expected_hash)

        graph_path = artifact_paths["architecture.json"]
        graph = read_json(graph_path)
        rtl_path = artifact_paths["architecture.v"]
        primitive_path = artifact_paths["primitives.v"]
        lowering_path = artifact_paths["lowering-trace.json"]
        compile_path = Path(candidate["compilation_receipt"])
        cache_root = compile_path.parent
        evaluation_path = Path(candidate["evaluation_receipt"])
        evaluation = read_json(evaluation_path)
        simulation_path = evaluation_path.parent / "verification/simulation/result.json"
        simulation = read_json(simulation_path)
        synthesis_path = cache_root.parent / "synthesis/result.json"
        synthesis = read_json(synthesis_path)
        eval_metrics = evaluation["metrics"]

        repair_root = PHASE1 / f"timing-repair/run-1795118468291220000/{fingerprint}"
        repair_path = repair_root / "repair-timing-result.json"
        repair = read_json(repair_path)
        mapped_equivalence_path = repair_root / "equivalence/result.json"
        mapped_equivalence = read_json(mapped_equivalence_path)
        timing_run_path = repair_root / "timing/verification/result.json"
        timing_run = read_json(timing_run_path)
        measured = timing_by_fingerprint[fingerprint]
        repaired_netlist = Path(repair["mapped_netlist_equivalence"]["repaired_netlist"])

        check(
            f"functional_simulation_{fingerprint[:12]}",
            evaluation["functional_passed"] is True and simulation["simulation_passed"] is True,
            "cached candidate simulation passed on the exact compiled RTL",
        )
        check(
            f"strict_structural_check_{fingerprint[:12]}",
            candidate["strict_structural_check"]["status"] == "pass",
            "Yosys strict structural check passed",
        )
        check(
            f"mapped_netlist_equivalence_{fingerprint[:12]}",
            mapped_equivalence["status"] == "pass"
            and repair["mapped_netlist_equivalence"]["status"] == "pass",
            "original and buffer-repaired mapped netlists are sequentially equivalent for two cycles",
        )
        check(
            f"valid_nangate45_timing_{fingerprint[:12]}",
            measured["measurement_status"] == "measured"
            and measured["max_capacitance_violation_count"] == 0
            and measured["max_fanout_violation_count"] == 0
            and measured["max_slew_violation_count"] == 0
            and repair["same_constraints_as_historical_flow"] is True,
            "OpenSTA measured under unchanged SDC with zero max-cap, fanout, or slew violations",
        )

        stall_rows = []
        for proof_path in sorted(stall_summary_path.parent.glob(
            f"output-stall-lengths-*/{fingerprint}/result.json"
        )):
            proof = read_json(proof_path)
            stall_rows.append({
                "stall_lengths": [
                    proof["stall_length_output_1"],
                    proof["stall_length_output_2"],
                ],
                "status": proof["status"],
                "evidence": evidence(proof_path),
            })
        stall_pairs = {tuple(row["stall_lengths"]) for row in stall_rows}
        check(
            f"exhaustive_stall_proofs_{fingerprint[:12]}",
            len(stall_rows) == 16 and len(stall_pairs) == 16
            and all(row["status"] == "pass" for row in stall_rows),
            f"{len(stall_rows)} passing proof receipts cover all 16 stall pairs",
        )
        fixed_rows = [
            row for row in fixed_formal["candidates"]
            if row["candidate_fingerprint"] == fingerprint
        ]
        check(
            f"fixed_schedule_proofs_{fingerprint[:12]}",
            len(fixed_rows) == 3 and all(row["status"] == "pass" for row in fixed_rows),
            f"{len(fixed_rows)} passing receipts cover always-ready, delayed-ready, and periodic-stall",
        )

        formal_evidence = []
        for row in fixed_rows:
            proof_dir = Path(row["receipt_dir"])
            proof_path = proof_dir / "result.json"
            if not proof_path.exists():
                matches = list(proof_dir.rglob("result.json"))
                if len(matches) != 1:
                    raise FileNotFoundError(f"Could not resolve fixed-schedule receipt {proof_dir}")
                proof_path = matches[0]
            formal_evidence.append({
                "ready_schedule": row["ready_schedule"],
                "status": row["status"],
                "evidence": evidence(proof_path),
            })

        period_ns = measured["metrics"]["operating_period_ns"]
        latency_cycles = int(eval_metrics["observed_latency_cycles"])
        initiation_interval_cycles = int(eval_metrics["observed_initiation_interval_cycles"])
        throughput_matrices_per_second = 1_000_000_000 / (
            initiation_interval_cycles * period_ns
        )
        timing_liberty = Path(repair["mapped_netlist_equivalence"]["liberty"])
        evidence_files = [
            evidence(graph_path),
            evidence(rtl_path),
            evidence(primitive_path),
            evidence(lowering_path),
            evidence(compile_path),
            evidence(evaluation_path),
            evidence(simulation_path),
            evidence(synthesis_path),
            evidence(repair_path),
            evidence(mapped_equivalence_path),
            evidence(repaired_netlist, repair["mapped_netlist_equivalence"]["repaired_sha256"]),
            evidence(timing_run_path),
            evidence(timing_liberty, repair["mapped_netlist_equivalence"]["liberty_sha256"]),
            *[row["evidence"] for row in formal_evidence],
            *[row["evidence"] for row in stall_rows],
        ]
        outputs.append({
            "candidate_fingerprint": fingerprint,
            "candidate_id": source_candidate_id,
            "search_policy": source_row["policy"],
            "generator_checkpoints": (
                checkpoint_evidence if source_row["policy"] == "decoder_search" else []
            ),
            "search_objective": source_row["objective"],
            "search_seed": 23,
            "source_candidate_id": source_row["source_id"],
            "candidate_line_sha256": candidate_line_hashes[source_candidate_id],
            "candidate_provenance_tier": source_row["provenance_tier"],
            "proposal_action_trace": source_row["proposal"].get("action_trace", []),
            "compiler_variant": candidate["compiler_variant"],
            "architecture_graph_sha256": sha256(graph_path),
            "architecture_graph": graph,
            "rtl_sha256": sha256(rtl_path),
            "primitive_sha256": sha256(primitive_path),
            "configuration_sha256": fixed_rows[0]["config_sha256"],
            "functional_status": "pass",
            "verification": {
                "finite_simulation": {
                    "status": "pass",
                    "receipt": evidence(simulation_path),
                },
                "strict_structural_check": candidate["strict_structural_check"],
                "bounded_multi_transaction_formal": {
                    "status": "pass",
                    "solver": formal_followup["exhaustive_stall_sweep"]["solver"],
                    "global_depth_cycles": formal_followup["exhaustive_stall_sweep"]["depth_global_clock_steps"],
                    "fixed_reset_schedule": "reset at formal cycles 0 and 5; first in-flight operation is flushed",
                    "post_reset_completed_transactions": 2,
                    "stall_pairs_proven": len(stall_rows),
                    "stall_lengths_cycles": [0, 1, 2, 3],
                    "fixed_ready_schedule_proofs": formal_evidence,
                    "exhaustive_stall_proofs": stall_rows,
                    "claim_limit": formal_followup["claim_limit"],
                    "unbounded": False,
                    "arbitrary_reset_schedules": False,
                },
                "mapped_netlist_buffer_repair_equivalence": {
                    "status": "pass",
                    "method": mapped_equivalence["method"],
                    "scope": mapped_equivalence["scope"],
                    "original_netlist_sha256": mapped_equivalence["original_sha256"],
                    "repaired_netlist_sha256": mapped_equivalence["repaired_sha256"],
                    "receipt": evidence(mapped_equivalence_path),
                },
            },
            "hardware_outcome": {
                "technology": "Nangate45 typical",
                "technology_library_sha256": sha256(timing_liberty),
                "timing_scope": timing_summary["timing_scope"],
                "mapped_area_library_units_before_buffer_repair": measured["source_synthesis_area"],
                "mapped_area_library_units_after_buffer_repair": measured["repaired_synthesis_area"],
                "added_BUF_X1_cells": measured["inserted_buf_x1_count"],
                "mapped_cell_count_before_buffer_repair": synthesis["metrics"]["cell_count"],
                "mapped_cell_count_after_buffer_repair": (
                    synthesis["metrics"]["cell_count"] + measured["inserted_buf_x1_count"]
                ),
                "operating_period_ns": period_ns,
                "estimated_min_period_ns": measured["metrics"]["estimated_min_period_ns"],
                "critical_setup_path_data_delay_ns": measured["metrics"]["critical_setup_path_data_delay_ns"],
                "verified_setup_slack_ns": measured["metrics"]["verified_setup_slack_ns"],
                "verified_hold_slack_ns": measured["metrics"]["verified_hold_slack_ns"],
                "max_capacitance_violation_count": measured["max_capacitance_violation_count"],
                "max_fanout_violation_count": measured["max_fanout_violation_count"],
                "max_slew_violation_count": measured["max_slew_violation_count"],
                "latency_cycles": latency_cycles,
                "latency_ns_derived": latency_cycles * period_ns,
                "observed_initiation_interval_cycles": initiation_interval_cycles,
                "throughput_matrices_per_second_derived": throughput_matrices_per_second,
                "throughput_derivation": "1e9 / (observed initiation interval cycles × pre-layout operating period ns); estimate, not routed or silicon throughput.",
                "area_times_period": measured["repaired_synthesis_area"] * period_ns,
                "power_watts": None,
                "energy_joules": None,
                "placement_or_routing": False,
                "extracted_parasitics": False,
            },
            "evaluation_runtime_seconds": {
                "initial_matched_candidate_evaluation": evaluation["elapsed_seconds_this_invocation"],
                "initial_evaluation_tool_invocations": evaluation["cost"]["new_tool_invocations"],
                "postrepair_opensta_run": timing_run["elapsed_seconds"],
                "formal_sweep_runtime_per_candidate": None,
                "formal_sweep_runtime_note": "The saved sweep receipt records all proof results but does not report a per-candidate aggregate runtime.",
            },
            "evidence": evidence_files,
        })

    check("two_unique_candidate_graphs", len(outputs) == 2
          and len({row["candidate_fingerprint"] for row in outputs}) == 2,
          "two distinct compiled candidate fingerprints")
    check("shared_formal_stall_summary", stall_summary["status"] == "pass"
          and stall_summary["passed_count"] == 32
          and stall_summary["proof_count"] == 32,
          "the frozen exhaustive stall-sweep summary reports 32/32 passes")

    by_policy = {row["search_policy"]: row for row in outputs}
    uniform = by_policy["uniform_search"]["hardware_outcome"]
    decoder = by_policy["decoder_search"]["hardware_outcome"]
    comparison = {
        "scope": "One sampled candidate from each policy in the same seed-23 N=2 search pool; this is descriptive, not a powered policy comparison.",
        "same_task_and_compiler_variant": True,
        "uniform_candidate": by_policy["uniform_search"]["candidate_fingerprint"],
        "decoder_candidate": by_policy["decoder_search"]["candidate_fingerprint"],
        "decoder_area_change_percent_vs_uniform": percent_change(
            decoder["mapped_area_library_units_after_buffer_repair"],
            uniform["mapped_area_library_units_after_buffer_repair"],
        ),
        "decoder_period_change_percent_vs_uniform": percent_change(
            decoder["operating_period_ns"], uniform["operating_period_ns"]
        ),
        "decoder_derived_throughput_change_percent_vs_uniform": percent_change(
            decoder["throughput_matrices_per_second_derived"],
            uniform["throughput_matrices_per_second_derived"],
        ),
        "decoder_area_times_period_change_percent_vs_uniform": percent_change(
            decoder["area_times_period"], uniform["area_times_period"]
        ),
        "latency_cycles_equal": (
            decoder["latency_cycles"] == uniform["latency_cycles"]
        ),
        "initiation_interval_cycles_equal": (
            decoder["observed_initiation_interval_cycles"]
            == uniform["observed_initiation_interval_cycles"]
        ),
        "pareto_interpretation": "The decoder candidate has lower mapped area; the uniform candidate has a shorter valid period and higher derived throughput. Neither dominates.",
        "claim_limit": "These two points do not show that the learned policy beats uniform search under matched raw proposal and evaluation budgets; the decoder's area-delay product is not better.",
    }

    all_checks_pass = all(row["passed"] for row in checks)
    if not all_checks_pass:
        raise ValueError("One or more outcome-dataset checks failed.")
    manifest = {
        "schema_version": "monolith-v1-verified-generated-outcomes-v1",
        "created_on": "2026-11-22",
        "dataset_id": "verified-generated-n2-outcomes-v1",
        "provenance_tier": "verified generated architecture descendants; separate from authentic open-source RTL and external EDA datasets",
        "source_task": "N=2 signed8/acc32 matrix accelerator",
        "candidate_count": len(outputs),
        "source_candidate_pool": evidence(source_candidates_path, search_summary["source_candidates_sha256"]),
        "search_summary": evidence(search_summary_path),
        "model_checkpoints": checkpoint_evidence,
        "phase1_milestone_summary": evidence(milestone_path),
        "formal_followup": evidence(formal_followup_path),
        "fixed_schedule_formal_summary": evidence(fixed_formal_path),
        "stall_sweep_summary": evidence(stall_summary_path),
        "timing_repair_run_receipt": evidence(timing_run_receipt_path),
        "records": outputs,
        "matched_pair_comparison": comparison,
        "training_eligible": False,
        "training_exclusion_reason": "Only two candidates from one N=2 task family and one search seed are available. They are not an independent family-held-out training or evaluation set.",
        "merged_into_source_baseline_corpus": False,
        "source_baseline_counts_unchanged": {
            "historical_rows": milestone["data_readiness_followup"]["source_baseline_measurements"],
            "verified_complete_outcomes_in_that_source_baseline_tier": milestone["data_readiness_followup"]["complete_verified_ppa_outcome_rows"],
        },
        "checks": checks,
        "reproduction_command": "python3 runs/monolith-architecture-intelligence-v1/training/build_verified_candidate_outcomes.py",
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "status": "verified_outcome_dataset_written",
        "candidate_count": len(outputs),
        "checks_passed": len(checks),
        "uniform_area": uniform["mapped_area_library_units_after_buffer_repair"],
        "decoder_area": decoder["mapped_area_library_units_after_buffer_repair"],
        "uniform_period_ns": uniform["operating_period_ns"],
        "decoder_period_ns": decoder["operating_period_ns"],
        "comparison": comparison,
        "output": workspace_path(OUTPUT),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
