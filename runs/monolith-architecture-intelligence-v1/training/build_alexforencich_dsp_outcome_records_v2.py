#!/usr/bin/env python3
"""Freeze joinable DSP source-outcome records after clean repaired timing."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TRACK = ROOT / "runs/monolith-architecture-intelligence-v1"
V1 = TRACK / "source-expansion/alexforencich-dsp-source-outcomes-v1"
V2 = TRACK / "source-expansion/alexforencich-dsp-source-outcomes-v2"
DESIGNS = ("alexforencich_dsp__dsp_mult", "alexforencich_dsp__dsp_iq_mult")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def main() -> None:
    index_path = V2 / "dataset-index.json"
    jsonl_path = V2 / "real-source-outcome-records.jsonl"
    if index_path.exists() or jsonl_path.exists():
        raise FileExistsError("Refusing to overwrite the frozen DSP outcome index")
    rows = []
    for design_id in DESIGNS:
        qualification_path = V2 / design_id / "qualification.json"
        source_record_path = V1 / design_id / "record.json"
        synthesis_path = V1 / design_id / "synthesis/result.json"
        if not all(path.is_file() for path in (qualification_path, source_record_path, synthesis_path)):
            raise FileNotFoundError(f"Missing source-outcome evidence for {design_id}")
        qualification = json.loads(qualification_path.read_text())
        source_record = json.loads(source_record_path.read_text())
        synthesis = json.loads(synthesis_path.read_text())
        direct_proof = qualification["direct_source_to_final_proof"]
        if qualification["status"] != "timing_qualified" or direct_proof["status"] != "pass":
            raise ValueError(f"Timing or source-to-final proof gate failed: {design_id}")
        final_timing_path = ROOT / qualification["repair_passes"][-1]["timing_receipt"]
        final_timing = json.loads(final_timing_path.read_text())
        electrical = final_timing["verification"]["timing_data"]
        if (final_timing["measurement_status"] != "measured"
                or any(electrical.get(field) != 0 for field in
                       ("max_capacitance_violation_count", "max_fanout_violation_count", "max_slew_violation_count"))
                or electrical.get("clock_check_violations") is not False):
            raise ValueError(f"OpenSTA electrical check failed after repair: {design_id}")
        timing_metrics = final_timing["metrics"]
        if timing_metrics.get("operating_period_ns") is None:
            raise ValueError(f"No valid OpenSTA operating period: {design_id}")
        proof_path = ROOT / direct_proof["script"]
        proof_log = ROOT / direct_proof["log"]
        record_path = V2 / design_id / "record.json"
        if record_path.exists():
            raise FileExistsError(record_path)
        row = {
            "schema_version": "monolith-authentic-source-outcome-v1",
            "record_id": design_id,
            "provenance_tier": "A_authentic_open_source_RTL_baseline_additive",
            "source": source_record["source"],
            "architecture_graph": source_record["architecture_graph"],
            "ppa_outcome": {
                "technology": "Nangate45 typical; generic research library",
                "mapped_cell_area_library_units_before_repair": qualification["area_before_repair_library_units"],
                "mapped_cell_area_library_units_after_repair": qualification["area_after_repair_library_units"],
                "area_derivation": qualification["area_derivation"],
                "mapped_cell_count_before_repair": synthesis["metrics"]["cell_count"],
                "added_BUF_X1_count": sum(p["buffer_count"] for p in qualification["repair_passes"]),
                "operating_period_ns": timing_metrics["operating_period_ns"],
                "estimated_min_period_ns": timing_metrics["estimated_min_period_ns"],
                "estimated_frequency_hz": timing_metrics["estimated_frequency_hz"],
                "critical_setup_path_data_delay_ns": timing_metrics["critical_setup_path_data_delay_ns"],
                "verified_setup_slack_ns": timing_metrics["verified_setup_slack_ns"],
                "verified_hold_slack_ns": timing_metrics["verified_hold_slack_ns"],
                "electrical_violations": {"max_capacitance": int(electrical["max_capacitance_violation_count"]),
                                          "max_fanout": int(electrical["max_fanout_violation_count"]),
                                          "max_slew": int(electrical["max_slew_violation_count"]),
                                          "clock_check": bool(electrical["clock_check_violations"])},
                "timing_status": final_timing["measurement_status"],
                "latency_cycles": None, "throughput": None, "power_watts": None,
                "physical_parasitics": False,
            },
            "verification": {
                "source_to_final_mapped_bounded_equivalence": {
                    "status": direct_proof["status"],
                    "method": "Exact upstream RTL vs final mapped netlist; Liberty sequential models; all-output miter; async2sync; two-cycle SAT with zero initial state.",
                    "scope": "Bounded source-to-mapped fidelity only. Does not establish the upstream AXI-stream functional contract.",
                    "script": direct_proof["script"], "script_sha256": direct_proof["script_sha256"],
                    "log": direct_proof["log"], "log_sha256": direct_proof["log_sha256"],
                    "final_mapped_netlist_sha256": qualification["final_mapped_netlist_sha256"],
                },
                "postmap_repair_equivalences": [p["postmap_equivalence"] for p in qualification["repair_passes"]],
                "upstream_behavioral_test": source_record["verification"]["upstream_behavioral_test"],
            },
            "receipts": {
                "source_outcome_attempt": {"path": rel(source_record_path), "sha256": sha(source_record_path)},
                "synthesis": {"path": rel(synthesis_path), "sha256": sha(synthesis_path),
                              "mapped_verilog_sha256": synthesis["output_sha256"]["mapped.v"]},
                "pre_repair_timing_failure": {"path": rel(V1 / design_id / "timing-reset-timed-v2/result.json"),
                                               "sha256": sha(V1 / design_id / "timing-reset-timed-v2/result.json")},
                "final_timing": {"path": rel(final_timing_path), "sha256": sha(final_timing_path)},
                "repair_qualification": {"path": rel(qualification_path), "sha256": sha(qualification_path)},
            },
            "dataset_admission": {
                "eligible_for_measured_source_baseline_catalog": True,
                "eligible_for_same_spec_architecture_ranking": False,
                "reason": "No upstream behavioral test was run and no same-spec architecture alternative exists; bounded proof validates mapping only.",
            },
            "limitations": [
                "The source reset is synchronous; the qualified STA run leaves reset as a timed input.",
                "The original MyHDL testbench was not run because MyHDL is absent from this environment.",
                "Area and timing are pre-layout estimates, without physical parasitics, power, or silicon results.",
            ],
        }
        record_path.write_text(json.dumps(row, sort_keys=True, indent=2, allow_nan=False) + "\n")
        rows.append(row)
    jsonl_payload = "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows)
    jsonl_path.write_text(jsonl_payload)
    index = {
        "schema_version": "monolith-authentic-source-outcomes-index-v1",
        "dataset_id": "alexforencich-dsp-source-outcomes-v2",
        "status": "complete",
        "record_count": len(rows),
        "source_families": {"alexforencich_dsp": len(rows)},
        "records_jsonl": rel(jsonl_path),
        "records_jsonl_sha256": sha(jsonl_path),
        "record_files": [rel(V2 / row["record_id"] / "record.json") for row in rows],
        "record_file_sha256": [sha(V2 / row["record_id"] / "record.json") for row in rows],
        "qualification_summary": rel(V2 / "summary.json"),
        "qualification_summary_sha256": sha(V2 / "summary.json"),
        "ranker_admission_count": 0,
        "interpretation": "Two exact source-top outcome rows across one real DSP family; suitable as measured source baselines only, not architecture alternatives or learned-search supervision.",
    }
    index_path.write_text(json.dumps(index, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(json.dumps(index, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
