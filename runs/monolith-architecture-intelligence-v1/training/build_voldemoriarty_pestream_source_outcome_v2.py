#!/usr/bin/env python3
"""Freeze PeStream area-only outcome with correctly constrained failed STA."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TRACK = ROOT / "runs/monolith-architecture-intelligence-v1"
V1 = TRACK / "source-expansion/voldemoriarty-pestream-source-outcomes-v1"
OUT = TRACK / "source-expansion/voldemoriarty-pestream-source-outcomes-v2"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def main() -> None:
    record_path, summary_path = OUT / "record.json", OUT / "summary.json"
    if record_path.exists() or summary_path.exists():
        raise FileExistsError(f"Refusing to overwrite PeStream outcome snapshot: {OUT}")
    source_record_path = V1 / "record.json"
    synthesis_path = V1 / "synthesis/result.json"
    timing_path = V1 / "timing-reset-inactive-v2/result.json"
    proof_path = V1 / "source-to-mapped-proof/attempt-v1/result.json"
    required = [source_record_path, synthesis_path, timing_path, proof_path]
    if not all(path.is_file() for path in required):
        raise FileNotFoundError("Missing PeStream source, PPA, timing, or proof receipt")
    source_record = json.loads(source_record_path.read_text())
    synthesis = json.loads(synthesis_path.read_text())
    timing = json.loads(timing_path.read_text())
    proof = json.loads(proof_path.read_text())
    mapped = Path(synthesis["mapped_verilog"])
    if (synthesis.get("status") != "complete"
            or sha(mapped) != synthesis.get("output_sha256", {}).get("mapped.v")
            or proof.get("status") != "pass"
            or proof.get("mapped_netlist_sha256") != sha(mapped)):
        raise ValueError("PeStream exact source/mapped synthesis proof gate failed")
    violations = (timing.get("reference") or {}).get("timing_data", {})
    if (timing.get("measurement_status") != "design_rule_violations"
            or violations.get("max_capacitance_violation_count") != 568
            or violations.get("max_slew_violation_count") != 773
            or timing["metrics"].get("operating_period_ns") is not None):
        raise ValueError("Expected the retained OpenSTA DRC rejection and no valid period")
    OUT.mkdir(parents=True, exist_ok=True)
    row = {
        "schema_version": "monolith-authentic-source-outcome-v1",
        "record_id": "voldemoriarty_matmul__PeStream",
        "provenance_tier": "A_authentic_open_source_RTL_baseline_additive",
        "source": source_record["source"],
        "architecture_graph": source_record["architecture_graph"],
        "ppa_outcome": {
            "technology": "Nangate45 typical; generic research library",
            "mapped_cell_area_library_units": synthesis["metrics"]["cell_area_library_units"],
            "mapped_cell_count": synthesis["metrics"]["cell_count"],
            "area_status": "measured_mapped_synthesis_estimate",
            "timing_status": "design_rule_violations",
            "operating_period_ns": None,
            "estimated_min_period_ns": None,
            "frequency_hz": None,
            "max_capacitance_violation_count": int(violations["max_capacitance_violation_count"]),
            "max_slew_violation_count": int(violations["max_slew_violation_count"]),
            "max_fanout_violation_count": int(violations["max_fanout_violation_count"]),
            "clock_check_violations": None,
            "latency_cycles": None,
            "throughput": None,
            "power": None,
            "physical_parasitics": False,
        },
        "verification": {
            "source_to_mapped_bounded_equivalence": proof,
            "upstream_behavioral_or_specification_test": source_record["verification"]["upstream_behavioral_or_specification_test"],
        },
        "receipts": {
            "source_record_and_graph_lineage": {"path": rel(source_record_path), "sha256": sha(source_record_path)},
            "synthesis": {"path": rel(synthesis_path), "sha256": sha(synthesis_path), "mapped_netlist_sha256": sha(mapped)},
            "corrected_sta_attempt": {"path": rel(timing_path), "sha256": sha(timing_path)},
            "source_to_mapped_proof": {"path": rel(proof_path), "sha256": sha(proof_path)},
        },
        "dataset_admission": {
            "eligible_for_area_only_source_baseline_catalog": True,
            "eligible_for_timing_or_architecture_ranking": False,
            "reason": "OpenSTA reported 568 max-capacitance and 773 max-slew violations; no operating period is admitted. No behavioral/specification verification was run.",
        },
        "limitations": [
            "The exact source-to-mapped SAT proof is bounded to two cycles after async2sync and establishes mapping fidelity only.",
            "The source family is an authentic Chisel-generated Verilog snapshot, but this record is not an independently verified matmul workload.",
            "Only the full-parent graph receives this area label; subregion graphs remain unlabeled.",
            "No valid timing, latency, throughput, power, physical parasitic, or silicon result is available.",
        ],
    }
    record_path.write_text(json.dumps(row, sort_keys=True, indent=2, allow_nan=False) + "\n")
    summary = {
        "schema_version": "monolith-authentic-source-outcomes-summary-v1",
        "dataset_id": "voldemoriarty-pestream-source-outcomes-v2",
        "status": "complete",
        "record_count": 1,
        "source_families": {"voldemoriarty_matmul": 1},
        "record": rel(record_path),
        "record_sha256": sha(record_path),
        "measured_area_count": 1,
        "timing_qualified_count": 0,
        "source_to_mapped_bounded_equivalence_count": 1,
        "ranker_admission_count": 0,
        "first_sta_attempt_preserved": {"path": rel(V1 / "timing/result.json"), "sha256": sha(V1 / "timing/result.json"),
                                         "status": "unsupported_active_or_unknown_async_control"},
        "corrected_reset_sta_attempt": {"path": rel(timing_path), "sha256": sha(timing_path),
                                        "status": timing["measurement_status"]},
    }
    summary_path.write_text(json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
