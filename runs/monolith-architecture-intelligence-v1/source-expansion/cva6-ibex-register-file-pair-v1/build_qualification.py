#!/usr/bin/env python3
"""Qualify the authentic CVA6/Ibex 32x32 FF register-file comparison."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from run_hardware import LIBERTY, ROOT, RUN, TOPS


OUT = RUN / "qualification-v1"


def ref(path: Path) -> dict[str, str]:
    return {"path": path.relative_to(ROOT).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def require(condition: bool, message: str, checks: list[str]) -> None:
    if not condition:
        raise ValueError(message)
    checks.append(message)


def proof(path: Path, expected: str, checks: list[str]) -> dict:
    status_path = path / "status"
    log_path = path / "logfile.txt"
    require(status_path.read_text().split()[0] == expected,
            f"{path.name} status {expected}", checks)
    require(f"DONE ({expected}" in log_path.read_text(),
            f"{path.name} log {expected}", checks)
    return {"status": expected, "status_file": ref(status_path), "log": ref(log_path)}


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    checks: list[str] = []
    pins_path = RUN / "source-pins-v1.json"
    pins = read(pins_path)
    require(pins["cva6"]["original_register_file"]["sha256"] ==
            ref(ROOT / pins["cva6"]["original_register_file"]["path"])["sha256"],
            "CVA6 original RTL hash", checks)
    require(pins["ibex"]["original_source_files"][-1]["sha256"] ==
            ref(ROOT / pins["ibex"]["original_source_files"][-1]["path"])["sha256"],
            "Ibex original RTL hash", checks)
    source_pair = proof(RUN / "source-proof-v2", "PASS", checks)
    source_oracle = proof(RUN / "oracle-proof-v1", "PASS", checks)
    workload_path = RUN / "mapped-workload-v1/result.json"
    workload = read(workload_path)
    require(workload["status"] == "pass" and workload["clocked_write_accepts"] == 1021,
            "1021 mapped and source write transactions", checks)
    require(workload["consecutive_write_pairs"] == 1018 and
            workload["read_check_events"] == 2047,
            "repeated writes and two-port read workload", checks)
    require(workload["asynchronous_read_latency_cycles"] == 0 and
            workload["write_to_sampled_read_latency_edges"] == 1 and
            workload["write_acceptance_initiation_interval_cycles"] == 1,
            "explicit read and write timing semantics", checks)
    candidates = {}
    timing_policy = None
    technology_digest = ref(LIBERTY)["sha256"]
    for name, top in TOPS.items():
        base = RUN / "candidates" / name
        graph_path = base / "graph.json"
        graph = read(graph_path)
        require(graph["authentic_source"] is True and graph["top_modules"] == [top]
                and graph["hierarchy_acyclic"] is True,
                f"{name} authentic hierarchical source graph", checks)
        original_module = "ariane_regfile" if name == "cva6" else "ibex_register_file_ff"
        require(any(module.startswith(original_module) for module in graph["modules"]),
                f"{name} original module retained in graph", checks)
        elaboration_path = base / "elaboration/result.json"
        synthesis_path = base / "synthesis/result.json"
        timing_path = base / "timing/result.json"
        elaboration, synthesis, timing = (read(p) for p in
                                          (elaboration_path, synthesis_path, timing_path))
        require(elaboration["status"] == "complete" and synthesis["status"] == "complete",
                f"{name} elaboration and synthesis complete", checks)
        require(synthesis["metrics"]["ff_count"] == 992 and
                synthesis["metrics"]["latch_cell_count"] == 0,
                f"{name} 31x32 flop storage without latches", checks)
        require(timing["measurement_status"] == "measured" and
                timing["metrics"]["operating_period_ns"] is not None,
                f"{name} valid sequential timing", checks)
        require(timing["metrics"]["verified_setup_slack_ns"] >= 0 and
                timing["metrics"]["verified_hold_slack_ns"] >= 0,
                f"{name} setup and hold pass", checks)
        for phase in ("reference", "verification"):
            data = timing[phase]["timing_data"]
            require(all(data[key] == 0 for key in
                        ("max_capacitance_violation_count", "max_slew_violation_count",
                         "max_fanout_violation_count")),
                    f"{name} {phase} electrical checks pass", checks)
        if timing_policy is None:
            timing_policy = timing["constraints"]
        else:
            require(timing_policy == timing["constraints"],
                    "identical OpenSTA constraints", checks)
        map_result_path = base / "source-map-miter-v1/result.json"
        map_result = read(map_result_path)
        require(map_result["status"] == "pass" and map_result["proof_status"] == "PASS",
                f"{name} exact source-to-final-map PDR", checks)
        require(map_result["mapped"]["sha256"] ==
                ref(Path(synthesis["mapped_verilog"]))["sha256"],
                f"{name} proof map equals timed map", checks)
        map_proof = proof(base / "source-map-miter-v1/proof", "PASS", checks)
        miter = (base / "source-map-miter-v1/source_map_miter.v").read_text()
        require("assert (src_a == map_a);" in miter and
                "assert (src_b == map_b);" in miter,
                f"{name} both read outputs asserted", checks)
        mutation_path = base / "source-map-mutant-v1/result.json"
        mutation = read(mutation_path)
        require(mutation["status"] == "expected_counterexample" and
                mutation["proof_status"] == "FAIL",
                f"{name} corrupted mapped read detected", checks)
        mutant_proof = proof(base / "source-map-mutant-v1/proof", "FAIL", checks)
        require((base / "source-map-mutant-v1/proof/engine_0/trace.vcd").is_file(),
                f"{name} mutation counterexample trace retained", checks)
        old_eqy_path = base / "source-map-eqy-v1/result.json"
        old_eqy = read(old_eqy_path)
        require(old_eqy["status"] == "fail",
                f"{name} prior automatic EQY failure preserved", checks)
        metrics = timing["metrics"]
        area = synthesis["metrics"]["cell_area_library_units"]
        period = metrics["operating_period_ns"]
        require(area > 0 and period > 0, f"{name} positive area and period", checks)
        candidates[name] = {
            "candidate_id": f"{name}__rv32i_ff_register_file_32x32",
            "source_family": name,
            "original_module": pins[name]["original_register_file"] if name == "cva6" else
                               ref(ROOT / pins[name]["original_source_files"][-1]["path"]),
            "graph": ref(graph_path),
            "elaboration": ref(elaboration_path),
            "synthesis": ref(synthesis_path),
            "timing": ref(timing_path),
            "source_to_final_map": {"receipt": ref(map_result_path), "proof": map_proof},
            "mutation_control": {"receipt": ref(mutation_path), "proof": mutant_proof},
            "automatic_eqy_failed_attempt": ref(old_eqy_path),
            "area_library_units": area,
            "mapped_cell_count": synthesis["metrics"]["cell_count"],
            "flip_flop_count": synthesis["metrics"]["ff_count"],
            "minimum_period_ns": metrics["estimated_min_period_ns"],
            "operating_period_ns": period,
            "verified_setup_slack_ns": metrics["verified_setup_slack_ns"],
            "verified_hold_slack_ns": metrics["verified_hold_slack_ns"],
            "clocked_write_accepts": workload["clocked_write_accepts"],
            "write_acceptance_initiation_interval_cycles": 1,
            "write_to_sampled_read_latency_edges": 1,
            "asynchronous_read_latency_cycles": 0,
            "derived_max_accepted_writes_per_second": 1e9 / period,
            "power_watts": None,
            "runtime_seconds": {
                "elaboration": elaboration["elapsed_seconds"],
                "synthesis": synthesis["elapsed_seconds"],
                "timing": timing["elapsed_seconds"],
                "source_to_final_map": map_result["elapsed_seconds"],
                "shared_workload_compilation": workload["compile_seconds"],
                "shared_workload_simulation": workload["simulation_seconds"],
            },
        }
    cva6, ibex = candidates["cva6"], candidates["ibex"]
    result = {
        "schema_version": "monolith-cva6-ibex-register-file-qualification-v1",
        "status": "qualified",
        "pair_id": "cva6__ibex__rv32i_ff_register_file_32x32",
        "provenance_tier": "authentic_original_rtl",
        "functional_contract": pins["research_adapter_contract"],
        "source_pins": ref(pins_path),
        "source_pair_unbounded_proof": source_pair,
        "independent_oracle_unbounded_proof": source_oracle,
        "mapped_workload": ref(workload_path),
        "technology": {"name": "Nangate45 typical", "library": ref(LIBERTY)},
        "timing_constraints": timing_policy,
        "candidates": candidates,
        "area_reduction_cva6_vs_ibex_fraction": (
            ibex["area_library_units"] - cva6["area_library_units"]
        ) / ibex["area_library_units"],
        "period_reduction_cva6_vs_ibex_fraction": (
            ibex["operating_period_ns"] - cva6["operating_period_ns"]
        ) / ibex["operating_period_ns"],
        "claim_limits": (
            "Two unedited upstream FF register-file implementations under an explicit "
            "research adapter. Formal proofs model reset at clock edges, with arbitrary later "
            "reads, writes and resets; they do not prove asynchronous pulses between edges. "
            "Read access is combinational (zero clock cycles); one-edge write-to-sampled-read "
            "and one-write-per-cycle labels belong to the defined workload. Area and timing "
            "are pre-layout Nangate45 estimates, not power, routed PPA or silicon. Both sources "
            "use the same 31x32 FF-bank architecture, so the small observed PPA gap is an "
            "implementation comparison, not a Monolith-generated architectural advance."
        ),
        "training_ready": False,
        "training_readiness_reason": (
            "One added authentic pair cannot satisfy the existing ten-pair and independent "
            "held-out source-family/task component gates."
        ),
        "quality_audit": {"passed_check_count": len(checks), "checks": checks},
        "reproduction_commands": [
            f"./.venv/bin/python {Path(RUN / 'run_hardware.py').relative_to(ROOT)} {{cva6|ibex}} {{elaboration|synthesis|timing}}",
            f"./.venv/bin/python {Path(RUN / 'run_source_map_miter.py').relative_to(ROOT)} {{cva6|ibex}}",
            f"./.venv/bin/python {Path(RUN / 'run_map_mutation_control.py').relative_to(ROOT)} {{cva6|ibex}}",
            f"./.venv/bin/python {Path(RUN / 'build_graphs.py').relative_to(ROOT)}",
            f"./.venv/bin/python {Path(RUN / 'run_mapped_workload.py').relative_to(ROOT)}",
            f"./.venv/bin/python {Path(__file__).relative_to(ROOT)}",
        ],
    }
    OUT.mkdir(parents=True)
    (OUT / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": result["status"], "pair_id": result["pair_id"],
                      "checks": len(checks),
                      "area_reduction_fraction": result["area_reduction_cva6_vs_ibex_fraction"],
                      "period_reduction_fraction": result["period_reduction_cva6_vs_ibex_fraction"]},
                     sort_keys=True))


if __name__ == "__main__":
    main()
