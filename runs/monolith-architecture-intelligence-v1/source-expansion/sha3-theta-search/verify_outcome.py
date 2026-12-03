"""Independently pair functional, area and timing evidence for a physical round."""
import hashlib
from pathlib import Path
from prepare_sources import checked, read, ref
from analyze_campaign import require


def verify_refs(value, seen=None):
    seen = set() if seen is None else seen
    if isinstance(value, dict):
        if isinstance(value.get("path"), str) and isinstance(value.get("sha256"), str):
            key = (value["path"], value["sha256"])
            if key not in seen:
                checked(value)
                seen.add(key)
        for item in value.values():
            verify_refs(item, seen)
    elif isinstance(value, list):
        for item in value:
            verify_refs(item, seen)
    return seen


def job_log(receipt_path, job):
    p = Path(job["log"])
    if not p.is_absolute():
        p = receipt_path.parent / p
    require(hashlib.sha256(p.read_bytes()).hexdigest() == job["log_sha256"], "Changed tool log")
    return p.read_text()


def verify_outcome(row, source_menu, expected_constraints, seen=None):
    verify_refs(row, seen)
    require(row["status"] == "qualified" and row["functional_pass"] and row["timing_qualified"], "Unqualified outcome")
    require(row["source"] == source_menu["programs"][str(row["mask"])] and row["program"] == row["source"]["program"], "Wrong source/program")
    require(row["original_round"] == source_menu["original_source"], "Changed original function")
    source = read(checked(row["source"]["source_proof"]))
    require(source["status"] == "proved" and source["output_bits_compared"] == 1600, "Incomplete source equivalence")
    require("no model found: SUCCESS!" in job_log(checked(row["source"]["source_proof"]), source["job"]), "Missing source proof success")
    contract = read(checked(row["source_contract"]))
    require(contract["status"] == "passed", "Unproved transaction contract")
    net = row["final_netlist"]
    gate = None
    for kind in ("original", "valid", "data"):
        entry = row["gate_proofs"][kind]
        path = checked(entry["receipt"])
        proof = read(path)
        verify_refs(proof, seen)
        expected = "proved" if kind == "original" else "counterexample"
        require(entry["status"] == proof["status"] == expected, "Unproved mapped function or surviving mutation")
        require(proof["source_files"] == [net] and proof["original_round"] == row["original_round"], "Proof covers a different netlist")
        require(proof["physical"] and proof["data_checked_when_invalid"], "Weaker transition check")
        evidence = proof["structure"]
        require(evidence["state_register_bits"] == 1601 and all(evidence[k] for k in (
            "all_registers_same_positive_clock", "all_state_observable", "no_state_feedback", "registered_outputs_independent_of_current_inputs")), "Incomplete state theorem")
        marker = "no model found: SUCCESS!" if kind == "original" else "model found: FAIL!"
        require(marker in job_log(path, proof["job"]), "Missing formal result in hashed log")
        if kind == "original":
            gate = proof
    vector_manifest = read(checked(row["simulation"]["vectors"]))
    require(vector_manifest["status"] == "oracle_crosschecked", "Unchecked independent oracle")
    for side in ("source", "mapped", "mutant"):
        path = checked(row["simulation"][side])
        sim = read(path)
        verify_refs(sim, seen)
        require(sim["cycles"] == 256 and sim["status"] == ("counterexample" if side == "mutant" else "passed"), "Incomplete simulation")
        require(sim["vectors"] == vector_manifest["vectors"], "Different simulation workload")
        if side != "source":
            require(sim["physical_binary"] == gate["binary"], "Simulation uses another map")
        log = job_log(path, sim["run"])
        require(("_COUNTEREXAMPLE" in log) if side == "mutant" else ("PASSED 256 cycles accepted=198" in log and "_COUNTEREXAMPLE" not in log), "Incorrect simulation classification")
    area = read(checked(row["area_receipt"]))
    verify_refs(area, seen)
    require(area["final_netlist"] == net and area["liberty"] == row["liberty"], "Area uses another map/library")
    timing = read(checked(row["timing"]))
    require(timing["measurement_status"] == "measured" and timing["constraints"] == expected_constraints, "Timing constraints changed or failed")
    physical = timing["verification"]["specification"]
    require(physical["mapped_verilog_sha256"] == net["sha256"] and physical["liberty_sha256"] == row["liberty"]["sha256"], "Timing uses another map/library")
    require(ref(Path(physical["mapped_verilog"])) == net, "Timing netlist path differs")
    checks = timing["verification"]["timing_data"]
    require(not checks["clock_check_violations"] and all(checks[k + "_violation_count"] == 0 for k in ("max_slew", "max_capacitance", "max_fanout")), "Electrical violation")
    metrics = row["metrics"]
    for k in ("area", "cells", "flip_flops"):
        require(metrics[k] == area[k], "Unpaired area metric")
    require(metrics["flip_flops"] == 1601 and metrics["latency_cycles"] == metrics["initiation_interval_cycles"] == 1, "Wrong interface cycles")
    for k in ("operating_period_ns", "estimated_min_period_ns"):
        require(metrics[k] == timing["metrics"][k], "Unpaired timing metric")
    for kind in ("setup", "hold"):
        require(metrics[kind + "_slack_ns"] == timing["metrics"]["verified_" + kind + "_slack_ns"] >= 0, "Invalid timing slack")
    require(metrics["latency_ns"] == metrics["operating_period_ns"] and metrics["rounds_per_second"] == 1e9 / metrics["operating_period_ns"], "Wrong latency or throughput")
    require(metrics["power_watts"] is None, "Unmeasured power label")
    return {"source_function_proofs": 1, "mapped_transition_proofs": 1,
            "formal_mutations_rejected": 2, "software_oracle_simulations": 2, "simulation_mutations_rejected": 1}
