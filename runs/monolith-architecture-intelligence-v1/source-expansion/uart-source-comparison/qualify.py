"""Join native induction and reachable waveforms to final-netlist Nangate45 timing."""
import argparse
import json
from pathlib import Path

from inputs import CORES, FRAME, HERE, LIBERTY, RECOVERY, checked, ref, save
from monolith.architecture_timing import run_sequential_timing


def read(path):
    return json.loads(path.read_text())


def read_ref(pointer):
    return read(checked(pointer))


def verify_checks(design, name, formal, workloads):
    evidence = {}
    for kind in ("source", "mapped", "mapped_mutant"):
        label = f"{name}_{kind}"
        mutant = kind.endswith("mutant")
        layer = "mapped" if mutant else kind
        pr = formal["cases"][label]["receipt"]
        proof = read_ref(pr)
        if proof["input_model"] != design[layer + "_model"] or proof["status"] != "passed":
            raise ValueError(f"Unqualified model in {label}")
        checked(proof["input_model"])
        for field in ("physical", "property", "invariant"):
            checked(proof[field])
        expected = "counterexample" if mutant else "proved"
        required = {"step"} if mutant else {"step", "reset"}
        if set(proof["cases"]) != required:
            raise ValueError(f"Missing proof case in {label}")
        for case in proof["cases"].values():
            if case["status"] != expected:
                raise ValueError(f"Unexpected SAT classification in {label}")
            solver = case["solver"]
            checked(case["script"])
            file = checked(pr).parent / solver["log"]
            if ref(file)["sha256"] != solver["log_sha256"]:
                raise ValueError(f"Solver log changed in {label}")
            token = "model found: FAIL!" if mutant else "no model found: SUCCESS!"
            if token not in file.read_text():
                raise ValueError(f"Missing SAT result in {label}")
            if mutant:
                checked(case["witness"])
        sr = workloads["cases"][label]["receipt"]
        sim = read_ref(sr)
        if sim["status"] != ("counterexample" if mutant else "passed"):
            raise ValueError(f"Unexpected functional status in {label}")
        for cmd in (sim["build"], sim["run"]):
            if ref(checked(sr).parent / cmd["log"])["sha256"] != cmd["log_sha256"]:
                raise ValueError(f"Simulation log changed in {label}")
        for file in [*sim["files"], sim["bench"], sim["vectors"]]:
            checked(file)
        if not mutant:
            if (sim["distinct_completed_bytes"], sim["observed_minimum_ii_edges"], sim["frame_clocks_checked"],
                sim["observed_recovery_edges"]) != (256, FRAME, FRAME, [RECOVERY[name]]):
                raise ValueError(f"Incomplete throughput/reset workload in {label}")
            if layer == "mapped" and design["netlist"] not in sim["files"]:
                raise ValueError("Measured netlist differs from simulation")
        elif sim["expected_busy_tx"][1] == sim["observed_busy_tx"][1]:
            raise ValueError("Expected an observable serialized-data mutation")
        evidence[kind] = {"proof": pr, "simulation": sr}
    return evidence


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("models", "proof", "workload", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    models_ptr = ref(args.models.resolve() / "result.json")
    models = read_ref(models_ptr)
    formal_ptr = ref(args.proof.resolve() / "result.json")
    work_ptr = ref(args.workload.resolve() / "result.json")
    formal, workloads = read_ref(formal_ptr), read_ref(work_ptr)
    if formal["models"] != models_ptr or workloads["models"] != models_ptr:
        raise ValueError("The proof and workload campaigns used different inputs")
    record = {"driver": ref(Path(__file__)), "models": models_ptr, "proof": formal_ptr,
              "workload": work_ptr, "contract": ref(HERE / "contract.md"), "pins": models["pins"],
              "library": ref(LIBERTY), "designs": {}, "status": "in_progress"}
    policy = None
    for name in CORES:
        design = models["designs"][name]
        evidence = verify_checks(design, name, formal, workloads)
        syn = read_ref(design["synthesis"])
        hierarchy = read_ref(design["elaboration"])
        if (syn["output_sha256"]["mapped.v"] != design["netlist"]["sha256"]
                or hierarchy["output_sha256"]["hierarchy.json"] != design["hierarchy"]["sha256"]):
            raise ValueError("Netlist or hierarchy digest disagrees with EDA")
        folder = out / name
        folder.mkdir()
        timing = run_sequential_timing(checked(design["netlist"]), "uart_" + name, LIBERTY,
                                       folder / "sta", clock_port="clk", reset_port=None,
                                       clock_period_ns=100, timeout=60, resume=False)
        save(folder / "timing.json", timing)
        policy_here = timing["constraints"]
        if policy is not None and policy != policy_here:
            raise ValueError("Different UART timing constraints")
        policy = policy_here
        status = timing["measurement_status"]
        row = {**design, "correctness": evidence, "timing": ref(folder / "timing.json"),
               "measurement_status": status}
        record["designs"][name] = row
        if status == "measured":
            v = timing["verification"]
            metrics = timing["metrics"]
            if (v["specification"]["mapped_verilog_sha256"] != design["netlist"]["sha256"] or
                v["specification"]["liberty_sha256"] != models["liberty"]["sha256"]):
                raise ValueError("STA identity mismatch")
            for key in ("max_slew", "max_capacitance", "max_fanout"):
                if int(v["timing_data"][key + "_violation_count"]):
                    raise ValueError("Electrical closure failed")
            if min(metrics["verified_setup_slack_ns"], metrics["verified_hold_slack_ns"]) < 0:
                raise ValueError("Negative operating slack")
            period = metrics["operating_period_ns"]
            row["metrics"] = {"area": syn["metrics"]["cell_area_library_units"],
                              "cells": syn["metrics"]["cell_count"], "flops": syn["metrics"]["ff_count"],
                              **metrics, "frame_duration_cycles": FRAME, "initiation_interval_cycles": FRAME,
                              "frame_duration_ns": FRAME * period, "sustained_bytes_per_second": 1e9 / (FRAME * period),
                              "reset_release_to_ready_cycles": RECOVERY[name]}
        save(out / "result.json", record)
        print(name, status, row.get("metrics", {}).get("operating_period_ns"), flush=True)
    record["status"] = "qualified" if all(c["measurement_status"] == "measured" for c in record["designs"].values()) else "unqualified_timing"
    save(out / "result.json", record)
    if record["status"] != "qualified":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
