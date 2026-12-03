"""Verify the links from original RTL to arithmetic, transactions and final-map measurements."""
import argparse
import json
import math
import re
from pathlib import Path
from statistics import mean

from arithmetic import integer_cases, word_cases
from models import CELLS, HERE, LIB, NAMES, ROOT, checked, read, ref, save
from protocol import explore
from prove_steps import CASES
from screen import OPS, oracle, pins


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_refs(value):
    if isinstance(value, dict):
        if {"path", "sha256"} <= value.keys():
            checked(value)
        else:
            for item in value.values():
                verify_refs(item)
    elif isinstance(value, list):
        for item in value:
            verify_refs(item)


def job_log(folder, job):
    log = folder / job["log"]
    require(ref(log)["sha256"] == job["log_sha256"], f"Job log changed at {log}")
    return log.read_text()


def outputs(record):
    folder = Path(record["run_dir"])
    for file, digest in record["output_sha256"].items():
        require(ref(folder / file)["sha256"] == digest, f"Output changed at {folder / file}")


def hardware_cases(name, side, index, mapped):
    binary = mapped[side + "_model"]
    expected_ff = {"source": {"cva6": 109, "picorv32": 200}, "mapped": {"cva6": 110, "picorv32": 200}}
    elapsed = 0.0
    controls = {}
    for label, cases in (("original", CASES[name]), ("output", ("return_word",)), ("transition", ("advance_digits",))):
        pointer = index["blocks"][name + "-" + label]
        artifact = checked(pointer)
        block = read(artifact)
        verify_refs(block)
        require(block["status"] == "passed" and block["binary"] == binary, "Wrong proven bit model")
        require(set(block["cases"]) == set(cases) and block["mutation"] == (None if label == "original" else label),
                "Incomplete or misidentified hardware case")
        coverage = block["instrumentation"]
        require(coverage["ff_bits"] == coverage["directly_named_ff_bits"] == expected_ff[side][name], "Unobserved state")
        if side == "mapped":
            require(block["physical_netlist"] == mapped["netlist"], "Formal and timing maps differ")
        for case in cases:
            result = block["cases"][case]
            log = job_log(artifact.parent, result["solver"])
            script = checked(result["script"]).read_text()
            require(f"-prove {case} 1" in script and "-seq 2" in script and "-set-init-def" in script
                    and "-set-init-zero" not in script, "Wrong local transition property")
            if label == "original":
                require(result["status"] == "proved" and result["solver"]["exit_code"] == 0
                        and "no model found: SUCCESS!" in log and "witness" not in result, "Unproved hardware case")
            else:
                require(result["status"] == "counterexample" and "model found: FAIL!" in log and
                        "$enddefinitions" in checked(result["witness"]).read_text(), "Missing mutation counterexample")
            elapsed += result["solver"]["elapsed_seconds"]
        controls[label] = pointer
    return controls, elapsed


def arithmetic_cases(report):
    expected_groups = {"naturals": integer_cases(), "word_signs_and_masks": word_cases()}
    require(set(report["groups"]) == set(expected_groups), "Incomplete arithmetic")
    total, seconds = 0, 0.0
    for name, (logic, decl, cases) in expected_groups.items():
        group = report["groups"][name]
        outcomes = {k: v[1] for k, v in cases.items()}
        text = [f"(set-logic {logic})", decl]
        for tag, (violation, _) in cases.items():
            text += [f'(echo "{tag}")', "(push 1)", f"(assert {violation})", "(check-sat)", "(pop 1)"]
        require(checked(group["query"]).read_text() == "\n".join(text) + "\n(exit)\n", "Different submitted query")
        require(outcomes == group["expected"] and len(outcomes) == 37 and list(outcomes.values()).count("sat") == 1
                and set(group["solvers"]) == {"z3", "cvc5"}, "Missing statement, solver or negative control")
        for solver, item in group["solvers"].items():
            lines = [s.strip('" ') for s in checked(item["log"]).read_text().splitlines()]
            observed = {tag: lines[i + 1] for i, tag in enumerate(lines[:-1]) if tag in outcomes}
            require(checked(item["log"]).read_text() == job_log(checked(group["query"]).parent, item["job"])
                    and observed == item["observed"] == outcomes and item["passed"] and item["job"]["exit_code"] == 0,
                    f"{solver} does not establish {name}")
            seconds += item["job"]["elapsed_seconds"]
        total += len(outcomes)
    return {"distinct_queries": total, "positive_lemmas": total - 2, "arithmetic_mutations": 2,
            "independent_solvers": ["z3", "cvc5"], "recorded_solver_seconds_shared_by_both_designs": seconds}


def timing_facts(design, entry, common):
    timing = read(checked(entry))
    require(timing["measurement_status"] == "measured", "Unqualified timing")
    constraints = timing["constraints"]
    require(constraints["reset_port"] == ("rst_n" if common else None) and constraints["clock_port"] == "clk" and
            constraints["clock_period_ns"] == 100 and not constraints["extracted_parasitics"], "Wrong timing scenario")
    for phase in ("reference", "verification"):
        point = timing[phase]
        outputs(point)
        spec = point["specification"]
        folder = Path(point["run_dir"])
        require(spec["mapped_verilog_sha256"] == design["netlist"]["sha256"] and spec["liberty_sha256"] == ref(LIB)["sha256"] and
                spec["top"] == design["top"] and ref(Path(spec["mapped_verilog"])) == design["netlist"], "STA input mismatch")
        values = dict(line.split(maxsplit=1) for line in (folder / "timing-data.txt").read_text().splitlines() if line.strip())
        require(values["status"] == "characterized" and point["status"] == "complete" and point["returncode"] == 0 and
                not (folder / "clock-checks.txt").read_text().strip() and not point["timing_data"]["clock_check_violations"],
                "STA clock or operating-point failure")
        require(all(float(values[f"{x}_violation_count"]) == 0 for x in ("max_slew", "max_capacitance", "max_fanout")) and
                float(values["worst_setup_slack_ns"]) >= 0 and float(values["worst_hold_slack_ns"]) >= 0, "STA violations")
        require(int(values.get("reset_case_applied", "0")) == int(common), "Unreported reset case")
        require(float(values["register_count"]) == read(checked(design["area"]))["flip_flops"], "Clock endpoint coverage")
    m = timing["metrics"]
    require(spec["constraints"]["clock_period_ns"] == m["operating_period_ns"] and
            math.isclose(float(values["worst_setup_slack_ns"]), m["verified_setup_slack_ns"], abs_tol=1e-12) and
            math.isclose(float(values["worst_hold_slack_ns"]), m["verified_hold_slack_ns"], abs_tol=1e-12),
            "STA release metric differs from the checked point")
    return m, constraints


def waveforms(name, design, work, control, period):
    packed = [int(s, 16) for s in checked(work["vectors"]).read_text().splitlines()]
    require(len(packed) == len(set(packed)) == 1024, "Missing or duplicated workload")
    waves, runtime, records = {}, {}, {}
    for mode in ("source", "mapped", "mutated"):
        ptr = work["cases"][name + "-" + mode]
        path = checked(ptr)
        rec = read(path)
        verify_refs(rec)
        require(rec["vectors"]["sha256"] == work["vectors"]["sha256"] and rec["timed_netlist"] == design["netlist"] and
                rec["mode"] == mode and rec["build"]["exit_code"] == 0, "Misbound workload")
        job_log(path.parent, rec["build"])
        log = job_log(path.parent, rec["execution"])
        runtime[mode] = rec["build"]["elapsed_seconds"] + rec["execution"]["elapsed_seconds"]
        records[mode] = ptr
        if mode == "mutated":
            require(rec["status"] == "counterexample" and rec["execution"]["exit_code"] != 0 and
                    "ARITHMETIC_MISMATCH tag=0" in log and rec["files"][1] != design["netlist"], "Missing simulation control")
            continue
        require(rec["files"] == (design["source_files"] if mode == "source" else [ref(CELLS), design["netlist"]]),
                "Wrong simulated files")
        require(rec["status"] == "passed" and rec["execution"]["exit_code"] == 0 and "COMPLETE" in log, "Incomplete workload")
        wave = read(checked(rec["waveforms"]))
        lines = re.findall(r"^RETURN (\d+) (\d+) (\d+) ([0-9a-fA-F]+) (\d+)$", log, re.M)
        resets = [int(s) for s in re.findall(r"^CANCEL (\d+)$", log, re.M)]
        require(resets == list(range(control["longest_latency_edges"])) == wave["cancelled_before_response"], "Missing reset boundary")
        require(len(lines) == 1025 + len(resets), "Missing return or recovery")
        for i, (row, fields) in enumerate(zip(wave["transactions"], lines, strict=True)):
            tag, edge, latency, word = int(fields[0]), int(fields[1]), int(fields[2]), int(fields[3], 16)
            index = i % 1024 if i < 1025 else i - 1025
            v = packed[index]
            op, a, b = v >> 96, (v >> 64) & 0xffffffff, (v >> 32) & 0xffffffff
            require(tag == (i if i < 1025 else 2000 + index) and oracle(op, a, b) == (v & 0xffffffff) == word and
                    row == dict(tag=tag, accept_edge=edge, latency=latency, word=word, op=OPS[op]), "Return mismatch")
        waves[mode] = wave
    require(waves["source"] == waves["mapped"], "RTL and map waveforms differ")
    wave = waves["mapped"]
    tx = wave["transactions"]
    intervals = [y["accept_edge"] - x["accept_edge"] for x, y in zip(tx[:1024], tx[1:1025], strict=True)]
    require(intervals == wave["back_to_back_intervals"] == [x["latency"] + 1 for x in tx[:1024]], "Wrong service interval")
    def service(indices):
        latency = [tx[i]["latency"] for i in indices]
        ii = [intervals[i] for i in indices]
        return {"requests": len(indices), "latency_range_cycles": [min(latency), max(latency)], "mean_latency_cycles": mean(latency),
                "mean_latency_ns": mean(latency) * period, "interval_range_cycles": [min(ii), max(ii)],
                "total_interval_cycles": sum(ii), "mean_initiation_interval_cycles": mean(ii),
                "mean_sustained_operations_per_second": 1e9 * len(ii) / (period * sum(ii))}
    return {"all": service(range(1024)), "by_operation": {op: service([i for i in range(1024) if tx[i]["op"] == op]) for op in OPS},
            "reset_offsets": wave["cancelled_before_response"], "waveform": read(checked(records["mapped"]))["waveforms"]}, runtime, records


def qualify(models_path, source_path, maps_path, mapped_path, arithmetic_path, protocol_path, workload_path):
    inputs = dict(models=models_path, source_steps=source_path, maps=maps_path, mapped_steps=mapped_path, arithmetic=arithmetic_path,
                  protocol=protocol_path, workload=workload_path)
    refs = {k: ref(p) for k, p in inputs.items()}
    model, source, maps, mapped, math_report, control, work = (read(p) for p in inputs.values())
    for obj, status in zip((model, source, maps, mapped, math_report, control, work),
                           ("elaborated", "passed", "measured", "passed", "passed", "passed", "passed"), strict=True):
        require(obj["status"] == status, "Unresolved prerequisite")
        verify_refs(obj)
    require(source["models"] == maps["source"] == refs["models"] and maps["source_steps"] == math_report["hardware_steps"] ==
            control["source"] == refs["source_steps"] and mapped["maps"] == work["maps"] == refs["maps"] and
            control["mapped"] == refs["mapped_steps"] and control["arithmetic"] == refs["arithmetic"] and
            work["protocol"] == refs["protocol"] and control["contract"] == model["contract"] == ref(HERE / "contract.md"),
            "Evidence originates from different runs")
    require(source["side"] == "source" and mapped["side"] == "mapped", "Missing formal side")
    require(work["vectors"] == read(checked(work["screen"]))["vectors"], "Different workload from intake")
    _, pinned = pins()
    require(read(checked(model["pins"])) == pinned, "Upstream pins changed")
    verify_refs(pinned)
    result = {"status": "qualified", "driver": ref(Path(__file__)), "evidence": refs, "contract": model["contract"],
              "pins": model["pins"], "library": ref(LIB), "vectors": work["vectors"], "designs": {},
              "arithmetic": arithmetic_cases(math_report), "method": "compositional refinement to the common RV32M transaction contract"}
    for name in NAMES:
        design = maps["designs"][name]
        orig = model["designs"][name]
        require(all(design[k] == v for k, v in orig.items()), "Source changed after verification")
        upstream = pinned[name].get("rtl_and_packages") or [pinned[name]["source"]]
        require(design["source_files"] == upstream + [design["adapter"]], "Unpinned input to synthesis")
        expected_ctrl = explore(name)
        require(expected_ctrl == control["designs"][name] and expected_ctrl["transitions"]["sampled_reset_to_initial"] ==
                expected_ctrl["reachable_control_and_scoreboard_states"], "Incomplete reset or controller coverage")
        elaboration, synthesis, area = (read(checked(design[k])) for k in ("elaboration", "synthesis", "area"))
        for run, dependencies in ((elaboration, design["source_files"]), (synthesis, design["source_files"] + [ref(LIB)])):
            outputs(run)
            require(run["status"] == "complete" and run["specification"]["source"]["dependency_sha256"] ==
                    {str(checked(f)): f["sha256"] for f in dependencies}, "Unbound elaboration or synthesis inputs")
        require(ref(Path(elaboration["hierarchical_json"])) == design["hierarchy"] and area["final_netlist"] == design["netlist"] and
                area["liberty"] == ref(LIB) and area["cells"] == sum(area["cell_counts_by_type"].values()), "Physical artifact mismatch")
        verify_refs(area)
        raw_area = read(checked(area["statistics"]))["modules"]["\\" + design["top"]]
        require(raw_area["area"] == area["area"] and raw_area["num_cells_by_type"] == area["cell_counts_by_type"], "Bad area")
        require(not design["repairs"] and synthesis["output_sha256"]["mapped.v"] == design["netlist"]["sha256"],
                "A changed timing netlist requires a new post-repair qualification")
        binary_records = {}
        for side in ("source", "mapped"):
            folder = checked(design[side + "_model"]).parent
            command = (folder / "binary.ys").read_text()
            binary_records[side] = [ref(folder / "binary.ys"), ref(folder / "build.json")]
            if side == "source":
                require([json.loads(s) for s in (folder / "sources.f").read_text().splitlines()] ==
                        ["--top", design["top"], *map(str, map(checked, design["source_files"]))], "Formal filelist mismatch")
                binary_records[side].append(ref(folder / "sources.f"))
            else:
                require(str(checked(design["netlist"])) in command and str(LIB) in command, "Wrong gate elaboration")
            require("write_json binary.json" in command and "Executing JSON backend" in job_log(folder, read(folder / "build.json")),
                    "Missing proof model build")
        src_cases, src_sec = hardware_cases(name, "source", source, design)
        map_cases, map_sec = hardware_cases(name, "mapped", mapped, design)
        metrics, policy = timing_facts(design, design["timing"], True)
        if name == "picorv32":
            extra, _ = timing_facts(design, design["timed_sync_reset"], False)
            require(extra["operating_period_ns"] == metrics["operating_period_ns"], "Timed synchronous reset changes period")
        service, simulation_time, simulations = waveforms(name, design, work, expected_ctrl, metrics["operating_period_ns"])
        result["designs"][name] = {**design, "area_metrics": {k: area[k] for k in ("area", "cells", "flip_flops", "cell_counts_by_type")},
            "timing_metrics": metrics, "timing_policy": policy, "source_cases": src_cases, "mapped_cases": map_cases,
            "proof_model_builds": binary_records, "controller": expected_ctrl, "service": service, "simulations": simulations,
            "evaluation_runtime_seconds": {"source_elaboration": elaboration["elapsed_seconds"], "synthesis": synthesis["elapsed_seconds"],
                "common_timing": read(checked(design["timing"]))["elapsed_seconds"], "source_sat_including_mutants": src_sec,
                "mapped_sat_including_mutants": map_sec, "simulation_build_and_run": simulation_time,
                "area_recount": area["job"]["elapsed_seconds"]}}
    require(result["designs"]["cva6"]["timing_policy"] == result["designs"]["picorv32"]["timing_policy"], "Unmatched physical policies")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("models", "source", "maps", "mapped", "arithmetic", "protocol", "workload", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    report = qualify(*(d.resolve() / "result.json" for d in (a.models, a.source, a.maps, a.mapped, a.arithmetic)),
                     a.protocol.resolve(), a.workload.resolve() / "result.json")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    save(a.out, report)
    print(report["status"], {n: d["service"]["all"] for n, d in report["designs"].items()})
