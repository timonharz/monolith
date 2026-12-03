"""Verify and time a single emitted UART width assignment on its actual Nangate45 map."""
import json
import time
from pathlib import Path
from inputs import CELLS, EDA, FRAME, LIBERTY, RECOVERY, binary_model, checked, ref, save, wrapper
from monolith.architecture_eda import synthesize_architecture
from monolith.architecture_timing import run_sequential_timing
from prove import prove
from workload import oracle, simulate, stimuli


def emit(width):
    if type(width) is not int or not 4 <= width < 24:
        raise ValueError("Argument must narrow the counter and exactly represent the fixed divisor")
    return [{"op": "set_parameter", "module": "txuartlite", "parameter": "TIMING_BITS", "unsigned_value": width},
            {"op": "stop"}]


def compile_edit(program):
    if not isinstance(program, list) or not program or not isinstance(program[0], dict):
        raise ValueError("Expected a complete typed UART edit")
    width = program[0].get("unsigned_value")
    if program != emit(width):
        raise ValueError("Illegal UART edit")
    return wrapper("lite").replace(".CLOCKS_PER_BAUD(8)", f".TIMING_BITS(5'd{width}),.CLOCKS_PER_BAUD(8)")


def evaluate(folder, program, candidate, baseline):
    start = time.monotonic()
    folder.mkdir()
    rendered = compile_edit(program)
    if checked(candidate["wrapper"]).read_text() != rendered:
        raise ValueError("Actual emitted argument disagrees with scored graph")
    source = checked(candidate["source"])
    adapter = folder / "uart_lite.v"
    adapter.write_text(rendered)
    files = [source, adapter]
    top = "uart_lite"
    record = {"status": "in_progress", "program": program, "typed_legal": True, "source": ref(source),
              "wrapper": ref(adapter), "hierarchy": candidate["hierarchy"], "score_time_elaboration": candidate["elaboration"],
              "parent": baseline["netlist"], "functional_pass": False, "timing_qualified": False,
              "training_eligible": False, "provenance": "generated_parameter_edit_of_pinned_upstream_source"}
    try:
        srcmodel = binary_model(folder / "source_model", files, top, False)
        synth = synthesize_architecture(files, top, folder / "synthesis", frontend="slang", liberty=LIBERTY,
                                       tool_root=EDA.parent, driving_cell="BUF_X1", output_load_ff=5.0, timeout=90)
        if synth["status"] != "complete":
            raise RuntimeError("Source synthesis failed")
        mapped = Path(synth["mapped_verilog"])
        physical = binary_model(folder / "physical_model", [mapped], top, True)
        record.update(netlist=ref(mapped), synthesis=ref(folder / "synthesis/result.json"), source_model=srcmodel, final_model=physical)
        proofs = {}
        for kind, model, mutate in (("source", srcmodel, False), ("mapped", physical, False), ("mutated", physical, True)):
            path = folder / (kind + "-proof")
            p = prove(path, "lite", model, mutate)
            proofs[kind] = ref(path / "result.json")
            if p["status"] != "passed":
                raise ValueError(f"{kind}: native proof or control not established")
        entries = stimuli(RECOVERY["lite"])
        vectors = folder / "stimulus.hex"
        vectors.write_text("".join(f"{r*512+w*256+v:03x}\n" for r, w, v in entries))
        inner = mapped.read_text()
        marker = "module uart_lite("
        if inner.count(marker) != 1:
            raise ValueError("Unexpected mapped top in mutation")
        mutant = folder / "mutant.v"
        mutant.write_text(inner.replace(marker, "module unchanged(", 1) +
            "\nmodule uart_lite(input clk,rst,wr,input [7:0] data,output tx,busy);\n"
            "unchanged impl(.clk(clk),.rst(rst),.wr(wr),.data(data^8'h01),.tx(tx),.busy(busy));\nendmodule\n")
        sims = {}
        for kind, impls in (("source", files), ("mapped", [CELLS, mapped]), ("mutated", [CELLS, mutant])):
            path = folder / (kind + "-simulation")
            observed, logs = simulate(path, "lite", impls, vectors, len(entries))
            verification = oracle(entries, RECOVERY["lite"], observed)
            wanted = "counterexample" if kind == "mutated" else "passed"
            save(path / "result.json", {**verification, **logs, "inputs": [ref(f) for f in impls], "vectors": ref(vectors)})
            sims[kind] = ref(path / "result.json")
            if verification["status"] != wanted:
                raise RuntimeError(f"{kind}: reachable waveform/control failed")
        record.update(functional_pass=True, proofs=proofs, waveforms=sims)
        timing = run_sequential_timing(mapped, top, LIBERTY, folder / "sta", clock_port="clk", reset_port=None,
                                       clock_period_ns=100, timeout=60, resume=False)
        save(folder / "timing.json", timing)
        record["timing"] = ref(folder / "timing.json")
        reference = json.loads(checked(baseline["timing"]).read_text())
        if timing["constraints"] != reference["constraints"]:
            raise ValueError("Timing assumptions differ from the original qualified hardware")
        if timing["measurement_status"] != "measured":
            raise ValueError("Operating timing point unqualified: " + timing["measurement_status"])
        v = timing["verification"]
        if v["specification"]["mapped_verilog_sha256"] != ref(mapped)["sha256"] or v["specification"]["liberty_sha256"] != ref(LIBERTY)["sha256"]:
            raise ValueError("Physical timing identity mismatch")
        if any(int(v["timing_data"][n + "_violation_count"]) for n in ("max_slew", "max_capacitance", "max_fanout")):
            raise ValueError("Electrical closure failed")
        m = timing["metrics"]
        if min(m["verified_setup_slack_ns"], m["verified_hold_slack_ns"]) < 0:
            raise ValueError("Negative operating slack")
        period = m["operating_period_ns"]
        record.update(status="qualified", timing_qualified=True,
                      metrics={"area": synth["metrics"]["cell_area_library_units"], "cells": synth["metrics"]["cell_count"],
                        "flip_flops": synth["metrics"]["ff_count"], "estimated_min_period_ns": m["estimated_min_period_ns"],
                        "operating_period_ns": period, "setup_slack_ns": m["verified_setup_slack_ns"], "hold_slack_ns": m["verified_hold_slack_ns"],
                        "frame_latency_cycles": FRAME, "initiation_interval_cycles": FRAME, "latency_ns": FRAME*period,
                        "sustained_bytes_per_second": 1e9/(FRAME*period), "power_watts": None})
    except (ValueError, RuntimeError) as err:
        record.update(status="unqualified", reason=str(err))
    record["elapsed_seconds"] = round(time.monotonic()-start, 3)
    save(folder / "result.json", record)
    return record
