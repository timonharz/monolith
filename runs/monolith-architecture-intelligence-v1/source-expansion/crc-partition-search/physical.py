"""Verify exact final CRC netlists and measure only electrically closed operating points."""
import copy
import json
import time
from pathlib import Path
from edits import DOMAIN, EDA, FILES, HERE, affine_check, checked, emit, execute, key, mapped_sim, proof_ir, ref, render, samples, save
from campaign import CELLS, LIB, synthesize_architecture, run_sequential_timing


def native(folder, ir, model_ref, mutant=False):
    folder.mkdir()
    m = copy.deepcopy(ir)
    bits = m["netnames"]["impl.state_reg"]["bits"]
    if len(bits) != 32 or not all(isinstance(b, int) for b in bits):
        raise ValueError("Missing complete retained CRC feedback state")
    for w in m["netnames"].values():
        w["attributes"].pop("init", None)
    m["attributes"].pop("top", None)
    m["ports"]["feedback"] = {"direction": "output", "bits": bits}
    m["netnames"]["feedback"] = {"hide_name": 0, "attributes": {}, "bits": bits}
    (folder / "physical.json").write_text(json.dumps({"modules": {"physical": m}}, separators=(",", ":")))
    byte = "(data_in^8'h01)" if mutant else "data_in"
    bench = folder / "check.sv"
    bench.write_text(f"""module check(input clk,rst,data_in_valid,input [7:0] data_in,output invariant,correct);
wire [31:0] crc,feedback; physical dut(.clk(clk),.rst(rst),.data_in_valid(data_in_valid),.data_in({byte}),.crc_out(crc),.feedback(feedback));
function automatic [31:0] update(input [31:0] crc0,input [7:0] d);
  integer k; reg [31:0] v;
  begin v=~crc0; for(k=0;k<8;k=k+1) v=(v>>1)^((v[0]^d[k])?32'hedb88320:32'b0); update=~v; end
endfunction
reg [31:0] expected;
always @(posedge clk) expected <= rst ? 32'b0 : data_in_valid ? update(crc,data_in) : crc;
assign invariant=(feedback==~crc);
assign correct=invariant && (expected==crc);
endmodule
""")
    cases = {}
    modes = {"induction": "-set-at 1 invariant 1"}
    if not mutant:
        modes["reset"] = "-set-at 1 rst 1"
    for name, premise in modes.items():
        script = folder / (name + ".ys")
        script.write_text("read_json physical.json\nread_verilog -sv check.sv\nprep -top check -flatten\n"
                          f"sat -seq 2 {premise} -prove-skip 1 -prove correct 1 -dump_vcd {name}.vcd -verify\n")
        sol = execute([EDA / "yosys", "-s", script.name], folder, name + ".log", 45)
        log = (folder / sol["log"]).read_text()
        if sol["status"] == "finished" and "no model found: SUCCESS!" in log:
            status = "proved"
        elif "model found: FAIL!" in log and (folder / (name + ".vcd")).exists():
            status = "counterexample"
        else:
            status = sol["status"]
        row = {"status": status, "solver": sol, "script": ref(script)}
        if status == "counterexample":
            row["witness"] = ref(folder / (name + ".vcd"))
        cases[name] = row
    result = {"source_binary": model_ref, "property": ref(bench), "instrumented_netlist": ref(folder / "physical.json"),
              "cases": cases, "mutation": "invert incoming byte bit zero" if mutant else None,
              "status": "passed" if all(c["status"] == ("counterexample" if mutant else "proved") for c in cases.values()) else "unresolved"}
    save(folder / "result.json", result)
    return result


def evaluate(folder, choice, compiled, certificate, parent_timing):
    folder.mkdir()
    start = time.monotonic()
    files = [checked(r) for r in compiled["sources"]]
    program = emit(choice)
    if program != compiled["program"] or files[1].read_text() != render(program, FILES[1].read_text()):
        raise ValueError("Emitted source does not match scored candidate")
    source = json.loads(checked(certificate).read_text())
    if source["program"] != program or source["sources"] != compiled["sources"]:
        raise ValueError("Wrong source certificate")
    record = {"program": program, "sources": compiled["sources"], "graph": compiled["graph"],
              "hierarchy": compiled["hierarchy"], "source_certificate": certificate,
              "legal": True, "correct": False, "qualified": False, "training_eligible": False,
              "provenance": "generated_byte_update_partition", "status": "in_progress"}
    try:
        ir = json.loads(checked(source["binary_ir"]).read_text())["modules"]["crc_split"]
        if affine_check(ir) != source["algebraic_certificate"]:
            raise ValueError("Source recurrence replay failed")
        pro = native(folder / "source-native", ir, source["binary_ir"])
        if pro["status"] != "passed":
            raise ValueError("Source native proof incomplete")
        samples(folder)
        vectors = folder / "vectors.hex"
        source_sim = mapped_sim(folder, "crc_split", files, vectors, "source")
        synth = synthesize_architecture(files, "crc_split", folder / "synthesis", frontend="slang", liberty=LIB,
                    tool_root=EDA.parent, driving_cell="BUF_X1", output_load_ff=5.0, timeout=90)
        if synth["status"] != "complete":
            raise ValueError("Synthesis did not complete")
        mapped = Path(synth["mapped_verilog"])
        proofdir = folder / "mapped-proof"
        proofdir.mkdir()
        gate, build = proof_ir(proofdir, [mapped], "crc_split", True)
        final_ir = ref(proofdir / "binary.json")
        cert = affine_check(gate)
        save(proofdir / "algebra.json", {"certificate": cert, "build": build, "binary_ir": final_ir})
        record.update(mapped_netlist=ref(mapped), synthesis=ref(folder / "synthesis/result.json"), final_model=final_ir,
                      source_native=ref(folder / "source-native/result.json"), final_algebra=ref(proofdir / "algebra.json"))
        for label, corrupt in (("final-native", False), ("mutated-native", True)):
            proof = native(folder / label, gate, final_ir, corrupt)
            record[label] = ref(folder / label / "result.json")
            if proof["status"] != "passed":
                raise ValueError("Final native proof/control unresolved: " + label)
        final_sim = mapped_sim(folder, "crc_split", [CELLS, mapped], vectors, "mapped")
        text = mapped.read_text()
        if text.count("module crc_split(") != 1:
            raise ValueError("Unexpected final top for mutation")
        mutant = folder / "corrupt-input.v"
        mutant.write_text(text.replace("module crc_split(", "module preserved(", 1) +
            "\nmodule crc_split(input clk,rst,data_in_valid,input [7:0] data_in,output [31:0] crc_out);\n"
            "preserved impl(.clk(clk),.rst(rst),.data_in_valid(data_in_valid),.data_in(data_in^8'h01),.crc_out(crc_out));\nendmodule\n")
        bad = mapped_sim(folder, "crc_split", [CELLS, mutant], vectors, "corrupt", mutant=True)
        save(folder / "workloads.json", {"source": source_sim, "final": final_sim, "mutation": bad, "functional_cells": ref(CELLS),
                    "mutated_physical": ref(mutant), "map": ref(mapped), "stimulus": ref(vectors)})
        record.update(correct=True, workloads=ref(folder / "workloads.json"))
        t = run_sequential_timing(mapped, "crc_split", LIB, folder / "sta", clock_port="clk", reset_port=None,
                                  reset_inactive_value=0, clock_period_ns=100, timeout=60, resume=False)
        save(folder / "timing.json", t)
        record["timing"] = ref(folder / "timing.json")
        if t["constraints"] != parent_timing["constraints"] or t["measurement_status"] != "measured":
            raise ValueError("Operating timing point unqualified: " + t["measurement_status"])
        v, tm = t["verification"], t["metrics"]
        if (v["specification"]["mapped_verilog_sha256"] != ref(mapped)["sha256"] or v["specification"]["liberty_sha256"] != ref(LIB)["sha256"]
                or any(int(v["timing_data"][n + "_violation_count"]) for n in ("max_slew", "max_capacitance", "max_fanout"))
                or v["timing_data"]["clock_check_violations"] or min(tm["verified_setup_slack_ns"], tm["verified_hold_slack_ns"]) < 0):
            raise ValueError("Identity/electrical/slack requirement failed")
        period = tm["operating_period_ns"]
        record.update(status="qualified", qualified=True, metrics={"area": synth["metrics"]["cell_area_library_units"],
            "cells": synth["metrics"]["cell_count"], "flops": synth["metrics"]["ff_count"],
            "estimated_min_period_ns": tm["estimated_min_period_ns"], "operating_period_ns": period,
            "setup_slack_ns": tm["verified_setup_slack_ns"], "hold_slack_ns": tm["verified_hold_slack_ns"],
            "latency_cycles": 1, "ii_cycles": 1, "latency_ns": period, "bytes_per_second": 1e9/period, "power_watts": None})
    except (AssertionError, ValueError, RuntimeError) as err:
        record.update(status="unqualified", reason=f"{type(err).__name__}: {err}")
    record["elapsed_seconds"] = round(time.monotonic()-start, 3)
    save(folder / "result.json", record)
    return record
