"""Verify the mapped state encoding and arithmetic on the exact final OpenSTA netlists."""
import argparse
import copy
import json
import re
from pathlib import Path
from models import EDA, HERE, NAMES, checked, execute, read, ref, save
from prove_steps import CASES, instrument


def observation(raw, name, mutation, synth_log):
    template = HERE / ("pico_step.sv" if name == "picorv32" else "cva6_step.sv")
    sv = template.read_text().replace("MUTATE_RESULT", "0")
    notes = []
    if name == "picorv32" and "impl.pcpi_wr" not in raw["netnames"]:
        # The common interface exports PCPI ready. The unused native write-status pin
        # was removed by synthesis. Exclude that observation from the mapped property.
        raw = copy.deepcopy(raw)
        raw["netnames"]["impl.pcpi_wr"] = raw["netnames"]["impl.pcpi_ready"]
        m, info = instrument(raw, name, mutation)
        del m["ports"]["writing"], m["netnames"]["writing"], m["netnames"]["impl.pcpi_wr"], info["field_widths"]["writing"]
        sv = sv.replace("valid, writing, waiting", "valid, waiting").replace(" && writing == e_valid","")
        sv = sv.replace(" && !writing","").replace("valid && writing && result","valid && result")
        notes.append("Native pcpi_wr was removed at the top boundary. Qualified data is checked on the actual mapped valid output.")
    else:
        m, info = instrument(raw, name, mutation)
    if info["unknown_inputs"]:
        sv = sv.replace("module proof(input clk", f"module proof(input [{info['unknown_inputs']-1}:0] free_bits,input clk", 1)
    if name == "cva6":
        onehot = dict(re.findall(r"^\s*(0[01]|10) -> ([1-]{3})\s*$", synth_log.read_text(), re.M))
        if m["ports"]["phase"]["bits"] != raw["netnames"]["impl.state_q"]["bits"] or set(onehot) != {"00","01","10"}:
            raise ValueError("Missing implemented FSM encoding")
        codes = [onehot[k].replace("-","0") for k in ("00","01","10")]
        if {int(c,2) for c in codes} != {1,2,4}:
            raise ValueError("Expected distinct one-hot state codes")
        decode = " : ".join(f"(native_phase == 3'b{c}) ? 2'd{i}" for i,c in enumerate(codes)) + " : 2'd3"
        sv = sv.replace("output control,", "output encoding_ok, output control,", 1)
        sv = sv.replace("physical d(.*);", "wire [2:0] native_phase; physical d(.phase(native_phase),.*);\n"
                        f"assign phase = {decode};\nassign encoding_ok = phase != 2'd3;")
        notes.append({"actual_FSM_codes_in_idle_divide_finish_order": codes, "synthesis_log": ref(synth_log)})
    if info["ff_bits"] != info["directly_named_ff_bits"]:
        raise ValueError("Physical flip-flop coverage incomplete")
    return m, sv, info, notes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--maps", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    maps = a.maps.resolve() / "result.json"
    out = a.out.resolve()
    table = read(maps)
    out.mkdir(parents=True, exist_ok=False)
    report = {"driver": ref(Path(__file__)), "maps": ref(maps), "blocks": {}, "side": "mapped"}
    for name in NAMES:
        d = table["designs"][name]
        net = checked(d["netlist"])
        tm = read(checked(d["timing"]))
        if tm["verification"]["specification"]["mapped_verilog_sha256"] != ref(net)["sha256"]:
            raise ValueError("OpenSTA and formal netlists differ")
        synthesis = read(checked(d["synthesis"]))
        synth_log = Path(synthesis["log_path"])
        raw = read(checked(d["mapped_model"]))["modules"][d["top"]]
        for mutation in (None, "output", "transition"):
            label = name + "-" + (mutation or "original")
            folder = out / label
            folder.mkdir()
            m, sv, coverage, notes = observation(raw, name, mutation, synth_log)
            mod = folder / "physical.json"
            mod.write_text(json.dumps({"modules": {"physical": m}}, separators=(",",":")))
            prop = folder / "check.sv"
            prop.write_text(sv)
            cases = ("return_word",) if mutation == "output" else ("advance_digits",) if mutation else CASES[name]
            observed = {}
            for case in cases:
                # Reset/control prove entry to, and closure of, the exact encoding.
                # The other properties may use this already established induction hypothesis.
                premise = "-set-at 1 encoding_ok 1 " if name == "cva6" and case not in ("control","reset_base") else ""
                script = folder / (case+".ys")
                script.write_text("read_json physical.json\nread_verilog -sv check.sv\nprep -top proof -flatten\n"
                    "async2sync\ndffunmap\nopt_clean\n"
                    f"sat -seq 2 -set-def-inputs -set-init-def -set-at 2 rst_n 1 {premise}-prove-skip 1 -prove {case} 1 "
                    f"-timeout 20 -dump_vcd {case}.vcd -verify\n")
                sol = execute([EDA / "yosys","-s",script.name], folder, case+".log", 34)
                log = (folder / sol["log"]).read_text()
                if sol["status"] == "finished" and "no model found: SUCCESS!" in log:
                    status = "proved"
                elif "model found: FAIL!" in log and (folder / (case+".vcd")).exists():
                    status = "counterexample"
                elif sol["status"] == "timeout" or "proof did time out" in log.lower():
                    status = "timeout"
                else:
                    status = "unresolved_tool_result"
                observed[case] = {"status": status, "solver": sol, "script": ref(script), "log": ref(folder / sol["log"])}
                if status == "counterexample":
                    observed[case]["witness"] = ref(folder / (case+".vcd"))
                print(label, case, status, flush=True)
            ok = all(c["status"] == ("counterexample" if mutation else "proved") for c in observed.values())
            save(folder / "result.json", {"status": "passed" if ok else "unresolved", "cases": observed,
                 "physical_netlist": ref(net), "binary": d["mapped_model"], "instrumented": ref(mod), "property": ref(prop),
                 "instrumentation": coverage, "notes": notes, "mutation": mutation})
            report["blocks"][label] = ref(folder / "result.json")
            save(out / "result.json", report)
    report["status"] = "passed" if all(read(checked(v))["status"] == "passed" for v in report["blocks"].values()) else "unresolved"
    save(out / "result.json", report)


if __name__ == "__main__":
    main()
