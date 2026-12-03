"""Verify reset, all arithmetic transition classes and qualified outputs on actual clocked RTLIL."""
import argparse
import copy
import json
import re
from pathlib import Path

from models import EDA, HERE, NAMES, checked, execute, read, ref, save

PC_FIELDS = {"residue": "dividend", "trial": "divisor", "quotient": "quotient", "mask": "quotient_msk",
             "busy": "running", "sign_out": "outsign", "waiting": "pcpi_wait", "wait_prev": "pcpi_wait_q",
             "writing": "pcpi_wr", "decoded": ["instr_divu", "instr_div", "instr_remu", "instr_rem"]}
CV_FIELDS = {"phase": "state_q", "count": "cnt_q", "encoded_residue": "op_a_q", "encoded_trial": "op_b_q",
             "quotient": "res_q", "negative": "comp_inv_q", "small_q": "div_res_zero_q", "zero_b": "op_b_zero_q",
             "neg_one_b": "op_b_neg_one_q", "rem_op": "rem_sel_q", "invert": "res_inv_q"}
CASES = {"picorv32": ("control", "reset_base", "load_digits", "advance_digits", "return_word"),
         "cva6": ("control", "reset_base", "load_digits", "load_bounds", "advance_digits", "advance_weight", "return_word")}


def putport(m, k, direction, bits):
    m["ports"][k] = {"direction": direction, "bits": list(bits)}
    m["netnames"][k] = {"hide_name": 0, "attributes": {}, "bits": list(bits)}


def instrument(raw, name, mutation):
    m = copy.deepcopy(raw)
    m["attributes"].pop("top", None)
    for w in m["netnames"].values():
        w["attributes"].pop("init", None)
    cells = m["cells"]
    fresh = max(b for c in cells.values() for bus in c["connections"].values() for b in bus if isinstance(b, int)) + 1
    unknown = []
    for c in cells.values():
        for pin, bits in c["connections"].items():
            if c["port_directions"][pin] != "input":
                continue
            for i, b in enumerate(bits):
                if b in ("x", "z"):
                    bits[i] = fresh
                    unknown.append(fresh)
                    fresh += 1
    if unknown:
        putport(m, "free_bits", "input", unknown)
    fields = CV_FIELDS if name == "cva6" else PC_FIELDS
    regs = {}
    for field, names in fields.items():
        names = names if isinstance(names, list) else [names]
        bits = [x for n in names for x in m["netnames"]["impl."+n]["bits"]]
        putport(m, field, "output", bits)
        regs[field] = bits
    flops = {}
    for inst, c in cells.items():
        if "DFF" in c["type"]:
            if not re.fullmatch(r"\$_DFF_P(?:[NP][01])?_", c["type"]) or c["connections"]["C"] != m["ports"]["clk"]["bits"]:
                raise ValueError(f"Unknown sequential primitive {c['type']}")
            flops[c["connections"]["Q"][0]] = inst
    if not flops:
        raise ValueError("No physical state")
    named = {b for v in regs.values() for b in v} | set(m["ports"]["valid"]["bits"]) | set(m["ports"]["result"]["bits"])
    info = {"ff_bits": len(flops), "directly_named_ff_bits": len(flops.keys() & named), "unknown_inputs": len(unknown),
            "field_widths": {k: len(v) for k,v in regs.items()}}
    if mutation:
        if mutation == "output":
            b = m["ports"]["result"]["bits"][0]
            putport(m, "result", "output", [fresh] + m["ports"]["result"]["bits"][1:])
        else:
            c = cells[flops[regs["quotient"][0]]]
            b = c["connections"]["D"][0]
            c["connections"]["D"] = [fresh]
        cells["injected_inverter"] = {"hide_name": 0, "type": "$_NOT_", "parameters": {}, "attributes": {},
                                      "port_directions": {"A": "input", "Y": "output"}, "connections": {"A": [b], "Y": [fresh]}}
    return m, info


def run_block(folder, name, top, model, mutation=None):
    folder.mkdir()
    m, info = instrument(read(checked(model))["modules"][top], name, mutation)
    raw = folder / "physical.json"
    raw.write_text(json.dumps({"modules": {"physical": m}}, separators=(",",":")))
    template = HERE / ("pico_step.sv" if name == "picorv32" else "cva6_step.sv")
    text = template.read_text().replace("MUTATE_RESULT", "0")
    if info["unknown_inputs"]:
        text = text.replace("module proof(input clk", f"module proof(input [{info['unknown_inputs']-1}:0] free_bits,input clk", 1)
    bench = folder / "check.sv"
    bench.write_text(text)
    props = ("return_word",) if mutation == "output" else ("advance_digits",) if mutation else CASES[name]
    rows = {}
    for prop in props:
        script = folder / (prop+".ys")
        # A sampled asynchronous reset is observed after stable release on the second frame.
        script.write_text("read_json physical.json\nread_verilog -sv check.sv\nprep -top proof -flatten\n"
                          "async2sync\ndffunmap\nopt_clean\n"
                          f"sat -seq 2 -set-init-def -set-def-inputs -set-at 2 rst_n 1 -prove-skip 1 "
                          f"-prove {prop} 1 -timeout 18 -dump_vcd {prop}.vcd -verify\n")
        sol = execute([EDA / "yosys", "-s", script.name], folder, prop+".log", 32)
        log = (folder / sol["log"]).read_text()
        if sol["status"] == "finished" and "no model found: SUCCESS!" in log:
            status = "proved"
        elif "model found: FAIL!" in log and (folder / (prop+".vcd")).exists():
            status = "counterexample"
        elif sol["status"] == "timeout" or "proof did time out" in log.lower():
            status = "timeout"
        else:
            status = "unresolved_tool_result"
        rows[prop] = {"status": status, "solver": sol, "script": ref(script), "log": ref(folder / sol["log"])}
        if status == "counterexample":
            rows[prop]["witness"] = ref(folder / (prop+".vcd"))
        print(name, mutation or "whole", prop, status, flush=True)
    passed = all(r["status"] == ("counterexample" if mutation else "proved") for r in rows.values())
    save(folder / "result.json", {"status": "passed" if passed else "unresolved", "binary": model,
             "template": ref(template), "property": ref(bench), "instrumented": ref(raw), "instrumentation": info,
             "mutation": mutation, "cases": rows})
    return ref(folder / "result.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--side", choices=["source","mapped"], required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    out = a.out.resolve()
    models = a.models.resolve() / "result.json"
    inputs = read(models)
    out.mkdir(parents=True, exist_ok=False)
    report = {"driver": ref(Path(__file__)), "models": ref(models), "side": a.side, "blocks": {}}
    for name in NAMES:
        entry = inputs["designs"][name]
        for mut in (None, "output", "transition"):
            label = name + "-" + (mut or "original")
            report["blocks"][label] = run_block(out/label, name, entry["top"], entry[a.side+"_model"], mut)
            save(out / "result.json", report)
    report["status"] = "passed" if all(read(checked(v))["status"] == "passed" for v in report["blocks"].values()) else "unresolved"
    save(out / "result.json", report)


if __name__ == "__main__":
    main()
