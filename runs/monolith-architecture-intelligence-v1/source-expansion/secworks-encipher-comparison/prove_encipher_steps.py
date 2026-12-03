"""Prove the sampled hardware transitions for every plaintext, round key, state byte and observable control."""
import argparse
import copy
import json
import re
from pathlib import Path
from aes_models import EDA, HERE, NAMES, ORIGINAL, checked, execute, read, ref, save
from prove_steps import putport


def observation(raw, name, mapped, log, mutation):
    m = copy.deepcopy(raw)
    m["attributes"].pop("top", None)
    nets = m["netnames"]
    phase = nets["impl.enc_ctrl_reg"]["bits"]
    col = nets["impl.sword_ctr_reg"]["bits"]
    putport(m, "native_phase", "output", phase)
    putport(m, "column", "output", col)
    if mapped:
        recodes = re.findall(r"^\s*([01]{2,3}) -> ([1-]{4})\s*$", log, re.M)
    else:
        recodes = []
    if recodes:
        codes = {int(a, 2): int(b.replace("-", "0"), 2) for a, b in recodes}
        if set(codes) != {0, 1, 2, 3} or set(codes.values()) != {1, 2, 4, 8} or len(phase) != 4:
            raise ValueError(f"Unknown physical FSM encoding {recodes}")
        decode = " : ".join(f"(native_phase==4'd{codes[i]}) ? 3'd{i}" for i in range(4)) + " : 3'd7"
    else:
        if len(phase) not in (2, 3):
            raise ValueError(f"Unverified state encoding {phase}")
        codes = dict(enumerate(range(4)))
        decode = "native_phase"
    cells = m["cells"]
    flops = {}
    fresh = max(b for c in cells.values() for bus in c["connections"].values() for b in bus if isinstance(b, int)) + 1
    unknown = []
    for k, cell in cells.items():
        if "DFF" in cell["type"]:
            if not re.fullmatch(r"\$_DFF_P(?:[NP][01])?_", cell["type"]) or cell["connections"]["C"] != m["ports"]["clk"]["bits"]:
                raise ValueError("Unexpected clock or state primitive")
            flops[cell["connections"]["Q"][0]] = k
        for pin, bits in cell["connections"].items():
            if cell["port_directions"][pin] == "input":
                for i, b in enumerate(bits):
                    if b in ("x", "z"):
                        unknown.append(fresh)
                        bits[i] = fresh
                        fresh += 1
    if unknown:
        putport(m, "free_bits", "input", unknown)
    for net in nets.values():
        net.get("attributes", {}).pop("init", None)
    block = m["ports"]["ciphertext"]["bits"]
    named = set(phase + col + block + m["ports"]["round_o"]["bits"] + m["ports"]["ready"]["bits"])
    if set(flops) - named or len(flops) < 137:
        raise ValueError("Missing physical state from inductive proof")
    if mutation:
        if mutation == "state":
            ff = cells[flops[block[0]]]
            old = ff["connections"]["D"][0]
            ff["connections"]["D"] = [fresh]
        else:
            old = block[0]
            putport(m, "ciphertext", "output", [fresh] + block[1:])
        cells["mutation"] = {"hide_name": 0, "type": "$_NOT_", "parameters": {}, "attributes": {},
            "port_directions": {"A": "input", "Y": "output"}, "connections": {"A": [old], "Y": [fresh]}}
    sv = (HERE / "round_step.sv").read_text().replace("PHASE_WIDTH", str(len(phase))).replace("PHASE_DECODE", decode)
    if unknown:
        sv = sv.replace("module proof(input clk", f"module proof(input [{len(unknown)-1}:0] free_bits,input clk", 1)
    return m, sv, {"flip_flops": len(flops), "directly_named": len(set(flops) & named), "unconstrained_unknowns": len(unknown), "phase_codes": codes}


def properties():
    cases = {s: (s, "") for s in ("control", "reset_base", "hold_block", "whiten_block", "held_columns")}
    for c in range(4):
        cases[f"mix_or_final_column_{c}"] = (f"linear_column[{c}]", "-set-at 1 phase 3 -set-at 1 rst_n 1")
        for r in range(4):
            cases[f"sub_column_{c}_byte_{r}"] = (f"sub_byte[{4*c+r}]", f"-set-at 1 phase 2 -set-at 1 column {c} -set-at 1 rst_n 1")
    return cases


def evaluate(folder, design, name, side, mutation):
    folder.mkdir()
    model = design[side + "_model"]
    raw = read(checked(model))["modules"][design["top"]]
    log = Path(read(checked(design["synthesis"]))["log_path"]).read_text() if side == "mapped" else ""
    m, sv, coverage = observation(raw, name, side == "mapped", log, mutation)
    (folder / "physical.json").write_text(json.dumps({"modules": {"physical": m}}, separators=(",", ":")))
    (folder / "check.sv").write_text(sv)
    gold = checked(read(ORIGINAL / "result.json")["independent_oracle"])
    (folder / "prepare.ys").write_text(f'read_json physical.json\nread_verilog -sv "{gold}" check.sv\nprep -top proof -flatten\n'
                                       'async2sync\ndffunmap\nmemory_map\nopt_clean\nwrite_rtlil proof.il\n')
    job = execute([EDA / "yosys", "-s", "prepare.ys"], folder, "prepare.log", 45)
    if job["status"] != "finished":
        raise RuntimeError(folder / "prepare.log")
    cases = {"whiten_block": ("whiten_block", "-set-at 1 phase 1 -set-at 1 rst_n 1")} if mutation else properties()
    record = {"model": model, "gold": ref(gold), "harness": ref(folder / "check.sv"), "instrumented": ref(folder / "physical.json"),
              "prepared_model": ref(folder / "proof.il"), "prepare": job, "coverage": coverage, "mutation": mutation, "cases": {}}
    for case, (prop, premises) in cases.items():
        script = folder / (case + ".ys")
        script.write_text("read_rtlil proof.il\nsat -seq 2 -set-init-def -set-def-inputs -set-at 2 rst_n 1 "
              f"{premises} -prove-skip 1 -prove {prop} 1 -timeout 12 -dump_vcd {case}.vcd -verify\n")
        sol = execute([EDA / "yosys", "-s", script.name], folder, case + ".log", 20)
        logtext = (folder / sol["log"]).read_text()
        good = sol["exit_code"] == 0 and "no model found: SUCCESS!" in logtext
        witness = folder / (case + ".vcd")
        status = "proved" if good else "counterexample" if witness.exists() and "model found: FAIL!" in logtext else (
            "timeout" if sol["status"] == "timeout" or "proof did time out" in logtext.lower() else "unresolved")
        record["cases"][case] = {"status": status, "job": sol, "script": ref(script), "log": ref(folder / sol["log"])}
        if status == "counterexample":
            record["cases"][case]["witness"] = ref(witness)
        print(name, side, mutation or "original", case, status, flush=True)
    record["status"] = "passed" if all(c["status"] == ("counterexample" if mutation else "proved") for c in record["cases"].values()) else "unresolved"
    save(folder / "result.json", record)
    return ref(folder / "result.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", required=True, type=Path)
    p.add_argument("--side", required=True, choices=["source", "mapped"])
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    parent = a.models.resolve() / "result.json"
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    result = {"driver": ref(Path(__file__)), "template": ref(HERE / "round_step.sv"), "models": ref(parent), "side": a.side, "blocks": {}}
    for n in NAMES:
        design = read(parent)["designs"][n]
        for mutation in (None, "output", "state"):
            label = n + "-" + (mutation or "original")
            result["blocks"][label] = evaluate(out / label, design, n, a.side, mutation)
            save(out / "result.json", result)
    result["status"] = "passed" if all(read(checked(f))["status"] == "passed" for f in result["blocks"].values()) else "unresolved"
    save(out / "result.json", result)
    print(result["status"])
