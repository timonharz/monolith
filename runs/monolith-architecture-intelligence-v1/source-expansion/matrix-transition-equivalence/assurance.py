#!/usr/bin/env python3
"""Verify edge extraction against real clocked cells and check a one-output miter."""

import argparse
import json
import re
import shutil
from pathlib import Path

from obligations import ENCODINGS, make_case
from run import EDA, HERE, TOPS, digest, execute, save, solve
from transition import logical_fields


def original_edge(folder, arch, side, shapes, unknown, raw):
    out = folder / ("projection_" + side)
    out.mkdir()
    m = json.loads(raw.read_text())["modules"][TOPS[arch]]
    for cell in m["cells"].values():
        if "dff" in cell["type"].lower():
            assert cell["port_directions"]["Q"] == "output"
    q = {b for c in m["cells"].values() if "dff" in c["type"].lower() for b in c["connections"]["Q"]}
    f = logical_fields(m, q, arch)
    for n, b in f.items():
        m["ports"]["state_" + n] = {"direction": "output", "bits": b}
        m["netnames"]["state_" + n] = {"hide_name": 0, "attributes": {}, "bits": b}
    m["attributes"].pop("top", None)
    (out/"original.json").write_text(json.dumps({"modules":{"clocked":m}}, separators=(",",":")))
    fields = list(f)
    inputs = "input clk, rst_n, start, input [127:0] a_in, b_in"
    pins = [f".{n}({n})" for n in ("clk","rst_n","start","a_in","b_in")]
    orig, model = pins.copy(), pins.copy()
    lines = []
    for n in fields:
        width = shapes[n]
        lines.append(f"wire [{width-1}:0] q_{n}, d_{n};")
        orig.append(f".state_{n}(q_{n})")
        model.extend((f".q_{n}(q_{n})", f".d_{n}(d_{n})"))
    if unknown:
        inputs += f", input [{unknown-1}:0] unknown"
        model.append(".unknown(unknown)")
    for n,w in (("c_flat",512),("done",1),("busy",1)):
        lines.append(f"wire [{w-1}:0] co_{n}, pr_{n};")
        orig.append(f".{n}(co_{n})")
        model.append(f".{n}(pr_{n})")
    lines.append("clocked original(" + ",".join(orig) + ");")
    lines.append(side + " projected(" + ",".join(model) + ");")
    obs = " || ".join(f"(co_{n} != pr_{n})" for n in ("busy","done","c_flat"))
    total = sum(shapes.values())
    lines += [f"reg [{total-1}:0] predicted;",
              "always @(posedge clk) predicted <= {" + ",".join("d_"+n for n in fields) + "};",
              "assign bad = (" + obs + ") || (predicted != {" + ",".join("q_"+n for n in fields) + "});"]
    (out/"check.sv").write_text("module verify_edge("+inputs+", output bad);\n"+"\n".join(lines)+"\nendmodule\n")
    # Each active or inactive first-edge reset is checked. Deasserted reset at
    # the observation edge avoids introducing another asynchronous event.
    # Yosys SAT may choose an arbitrary reference value for undriven defaults.
    # Restrict first-edge FSM bits to each legal encoding separately when the
    # source contains undefined illegal-state defaults.
    codes = (list(range(len(ENCODINGS[arch]))) if side == "gold" else [None])
    seqcmd = []
    for code in codes:
        state = f" -set-at 1 q_state {code}" if code is not None else ""
        seqcmd.append("sat -seq 2 -set-def-inputs -set-at 2 rst_n 1"+state+
                      " -prove-skip 1 -prove bad 0 -verify")
    script = ("read_json original.json\nread_json ../"+side+".json\nread_verilog -sv check.sv\n"
              "hierarchy -check -top verify_edge\nproc\nflatten\nopt\nasync2sync\ndffunmap\nopt_clean\n"
              + "\n".join(seqcmd) + "\n")
    (out/"check.ys").write_text(script)
    res = execute([EDA/"yosys","-s","check.ys"],out,"solver.log",120)
    log = (out/"solver.log").read_text()
    passed = log.count("SAT proof finished - no model found: SUCCESS!")
    status = ("proved" if res["status"]=="finished" and passed==len(codes) else
              "counterexample" if "model found: FAIL!" in log else res["status"])
    rec = {"status":status,"original_raw_sha256":digest(raw),"clocked_model_sha256":digest(out/"original.json"),
           "edge_model_sha256":digest(folder/(side+".json")), "actual_ff_bits":total, "first_edge_state_cases":codes,
           "proved_cases":passed,"solver":res,"property_sha256":digest(out/"check.sv"),"script_sha256":digest(out/"check.ys")}
    save(out/"result.json",rec)
    print(arch,side,"original-edge",status,passed,flush=True)
    return rec


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    a=parser.parse_args()
    parent=a.models.resolve()
    out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    src=json.loads((parent/"result.json").read_text())
    record={"parent_sha256":digest(parent/"result.json"),"driver_sha256":digest(Path(__file__)),
            "architectures":{}}
    for arch, enc in ENCODINGS.items():
        folder=out/arch
        folder.mkdir()
        info=json.loads((parent/arch/"inputs.json").read_text())["models"]
        shapes={s:v["fields"] for s,v in info.items()}
        unknown={s:v["undefined_input_bits"] for s,v in info.items()}
        result={}
        for side in shapes:
            path=parent/arch/(side+".json")
            raw=parent/arch/(side+"-raw.json")
            if digest(path)!=info[side]["edge_ir_sha256"] or digest(raw)!=info[side]["original_ir_sha256"]:
                raise ValueError(f"Changed input {path}")
            shutil.copyfile(path,folder/path.name)
        for phase in ["reset", *range(len(enc)), "output_mutation"]:
            mutant=phase=="output_mutation"
            num=len(enc)-1 if mutant else phase
            case=("state_"+str(phase)) if isinstance(phase,int) else phase
            hdl=make_case(arch,num,shapes,unknown,mutant)
            hdl,n=re.subn(r"output \[\d+:0\] bad","output [0:0] bad",hdl)
            assert n==1 and hdl.count("assign bad = {")==1
            res=solve(folder,case,hdl.replace("assign bad = {","assign bad = |{"),45)
            result[case]=res["status"]
        for side in shapes:
            result["projection_"+side]=original_edge(folder,arch,side,shapes[side],unknown[side],
                                            parent/arch/(side+"-raw.json"))["status"]
        record["architectures"][arch]=result
        save(out/"result.json",record)


if __name__=="__main__":
    main()
