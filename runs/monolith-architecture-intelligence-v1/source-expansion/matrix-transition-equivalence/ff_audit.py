#!/usr/bin/env python3
"""Check unchanged combinational cones byte-for-byte and actual FFs against their extracted next ports."""

import argparse
import copy
import json
from pathlib import Path

from run import EDA, TOPS, digest, execute, save
from transition import logical_fields


def audit(folder, raw_path, edge_path, arch, side, mutant=False):
    raw=json.loads(raw_path.read_text())["modules"][TOPS[arch]]
    edge=json.loads(edge_path.read_text())["modules"][side]
    cells=raw["cells"]
    ffs={n:c for n,c in cells.items() if "dff" in c["type"].lower()}
    logic={n:c for n,c in cells.items() if n not in ffs and c["type"]!="$scopeinfo"}
    unknown=set(edge["ports"].get("unknown",{}).get("bits",[]))
    filled=[]
    for n,c in logic.items():
        other=copy.deepcopy(edge["cells"][n])
        for port,bus in c["connections"].items():
            for i,b in enumerate(bus):
                if b in ("x","z") and c["port_directions"][port]=="input":
                    val=other["connections"][port][i]
                    if val not in unknown: raise ValueError(f"Uncertified default at {n}/{port}")
                    filled.append(val)
                    other["connections"][port][i]=b
        if c!=other: raise ValueError(f"Changed original logic at {n}")
    assert len(set(filled))==len(filled) and set(filled)==unknown
    for n,p in raw["ports"].items():
        if p!=edge["ports"][n]: raise ValueError(f"Original port changed: {n}")
    qbits={q for c in ffs.values() for q in c["connections"]["Q"]}
    fields=logical_fields(raw,qbits,arch)
    ordered=[b for n in sorted(fields) for b in fields[n]]
    actual=[b for n in sorted(fields) for b in edge["ports"]["q_"+n]["bits"]]
    if ordered!=actual: raise ValueError("Current state port wiring differs")
    predicted=[b for n in sorted(fields) for b in edge["ports"]["d_"+n]["bits"]]
    # Strip the already-compared combinational cones. Give their output wires
    # arbitrary symbolic values shared between the original FF and the emitted
    # edge mux. This also covers arbitrary states of feedback cone endpoints.
    clock=raw["ports"]["clk"]["bits"][0]
    bank={}
    cut_inputs={}
    occupied=set(qbits)|{clock}
    for c in edge["cells"].values():
        occupied.update(b for bus in c["connections"].values() for b in bus if isinstance(b,int))
    fresh=max(occupied)+1
    def endpoint(b):
        nonlocal fresh
        if isinstance(b,str): return b
        if b not in cut_inputs:
            cut_inputs[b]=fresh
            fresh+=1
        return cut_inputs[b]
    inactive={}
    mux_out=set()
    for n,cell in ffs.items():
        c=copy.deepcopy(cell);p=c["connections"]
        for port,bus in p.items():
            if port not in ("Q","C","CLK"):
                p[port]=[endpoint(b) for b in bus]
        bank["ff_"+n]=c
        if "R" in p or "ARST" in p:
            if n not in edge["cells"]: raise ValueError("Missing extracted reset mux")
            mc=copy.deepcopy(edge["cells"][n])
            if mc["type"]!="$mux": raise ValueError("Unexpected extracted primitive")
            for port in ("A","B","S"):
                mc["connections"][port]=[endpoint(b) for b in mc["connections"][port]]
            mux_out.update(mc["connections"]["Y"])
            bank["mux_"+n]=mc
            pin=p.get("ARST",p.get("R"))[0]
            active=(int(c["parameters"]["ARST_POLARITY"],2) if "ARST" in p else int(c["type"][7]=="P"))
            if pin in inactive and inactive[pin]!=1-active: raise ValueError("Mixed polarities")
            inactive[pin]=1-active
    assert set(edge["cells"])==set(logic)|{n for n in ffs if n in edge["cells"]}
    next_bits=[b if b in mux_out else endpoint(b) for b in predicted]
    if mutant:
        bank["corrupt_next_bit"]={"hide_name":0,"type":"$_NOT_","parameters":{},"attributes":{},
             "port_directions":{"A":"input","Y":"output"},"connections":{"A":[next_bits[0]],"Y":[fresh]}}
        next_bits[0]=fresh;fresh+=1
    inputs=sorted(cut_inputs.values())
    ports={"clk":{"direction":"input","bits":[clock]},
           "arb":{"direction":"input","bits":[b for b in inputs if b not in inactive]},
           "resets":{"direction":"input","bits":sorted(inactive)},
           "actual":{"direction":"output","bits":ordered},
           "predicted":{"direction":"output","bits":next_bits}}
    module={"attributes":{},"ports":ports,"cells":bank,"netnames":{
        n:{"hide_name":0,"bits":p["bits"],"attributes":{}} for n,p in ports.items()}}
    folder.mkdir()
    (folder/"bank.json").write_text(json.dumps({"modules":{"bank":module}},separators=(",",":")))
    w,iw,rw=len(ordered),len(ports["arb"]["bits"]),len(inactive)
    (folder/"check.sv").write_text(
        f"module check(input clk,input [{iw-1}:0] arb,input [{rw-1}:0] resets,output bad);\n"
        f"wire [{w-1}:0] actual,predicted; reg [{w-1}:0] previous;\n"
        "bank instance1(.clk(clk),.arb(arb),.resets(resets),.actual(actual),.predicted(predicted));\n"
        "always @(posedge clk) previous<=predicted;\nassign bad = actual!=previous;\nendmodule\n")
    inactive_value=sum(inactive[b]<<i for i,b in enumerate(sorted(inactive)))
    (folder/"check.ys").write_text(
        "read_json bank.json\nread_verilog check.sv\nprep -top check -flatten\nasync2sync\ndffunmap\nopt_clean\n"
        f"sat -seq 2 -set-def-inputs -set-init-def -set-at 2 resets {inactive_value} -prove-skip 1 "
        "-prove bad 0 -dump_vcd witness.vcd -verify\n")
    res=execute([EDA/"yosys","-s","check.ys"],folder,"solver.log",30)
    log=(folder/"solver.log").read_text()
    status="proved" if res["status"]=="finished" and "no model found: SUCCESS!" in log else (
        "counterexample" if "model found: FAIL!" in log and (folder/"witness.vcd").exists() else res["status"])
    rec={"status":status,"solver":res,"source_ir_sha256":digest(raw_path),"edge_ir_sha256":digest(edge_path),
         "tested_ff_bits":w,"compared_original_combinational_cells":len(logic),"arbitrary_undefined_bits":len(filled),
         "fully_defined_independent_initial_bits":True,"edge_bank_sha256":digest(folder/"bank.json"),
         "script_sha256":digest(folder/"check.ys"),"property_sha256":digest(folder/"check.sv"),"mutation":mutant}
    if (folder/"witness.vcd").is_file(): rec["witness_sha256"]=digest(folder/"witness.vcd")
    save(folder/"result.json",rec)
    print(arch,side,"mutant" if mutant else "original",status,flush=True)
    return rec


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    result={"driver_sha256":digest(Path(__file__)),"checks":{}}
    for arch in TOPS:
        info=json.loads((a.models/arch/"inputs.json").read_text())["models"]
        for side in ("gold","gate"):
            raw,model=(a.models/arch/(side+"-raw.json"),a.models/arch/(side+".json"))
            assert digest(raw)==info[side]["original_ir_sha256"] and digest(model)==info[side]["edge_ir_sha256"]
            for mutant in ((False,True) if side=="gate" else (False,)):
                n=arch+"_"+side+("_mutant" if mutant else "")
                rec=audit(out/n,raw,model,arch,side,mutant)
                result["checks"][n]={"status":rec["status"],"receipt_sha256":digest(out/n/"result.json")}
                save(out/"result.json",result)


if __name__=="__main__":
    main()
