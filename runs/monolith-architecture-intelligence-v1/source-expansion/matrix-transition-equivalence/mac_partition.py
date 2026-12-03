#!/usr/bin/env python3
"""Discover operand wires, prove all of them, then check the sequential MAC by byte slices."""

import argparse
import json
import random
import shutil
from pathlib import Path

from run import digest, save, solve


def discover(m):
    """Random signatures only propose cuts. An exhaustive SAT obligation certifies every proposal."""
    rng=random.Random(921071)
    bits=384
    mask=(1<<bits)-1
    values={"0":0,"1":mask}
    for n,p in m["ports"].items():
        if p["direction"]=="input":
            for b in p["bits"]:
                values[b]=rng.getrandbits(bits)
    def const(n,val):
        for i,b in enumerate(m["ports"][n]["bits"]):
            values[b]=mask if val>>i&1 else 0
    const("rst_n",1)
    const("q_state",4)
    cells=list(m["cells"].values())
    while cells:
        remain=[]
        for c in cells:
            p=c["connections"]
            if any(b not in values for n,bs in p.items() if c["port_directions"][n]=="input" for b in bs):
                remain.append(c)
                continue
            kind=c["type"]
            for i,y in enumerate(p["Y"]):
                a=values[p["A"][i]]
                if kind=="$_NOT_": v=mask^a
                else:
                    b=values[p["B"][i]]
                    if kind=="$_AND_": v=a&b
                    elif kind=="$_OR_": v=a|b
                    elif kind=="$_XOR_": v=a^b
                    elif kind=="$mux":
                        s=values[p["S"][0]]
                        v=(a&(mask^s))|(b&s)
                    else: raise ValueError(f"Unknown final-map combinational primitive {kind}")
                values[y]=v
        if len(remain)==len(cells): raise ValueError("Cycle or missing gate input")
        cells=remain
    def bit(n,index):
        return values[m["ports"][n]["bits"][index]]
    def idx(n,t):
        return sum(((bit("q_"+n,i)>>t)&1)<<i for i in range(2))
    expected={}
    for axis in "ab":
        for kbit in range(8):
            sig=0
            for t in range(bits):
                i,j,k=[idx(n,t) for n in ("i_idx","j_idx","k_idx")]
                row,col=(i,k) if axis=="a" else (k,j)
                sig|=((bit(f"q_{axis}{row}",8*(3-col)+kbit)>>t)&1)<<t
            matched=[(b,int(v!=sig)) for b,v in values.items() if isinstance(b,int) and v in (sig,mask^sig)]
            expected[f"{axis}{kbit}"]=matched
    if any(not v for v in expected.values()):
        raise ValueError(f"Unmatched operand bits: {[n for n,v in expected.items() if not v]}")
    return expected


def lookup(axis):
    index_pair=("i","k") if axis=="a" else ("k","j")
    r,c=index_pair
    return f"{{q_{axis}0,q_{axis}1,q_{axis}2,q_{axis}3}}" ,f"(15-{{q_{r}_idx,q_{c}_idx}})*8"


def property_hdl(module,matches,routing,nibble=None):
    inputs=[]
    pins=[]
    lines=[]
    for n,p in module["ports"].items():
        if p["direction"]!="input" or n.startswith("cut_"): continue
        w=len(p["bits"])
        if n=="q_state": val="5'd4"
        elif n=="rst_n": val="1'b1"
        elif n=="clk": val="1'b0"
        else:
            val=n
            inputs.append(f"input [{w-1}:0] {n}")
        pins.append(f".{n}({val})")
    tests=[]
    if routing:
        for axis in "ab":
            bus,index=lookup(axis)
            lines.extend([f"wire [127:0] bank_{axis}={bus};",f"wire [7:0] val_{axis}=bank_{axis}[{index}+:8];"])
        for n,nodes in matches.items():
            axis,k=n[0],int(n[1:])
            for i,(b,inv) in enumerate(nodes):
                port=f"tap_{n}_{i}"
                lines.append(f"wire {port};")
                pins.append(f".{port}({port})")
                tests.append(f"({port} != (val_{axis}[{k}] ^ 1'd{inv}))")
    else:
        inputs+=["input [3:0] a_low","input [7:0] b_op"]
        lines += [f"wire [7:0] a_op={{4'd{nibble},a_low}};", "wire [31:0] actual;",
                  "wire signed [15:0] product = $signed(a_op) * $signed(b_op);",
                  "wire [31:0] expected = q_acc + {{16{product[15]}},product};"]
        pins+=[".d_acc(actual)",".cut_a(a_op)",".cut_b(b_op)"]
        tests=["(actual != expected)"]
    lines+=["gate actual_map("+",".join(pins)+");","assign bad = |{"+",".join(tests)+"};"]
    return "module check_case("+",".join(inputs)+", output [0:0] bad);\n"+"\n".join(lines)+"\nendmodule\n"


def putport(m,n,d,bits):
    m["ports"][n]={"direction":d,"bits":bits}
    m["netnames"][n]={"hide_name":0,"bits":bits,"attributes":{}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models",type=Path,required=True)
    p.add_argument("--assurance",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    src=a.models/"sequential"/"gate.json"
    info=json.loads((a.models/"sequential/inputs.json").read_text())
    if digest(src)!=info["models"]["gate"]["edge_ir_sha256"]: raise ValueError("Wrong final mapped edge model")
    data=json.loads(src.read_text())
    m=data["modules"]["gate"]
    matches=discover(m)
    save(out/"proposed_cuts.json",matches)
    report={"driver_sha256":digest(Path(__file__)), "original_edge_sha256":digest(src),
            "cut_fingerprint_seed":921071,"cases":{}}
    def record(name,r):
        report["cases"][name]={"status":r["status"],"receipt_sha256":digest(out/r["group"]/name/"result.json")}
        save(out/"result.json",report)
    # Non-accumulator portions of the original induction state retain all arbitrary operands.
    d=out/"relation";d.mkdir()
    for side in ("gold","gate"):
        shutil.copyfile(a.models/"sequential"/(side+".json"),d/(side+".json"))
    hdl=(a.assurance/"sequential"/"state_2"/"case.sv").read_text()
    find="((gold_next_acc != gate_next_acc))"
    assert hdl.count(find)==1 and "assign bad = |{" in hdl
    r=solve(d,"other_fields",hdl.replace(find,"1'b0"),30)
    record("other_fields",{**r,"group":"relation"})
    # Expose unaltered candidate wire values in the original network.
    d=out/"routing";d.mkdir()
    (d/"gold.json").write_text('{"modules":{}}')
    for n,nodes in matches.items():
        for i,(b,_) in enumerate(nodes): putport(m,f"tap_{n}_{i}","output",[b])
    (d/"gate.json").write_text(json.dumps(data,separators=(",",":")))
    r=solve(d,"all_taps",property_hdl(m,matches,True),30)
    record("all_taps",{**r,"group":"routing"})
    if r["status"]!="proved": return
    # All selected wires (including complemented copies) are independently certified.
    # Substitute at primitive input pins only; original drivers and other fanouts stay intact.
    m=json.loads(src.read_text())["modules"]["gate"]
    fresh=max(b for n in m["netnames"].values() for b in n["bits"] if isinstance(b,int))+1
    sub={}
    inverters={}
    for ai,axis in enumerate("ab"):
        cut=list(range(fresh+ai*16,fresh+ai*16+8));inv=list(range(cut[0]+8,cut[0]+16))
        putport(m,"cut_"+axis,"input",cut)
        for j in range(8):
            inverters[f"cut_inv_{axis}_{j}"]={"hide_name":0,"type":"$_NOT_","parameters":{},"attributes":{},
                     "port_directions":{"A":"input","Y":"output"},"connections":{"A":[cut[j]],"Y":[inv[j]]}}
            for b,negative in matches[f"{axis}{j}"]:
                if b in sub: raise ValueError("Ambiguous operand tap")
                sub[b]=inv[j] if negative else cut[j]
    for cell in m["cells"].values():
        for n,bs in cell["connections"].items():
            if cell["port_directions"][n]=="input":
                cell["connections"][n]=[sub.get(b,b) for b in bs]
    m["cells"].update(inverters)
    d=out/"arithmetic";d.mkdir()
    (d/"gold.json").write_text('{"modules":{}}')
    (d/"gate.json").write_text(json.dumps({"modules":{"gate":m}},separators=(",",":")))
    for nibble in range(16):
        name=f"a_high_{nibble:02x}"
        r=solve(d,name,property_hdl(m,matches,False,nibble),30)
        record(name,{**r,"group":"arithmetic"})
        if r["status"]!="proved": break
    # The reference edge must implement the same mathematical MAC at arbitrary i/j/k.
    # Its transaction proof additionally checks every legal index and final result word.


if __name__=="__main__":
    main()
