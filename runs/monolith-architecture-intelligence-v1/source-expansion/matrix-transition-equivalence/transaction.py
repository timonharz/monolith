#!/usr/bin/env python3
"""Symbolically unroll a complete transaction and check an independent dot-product oracle."""

import argparse
import json
import shutil
from pathlib import Path

from run import TOPS, digest, save, solve


def schedule(arch):
    states = [(1, None)]
    if arch == "sequential":
        for i in range(4):
            for j in range(4):
                states.extend((2,(i,j,k)) for k in range(4))
                states.append((3,(i,j,0)))
        return states + [(4,(3,0,0))]
    return states + [(2,(t,)) for t in range(10)] + [(3,(10,))]


def oracle():
    lines=[]
    for i in range(4):
        for j in range(4):
            terms=[]
            for k in range(4):
                p=f"p_{i}_{j}_{k}"
                a=f"$signed(a[{8*(15-4*i-k)}+:8])"
                b=f"$signed(b[{8*(15-4*k-j)}+:8])"
                lines.append(f"wire signed [15:0] {p} = {a} * {b};")
                terms.append("{{16{"+p+"[15]}}, "+p+"}")
            lines.append(f"wire [31:0] ref_{i}_{j} = "+" + ".join(terms)+";")
    return lines


def make_transaction(arch,fields,unknown):
    steps=schedule(arch)
    counters=("i_idx","j_idx","k_idx") if arch=="sequential" else ("cycle_cnt",)
    inputs=["input [127:0] a,b"]
    lines=oracle()
    tests=[]
    for n,w in fields.items():
        if n!="state":
            inputs.append(f"input [{w-1}:0] initial_{n}")
    for t,(state,values) in enumerate(steps):
        pins=[".clk(1'b0)",".rst_n(1'b1)"]
        inputs.append(f"input start_{t}")
        pins.append(f".start(start_{t})")
        for n in ("a","b"):
            if t:
                inputs.append(f"input [127:0] {n}_{t}")
            pins.append(f".{n}_in({n+'_'+str(t) if t else n})")
        if unknown:
            inputs.append(f"input [{unknown-1}:0] unknown_{t}")
            pins.append(f".unknown(unknown_{t})")
        done=t==len(steps)-1
        for n,w in fields.items():
            if n=="state":
                cur=f"{w}'d{state}"
            elif values is not None and n in counters:
                cur=f"{w}'d{values[counters.index(n)]}"
            else:
                cur=f"d_{t-1}_{n}" if t else "initial_"+n
            pins.append(f".q_{n}({cur})")
            lines.append(f"wire [{w-1}:0] d_{t}_{n};")
            pins.append(f".d_{n}(d_{t}_{n})")
        for n,w in (("busy",1),("done",1),("c_flat",512)):
            lines.append(f"wire [{w-1}:0] obs_{t}_{n};")
            pins.append(f".{n}(obs_{t}_{n})")
        lines.append(f"gold edge_{t}("+",".join(pins)+");")
        tests.extend((f"(obs_{t}_busy != 1'd{int(not done)})",f"(obs_{t}_done != 1'd{int(done)})"))
        if not done:
            ns,nv=steps[t+1]
            tests.append(f"(d_{t}_state != {fields['state']}'d{ns})")
            for n,v in zip(counters,nv,strict=True):
                tests.append(f"(d_{t}_{n} != {fields[n]}'d{v})")
        else:
            # Start while DONE may accept another transaction. Without start the
            # response continues to be held; the hold obligation below covers
            # arbitrary DONE states independently of this particular transaction.
            for i in range(4):
                for j in range(4):
                    tests.append(f"(ref_{i}_{j} != obs_{t}_c_flat[{32*(4*i+j)}+:32])")
    lines.append("assign bad = |{"+",\n".join(tests)+"};")
    return "module check_case("+",\n".join(inputs)+", output [0:0] bad);\n"+"\n".join(lines)+"\nendmodule\n"


def protocol(arch,fields,unknown):
    last=schedule(arch)[-1][0]
    inputs=["input [127:0] a,b", "input start,rst_n"]
    lines=[]
    pins=[".clk(1'b0)",".rst_n(rst_n)",".start(start)",".a_in(a)",".b_in(b)"]
    if unknown:
        inputs.append(f"input [{unknown-1}:0] unknown")
        pins.append(".unknown(unknown)")
    for n,w in fields.items():
        inputs.append(f"input [{w-1}:0] q_{n}")
        lines.append(f"wire [{w-1}:0] d_{n};")
        pins.extend((f".q_{n}(q_{n})",f".d_{n}(d_{n})"))
    lines.extend(["wire busy, done; wire [511:0] c;", "gold original("+",".join(pins)+
                  ",.busy(busy),.done(done),.c_flat(c));"])
    tests=["(!rst_n && d_state != 0)", "(rst_n && q_state == 0 && (busy || done || d_state != (start ? 1 : 0)))",
           f"(rst_n && q_state == {last} && (busy || !done || d_state != (start ? 1 : {last})))",
           f"(rst_n && q_state == {last} && !start && ((d_result != q_result) || (c != q_result)))"]
    lines.append("assign bad = |{"+",".join(tests)+"};")
    return "module check_case("+",".join(inputs)+", output [0:0] bad);\n"+"\n".join(lines)+"\nendmodule\n"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    report={"driver_sha256":digest(Path(__file__)), "architectures":{}}
    for arch in TOPS:
        folder=out/arch
        folder.mkdir()
        info=json.loads((a.models/arch/"inputs.json").read_text())["models"]["gold"]
        gold=a.models/arch/"gold.json"
        if digest(gold)!=info["edge_ir_sha256"]:
            raise ValueError(f"Changed source transition system {gold}")
        shutil.copyfile(gold,folder/"gold.json")
        # The proof only instantiates the source transition, including its
        # original multipliers. The shared solver reads an unused empty design.
        (folder/"gate.json").write_text('{"modules":{}}')
        f,u=info["fields"],info["undefined_input_bits"]
        result={}
        for case,hdl in (("protocol",protocol(arch,f,u)),("all_words", make_transaction(arch,f,u))):
            r=solve(folder,case,hdl,75)
            result[case]={"status":r["status"],"receipt_sha256":digest(folder/case/"result.json")}
        report["architectures"][arch]=result
        save(out/"result.json",report)


if __name__=="__main__":
    main()
