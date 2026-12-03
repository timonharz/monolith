"""Compositional source MAC proof at the real word-level multiply cell."""

import json
import shutil
from pathlib import Path

from close_contract import read, ref
from mac_partition import putport
from run import EDA, digest, execute, save, solve


def prove(models,out):
    p=out/"reference_mac";p.mkdir()
    src=models/"sequential/gold.json"
    original=read(src)
    m=original["modules"]["gold"]
    muls=[(n,c) for n,c in m["cells"].items() if c["type"]=="$mul"]
    assert len(muls)==1
    name,mul=muls[0]
    port=mul["connections"]
    assert all(len(port[n])==16 for n in ("A","B","Y"))
    assert all(int(mul["parameters"][s+"_WIDTH"],2)==16 for s in ("A","B","Y"))
    for n in ("A","B"):putport(m,"arg_"+n,"output",port[n])
    (p/"gold.json").write_text(json.dumps(original,separators=(",",":")))
    (p/"gate.json").write_text('{"modules":{}}')
    inputs=[];pins=[];lines=[]
    for n,v in m["ports"].items():
        if v["direction"]!="input":continue
        val={"q_state":"3'd2","rst_n":"1'b1","clk":"1'b0"}.get(n,n)
        if val==n:inputs.append(f"input [{len(v['bits'])-1}:0] {n}")
        pins.append(f".{n}({val})")
    for axis,idx in (("a","{q_i_idx,q_k_idx}"),("b","{q_k_idx,q_j_idx}")):
        rows=",".join(f"q_{axis}{i}" for i in range(4))
        lines += [f"wire [127:0] {axis}_bank={{{rows}}};",
                  f"wire signed [7:0] {axis}={axis}_bank[(15-{idx})*8+:8];"]
    inst="gold source("+",".join(pins)
    body=["wire [15:0] A,B;",inst+",.arg_A(A),.arg_B(B));",
          "assign bad=(A!={{8{a[7]}},a}) || (B!={{8{b[7]}},b});"]
    def mod(ins,body):return "module check_case("+",".join(ins)+",output [0:0] bad);\n"+"\n".join(body)+"\nendmodule\n"
    r=solve(p,"operand_addresses",mod(inputs,lines+body),30)
    assert r["status"]=="proved"
    # Prove the sink for all 65536 possible intermediate products. No assumption
    # that an arbitrary sign bit is correlated with a particular operand pair.
    d=p/"sink";d.mkdir();shutil.copyfile(p/"gate.json",d/"gate.json")
    orig=read(src);m=orig["modules"]["gold"]; del m["cells"][name];putport(m,"symbolic_product","input",port["Y"])
    (d/"gold.json").write_text(json.dumps(orig,separators=(",",":")))
    body=["wire [31:0] actual;",inst+",.symbolic_product(product),.d_acc(actual));",
          "assign bad=(actual!=(q_acc+{{16{product[15]}},product}));"]
    r=solve(d,"sum",mod(inputs+["input [15:0] product"],body),30)
    assert r["status"]=="proved"
    # A and B have already been proved to be 16-bit sign extensions. Their
    # signed/unsigned interpretation cannot change the low 16 product bits.
    smt="""(set-logic QF_BV)
(declare-const a (_ BitVec 8))
(declare-const b (_ BitVec 8))
(define-fun aa () (_ BitVec 16) ((_ sign_extend 8) a))
(define-fun bb () (_ BitVec 16) ((_ sign_extend 8) b))
(assert (distinct (bvmul aa bb) ((_ extract 15 0)
  (bvmul ((_ sign_extend 16) aa) ((_ sign_extend 16) bb)))))
(check-sat)
"""
    (p/"multiply.smt2").write_text(smt)
    z=execute([EDA/"z3","multiply.smt2"],p,"multiply.log",12)
    assert z["status"]=="finished" and (p/"multiply.log").read_text().strip()=="unsat"
    res={"status":"proved","source_edge_ir":ref(src),"multiply_cell":name,"parameters":mul["parameters"],
         "operand_addresses":ref(p/"operand_addresses/result.json"),"sum":ref(d/"sum/result.json"),
         "word_proof":z,"word_property":ref(p/"multiply.smt2"),"driver":ref(Path(__file__))}
    save(p/"result.json",res)
    return ref(p/"result.json")
