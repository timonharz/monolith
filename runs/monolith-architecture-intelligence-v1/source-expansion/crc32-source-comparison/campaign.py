#!/usr/bin/env python3
"""Verify and measure the two pinned byte-parallel CRC-32 XOR implementations."""

import argparse
import binascii
import copy
import json
import os
import random
import re
import subprocess
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"matrix-transition-equivalence"))
from run import EDA, ROOT, checked, digest, execute, save
from close_contract import ref
sys.path.insert(0,str(ROOT))
from monolith.architecture_eda import synthesize_architecture
from monolith.architecture_timing import run_sequential_timing
from monolith.real_eda import elaborate_rtl

SRC=HERE.parent/"upstream/verilog-lfsr-c1f86d0"
PIN="c1f86d036745935f3812ec6ddc7821c70ef4c9de"
FILES=[SRC/"rtl/lfsr.v",SRC/"rtl/lfsr_crc.v"]
LIB=ROOT/".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
CELLS=HERE.parent/"ibex-picorv32-mul-pair-v1/records/mapped-functional-simulation-v1/nangate45-cells.v"
STYLES=("LOOP","REDUCTION")


def samples(folder):
    rng=random.Random(921071)
    crc=0
    traces=[]
    digits=b"123456789"
    for i in range(1024):
        reset=int(i in (0,129,130,763))
        valid=1 if i<=128 else rng.randrange(2)
        data=digits[i-1] if 1<=i<=9 else rng.randrange(256)
        if reset:crc=0
        elif valid:crc=binascii.crc32(bytes([data]),crc)&0xffffffff
        traces.append((reset,valid,data,crc))
    assert traces[9][-1]==0xcbf43926
    (folder/"vectors.hex").write_text("".join(f"{r:x}{v:x}{d:02x}{c:08x}\n" for r,v,d,c in traces))


def source_wrapper(top,style):
    return (f"module {top}(input clk,rst,input [7:0] data_in,input data_in_valid,output [31:0] crc_out);\n"
            f'lfsr_crc #(.STYLE("{style}")) impl(.clk(clk),.rst(rst),.data_in(data_in),'
            ".data_in_valid(data_in_valid),.crc_out(crc_out));\nendmodule\n")


def mapped_sim(folder,top,files,vectors,label,mutant=False):
    tb=folder/(label+"_tb.sv")
    tb.write_text(f"""module crc_tb;
reg clk=0,rst=0,valid=0; reg [7:0] data=0; wire [31:0] crc;
reg [47:0] vectors[0:1023]; integer i;
{top} dut(.clk(clk),.rst(rst),.data_in(data),.data_in_valid(valid),.crc_out(crc));
always #5 clk=~clk;
initial begin
 $readmemh("{vectors}",vectors);
 for(i=0;i<1024;i=i+1) begin
  @(negedge clk); rst=vectors[i][44]; valid=vectors[i][40]; data=vectors[i][39:32];
  @(posedge clk); #1;
  if(crc!==vectors[i][31:0]) $fatal(1,"CRC_MISMATCH cycle=%0d expected=%h got=%h",i,vectors[i][31:0],crc);
 end
 $display("CRC_OK 1024 checks"); $finish;
end
endmodule\n""")
    exe=label+".vvp"
    build=execute([EDA/"iverilog","-g2012","-s","crc_tb","-o",exe,*files,tb],folder,label+"-build.log",30)
    if build["status"]!="finished":raise RuntimeError(build)
    sim=execute([EDA/"vvp",exe],folder,label+"-sim.log",30)
    log=(folder/sim["log"]).read_text()
    if mutant: assert sim["exit_code"]==1 and "CRC_MISMATCH" in log
    else: assert sim["status"]=="finished" and "CRC_OK 1024" in log
    return {"build":build,"simulation":sim,"bench":ref(tb),"vectors":ref(vectors),
            "status":"counterexample" if mutant else "passed","checks":1 if mutant else 1024}


def proof_ir(folder,files,top,gate):
    if gate:
        header=f'read_liberty -ignore_miss_func "{LIB}"\nread_verilog "{files[0]}"'
    else:
        (folder/"sources.f").write_text("".join(json.dumps(str(p))+"\n" for p in ("--top",top,*files)))
        header="read_slang -F sources.f"
    script=folder/"proof-model.ys"
    script.write_text(header+f"\nhierarchy -check -top {top}\nproc\nflatten\nopt\n"
                      "techmap\nopt\ndffunmap\nopt_clean\ncheck -assert\nwrite_json binary.json\n")
    res=execute([EDA/"yosys","-s",script.name],folder,"proof-model.log",45)
    save(folder/"proof-model-result.json",res)
    assert res["status"]=="finished"
    return json.loads((folder/"binary.json").read_text())["modules"][top],res


def affine_check(module):
    """Exact canonical Boolean affine forms over 32 previous CRC and eight data bits.

    Intern intermediate Boolean monomials when technology mapping expresses
    an XOR through non-affine gates. Arithmetic uses x*x=x and coefficients
    modulo two. The final state is checked against an independent linear oracle.
    """
    p=module["ports"];cells=module["cells"]
    const=1<<40
    nonlinear={};symbols={}
    first_extra=41+sum("DFF" in c["type"] for c in cells.values())
    def monomials(value):
        while value:
            bit=value&-value;value^=bit;index=bit.bit_length()-1
            yield (0 if bit==const else symbols.get(index,bit))
    def basis(m):
        if m==0:return const
        if m.bit_count()==1:return m
        if m not in nonlinear:
            if len(nonlinear)>=65536:raise ValueError("Boolean polynomial resource limit")
            idx=first_extra+len(nonlinear);nonlinear[m]=idx;symbols[idx]=m
        return 1<<nonlinear[m]
    def product(a,b):
        if a==0 or b==0:return 0
        if a==const or a==b:return b
        if b==const:return a
        if a^b==const:return 0
        val=0
        for lhs in monomials(a):
            for rhs in monomials(b):val^=basis(lhs|rhs)
        return val
    ff={n:c for n,c in cells.items() if "DFF" in c["type"]}
    q={c["connections"]["Q"][0] for c in ff.values()}
    logic=[c for c in cells.values() if c not in ff.values() and c["type"]!="$scopeinfo"]
    # Infer a representation of each real flop from the source-visible feedback
    # state or the output. Handle optimized complementary outputs explicitly.
    state=module["netnames"]["impl.state_reg"]["bits"]
    crc=p["crc_out"]["bits"]
    for f in ff.values():
        assert f["type"]=="$_DFF_P_" and f["connections"]["C"]==p["clk"]["bits"]
    def propagate(known, pending):
        while pending:
            later=[]
            for c in pending:
                w=c["connections"];kind=c["type"]
                if any(b not in known for n,bus in w.items() if c["port_directions"][n]=="input" for b in bus):
                    later.append(c);continue
                a=known[w["A"][0]]
                if kind=="$_NOT_":v=a^const
                else:
                    b=known[w["B"][0]]
                    if kind=="$_XOR_":v=a^b
                    elif kind=="$_XNOR_":v=a^b^const
                    elif kind=="$_AND_":v=product(a,b)
                    elif kind=="$_OR_":v=product(a^const,b^const)^const
                    elif kind=="$_MUX_":
                        s=known[w["S"][0]]
                        v=a^product(s,a^b)
                    else:raise ValueError(f"Unknown binary primitive {kind}")
                known[w["Y"][0]]=v
            if len(later)==len(pending):return later
            pending=later
        return []
    def pin_truth():
        # Map reachable Q levels using only direct or inverted copies of the
        # documented feedback/output bits, then confirm both visible buses.
        vals={b:(1<<i)^const for i,b in enumerate(state) if isinstance(b,int)}
        vals.update({b:1<<i for i,b in enumerate(crc) if isinstance(b,int)})
        invs=[c for c in logic if c["type"]=="$_NOT_"]
        while True:
            length=len(vals)
            for c in invs:
                a=c["connections"]["A"][0];y=c["connections"]["Y"][0]
                if y in vals and a not in vals:vals[a]=vals[y]^const
                if a in vals and y not in vals:vals[y]=vals[a]^const
            if len(vals)==length:break
        if not q<=vals.keys():raise ValueError("Cannot certify every physical FF using the CRC relation")
        return {b:vals[b] for b in q}
    curr=pin_truth()
    rows=[]
    for reset,valid in ((1,0),(1,1),(0,0),(0,1)):
        # For reset the result must be independent of all pre-reset state. Give
        # every FF its own basis variable, including duplicate physical FFs.
        start={b:1<<(41+i) for i,b in enumerate(sorted(q))} if reset else curr.copy()
        vals={"0":0,"1":const,**start,p["clk"]["bits"][0]:0,p["rst"]["bits"][0]:const*reset,
              p["data_in_valid"]["bits"][0]:const*valid}
        vals.update({b:1<<(32+i) for i,b in enumerate(p["data_in"]["bits"])})
        remaining=propagate(vals,logic)
        if remaining:raise ValueError("Unsupported storage/cycle or undriven combinational input")
        if not reset:
            assert [vals[b] for b in crc]==[1<<i for i in range(32)]
        term=[(1<<i)^const for i in range(32)]
        if valid:
            for j in range(8):
                fb=term[0]^(1<<(32+j))
                term=term[1:]+[0]
                term=[v^(fb if 0xedb88320>>i&1 else 0) for i,v in enumerate(term)]
        expected=[0]*32 if reset else [v^const for v in term]
        for c in ff.values():
            Q=c["connections"]["Q"][0];D=c["connections"]["D"][0]
            pol=bool(curr[Q]&const);base=curr[Q]^(const if pol else 0)
            assert base.bit_count()==1 and base.bit_length()<=32
            assert vals[D]==expected[base.bit_length()-1]^(const if pol else 0)
        rows.append({"reset":reset,"valid":valid,"proved_next_state_bits":len(ff)})
    return {"status":"proved","type":"induction over exact Boolean algebraic normal forms",
            "all_q_covered":len(q),"combinational_primitives":len(logic),"modes":rows,
            "intermediate_nonlinear_monomials":len(nonlinear),
            "invariant":"all FFs represent identified CRC bits or their complements; reset establishes relation from independent states"}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--out",type=Path,required=True)
    a=parser.parse_args();out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    git=["git","-C",str(SRC)]
    assert subprocess.check_output(git+["rev-parse","HEAD"],text=True).strip()==PIN
    for path in [*FILES,SRC/"COPYING",SRC/"tb/lfsr_crc/test_lfsr_crc.py"]:
        assert path.read_bytes()==subprocess.check_output(git+["show",PIN+":"+str(path.relative_to(SRC))])
    samples(out)
    pins={"repository":"https://github.com/alexforencich/verilog-lfsr","commit":PIN,
          "source_files":list(map(ref,FILES)),"license":ref(SRC/"COPYING"),"upstream_test":ref(SRC/"tb/lfsr_crc/test_lfsr_crc.py")}
    save(out/"source-pins.json",pins)
    report={"driver":ref(Path(__file__)),"source_pins":ref(out/"source-pins.json"),"candidates":{}}
    for style in STYLES:
        d=out/style.lower();d.mkdir()
        top="crc_"+style.lower()
        wrapper=d/(top+".v");wrapper.write_text(source_wrapper(top,style))
        files=FILES+[wrapper];tests={}
        f=d/"source";f.mkdir()
        mod,prep=proof_ir(f,files,top,False)
        tests["source_proof"]=affine_check(mod);tests["source_proof"]["model_build"]=prep
        tests["source_simulation"]=mapped_sim(f,top,files,out/"vectors.hex","source")
        save(f/"result.json",tests)
        e=elaborate_rtl(files,top,d/"elaboration",frontend="slang",tool_root=EDA.parent,timeout=60)
        s=synthesize_architecture(files,top,d/"synthesis",frontend="slang",liberty=LIB,tool_root=EDA.parent,
                                  driving_cell="BUF_X1",output_load_ff=5.0,timeout=90)
        assert e["status"]==s["status"]=="complete"
        mapped=Path(s["mapped_verilog"]);f=d/"mapped";f.mkdir()
        mod,prep=proof_ir(f,[mapped],top,True)
        tests["final_map_proof"]=affine_check(mod);tests["final_map_proof"]["model_build"]=prep
        mutant_ir=copy.deepcopy(mod)
        flip=next(c for c in mutant_ir["cells"].values() if c["type"]=="$_DFF_P_")
        old=flip["connections"]["D"];new=max(x for c in mod["cells"].values()
            for bus in c["connections"].values() for x in bus if isinstance(x,int))+1
        mutant_ir["cells"]["mutate_D"]={"type":"$_NOT_","port_directions":{"A":"input","Y":"output"},"connections":{"A":old,"Y":[new]}}
        flip["connections"]["D"]=[new]
        try:affine_check(mutant_ir)
        except AssertionError:tests["transition_mutation"]="rejected"
        else:raise ValueError("Corrupt CRC transition was accepted")
        tests["final_map_simulation"]=mapped_sim(f,top,[CELLS,mapped],out/"vectors.hex","mapped")
        mutant=f/"mutant.v"
        # Change only the physical module's external bit zero. The same
        # compiled workload must distinguish the reachable result after reset.
        orig=mapped.read_text()
        inner=orig.replace("module "+top+"(","module original(",1)
        assert inner!=orig
        mutant.write_text(inner+f"\nmodule {top}(input clk,rst,data_in_valid,input [7:0] data_in,output [31:0] crc_out);\n"
            "wire [31:0] c; original dut(.clk(clk),.rst(rst),.data_in(data_in),.data_in_valid(data_in_valid),.crc_out(c));\n"
            "assign crc_out=c^32'd1; endmodule\n")
        tests["mutation"]=mapped_sim(f,top,[CELLS,mutant],out/"vectors.hex","mutated",True)
        save(f/"result.json",tests)
        # rst is synchronous: time its input-to-register path as an ordinary
        # data input. Inspect the flow's reset support before admitting a label.
        timing=run_sequential_timing(mapped,top,LIB,d/"timing",clock_port="clk",reset_port=None,
                                     reset_inactive_value=0,clock_period_ns=100,timeout=60,resume=False)
        save(d/"timing-replay.json",timing)
        report["candidates"][style]={"source_wrapper":ref(wrapper),"hierarchy":ref(d/"elaboration/hierarchy.json"),
            "source_checks":ref(d/"source/result.json"),"final_checks":ref(f/"result.json"),
            "mapped_netlist":ref(mapped),"synthesis":ref(d/"synthesis/result.json"),"timing":ref(d/"timing-replay.json"),
            "timing_status":timing["measurement_status"],"timing_metrics":timing["metrics"],"transaction_latency_edges":1,
            "sustained_initiation_interval":1,"library":ref(LIB)}
        save(out/"result.json",report)
        print(style,timing["measurement_status"],flush=True)


if __name__=="__main__":
    main()
