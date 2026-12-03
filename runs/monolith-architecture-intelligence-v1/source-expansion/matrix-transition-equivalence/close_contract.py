#!/usr/bin/env python3
"""Verify the remaining reference MAC lemma, mutate the concrete final maps and remeasure both."""

import argparse
import json
import math
import re
import shutil
import sys
from pathlib import Path

from run import EDA, HERE, PARENT, PARENT_SHA, ROOT, TOPS, checked, digest, execute, save, solve
sys.path.insert(0,str(ROOT))
from monolith.architecture_timing import run_sequential_timing


def ref(path):
    return {"path":str(path.resolve().relative_to(ROOT)),"sha256":digest(path)}


def read(path):
    return json.loads(path.read_text())


def models_check(base):
    models=base/"matrix-transition-equivalence-v1"
    assurance=base/"matrix-transition-assurance-v1"
    bank=base/"matrix-edge-bank-audit-v1"
    contract=base/"matrix-transaction-oracle-v1"
    part=base/"matrix-mac-partition-v1"
    comp=base/"matrix-mac-consistency-v1"
    proofs=[]
    def require_case(directory,status):
        path=directory/"result.json"
        r=read(path)
        if r["status"]!=status: raise ValueError(f"{directory} is {r['status']}")
        solver=r.get("proof",r.get("solver"))
        if digest(directory/solver["log"])!=solver["log_sha256"]: raise ValueError(f"Unmatched solver log {path}")
        if "aig_sha256" in r:
            assert r["violation_outputs"]==1 and digest(directory/"check.aig")==r["aig_sha256"]
            assert digest(directory/"case.sv")==r["case_sha256"] and digest(directory/"case.ys")==r["script_sha256"]
        if status=="counterexample":
            witness=directory/("witness.vcd" if "solver" in r else "witness.aiw")
            assert witness.is_file() and digest(witness)==r["witness_sha256"]
        proofs.append(ref(path))
    for arch,count in (("sequential",5),("systolic",4)):
        for side in ("gold","gate"):
            require_case(bank/(arch+"_"+side),"proved")
        require_case(bank/(arch+"_gate_mutant"),"counterexample")
        for n in ["reset",*(f"state_{i}" for i in range(count) if (arch,i)!=("sequential",2))]:
            require_case(assurance/arch/n,"proved")
        require_case(assurance/arch/"output_mutation","counterexample")
        for n in ("protocol","all_words"):
            require_case(contract/arch/n,"proved")
    require_case(part/"relation/other_fields","proved")
    require_case(part/"routing/all_taps","proved")
    for i in range(16): require_case(comp/f"a_high_{i:02x}","proved")
    if digest(comp/"gate.json")!=digest(part/"arithmetic/gate.json"): raise ValueError("Changed arithmetic cut map")
    assert read(part/"result.json")["original_edge_sha256"]==digest(models/"sequential/gate.json")
    return models,proofs


def gold_mac(models,out):
    p=out/"reference_mac";p.mkdir()
    shutil.copyfile(models/"sequential/gold.json",p/"gold.json")
    (p/"gate.json").write_text('{"modules":{}}')
    m=read(p/"gold.json")["modules"]["gold"]
    inputs=[];pins=[];lines=[]
    for n,v in m["ports"].items():
        if v["direction"]!="input": continue
        w=len(v["bits"])
        val={"q_state":"3'd2","rst_n":"1'b1","clk":"1'b0"}.get(n,n)
        if val==n: inputs.append(f"input [{w-1}:0] {n}")
        pins.append(f".{n}({val})")
    for axis,idx in (("a","{q_i_idx,q_k_idx}"),("b","{q_k_idx,q_j_idx}")):
        rows=",".join(f"q_{axis}{i}" for i in range(4))
        lines += [f"wire [127:0] {axis}_bank={{{rows}}};",
                  f"wire signed [7:0] {axis}={axis}_bank[(15-{idx})*8+:8];"]
    lines+=["wire signed [15:0] product=a*b; wire [31:0] next_acc;",
            "gold source("+",".join(pins)+",.d_acc(next_acc));",
            "assign bad=(next_acc != (q_acc + {{16{product[15]}},product}));"]
    hdl="module check_case("+",".join(inputs)+", output [0:0] bad);\n"+"\n".join(lines)+"\nendmodule\n"
    res=solve(p,"source_mac",hdl,45)
    if res["status"]!="proved": raise ValueError("Reference MAC proof failed")
    return ref(p/"source_mac/result.json")


def physical_mutation(folder,top,mapfile,lib):
    text=mapfile.read_text()
    pat=r"(?m)^(\s*assign c_flat = )(\{[^;]+\});"
    mutated,n=re.subn(pat,r"\g<1>(\g<2>) ^ 512'd1;",text)
    if n!=1: raise ValueError(f"Expected one actual c_flat driver in {mapfile}")
    path=folder/"mutated-final.v";path.write_text(mutated)
    # At any post-reset completed response, flipping bit zero must be visible.
    # Replay an actual reachable all-zero transaction through each concrete
    # final mapped candidate. The same checker must first pass its original.
    latency=81 if top=="sequential_matmul" else 11
    fixture=folder/"witness-tb.sv"
    fixture.write_text(f"""module witness_tb;
reg clk=0,rst_n=0,start=0; wire busy,done; wire [511:0] c;
{top} dut(.clk(clk),.rst_n(rst_n),.start(start),.a_in(128'b0),.b_in(128'b0),.busy(busy),.done(done),.c_flat(c));
always #5 clk=~clk;
integer t;
initial begin
 repeat(2) @(negedge clk); rst_n=1; start=1;
 for(t=0;t<={latency};t=t+1) begin
  @(posedge clk); #1;
  if(done!==(t=={latency})) $fatal(1,"Control disagreed at cycle %0d",t);
  if(t=={latency}) begin
   if(c!==512'b0) $fatal(1,"MUTATION_WITNESS t=%0d c0=%h",t,c[31:0]);
   $display("ORIGINAL_OK t=%0d words=16",t);
  end
  @(negedge clk); start=0;
 end
 $finish;
end
endmodule
""")
    prior=read(HERE.parent/"bgordeev-mapped-ii-outcomes-v1"/("sequential" if latency==81 else "systolic")/"result.json")
    cells=checked(prior["cell_models"]);results={}
    for label,rtl in (("original",mapfile),("mutated",path)):
        obj=folder/(label+"-obj")
        build=execute([EDA/"verilator","--binary","--timing","--top-module","witness_tb","-Wno-fatal",
                       "--Mdir",obj,cells,rtl,fixture],folder,label+"-build.log",90)
        if build["status"]!="finished": raise ValueError(f"Compile failed in {folder}")
        run=execute([obj/"Vwitness_tb"],folder,label+"-sim.log",45)
        log=(folder/run["log"]).read_text()
        if label=="original":
            assert run["status"]=="finished" and f"ORIGINAL_OK t={latency} words=16" in log
        else:
            assert run["exit_code"] not in (0,None) and f"MUTATION_WITNESS t={latency} c0=00000001" in log
        results[label]={"build":build,"simulation":run,"netlist":ref(rtl)}
    return {"status":"original_passed_mutant_rejected","timed_netlist":ref(mapfile),"liberty":ref(lib),
            "functional_cell_models":ref(cells),"bench":ref(fixture),"runs":results}


def characterize(folder,arch,top,parent):
    c=parent["candidates"][arch];net=checked(c["final_mapped_netlist"]);lib=checked(parent["technology"]["liberty"])
    folder.mkdir();mutation=physical_mutation(folder,top,net,lib)
    save(folder/"mutation.json",mutation)
    script=folder/"area.ys";script.write_text(f'read_liberty -lib "{lib}"\nread_verilog "{net}"\n'
        f'hierarchy -check -top {top}\ntee -o area.json stat -json -liberty "{lib}"\n')
    area_job=execute([EDA/"yosys","-s",script.name],folder,"area.log",60)
    assert area_job["status"]=="finished"
    stat=read(folder/"area.json")["modules"]["\\"+top]
    area=stat["area"];assert math.isclose(area,c["mapped_cell_area_library_units"],abs_tol=1e-5)
    constraints=parent["matched_timing_constraints_except_checked_clock_period"]
    use=["clock_port","reset_port","clock_slew_ns","hold_uncertainty_ns","input_delay_ns","input_min_delay_ns",
         "input_slew_ns","output_delay_ns","output_load_ff","output_min_delay_ns","reset_inactive_value",
         "setup_uncertainty_ns","wire_load_model"]
    timing=run_sequential_timing(net,top,lib,folder/"timing",clock_period_ns=100,timeout=100,resume=False,
                                 **{k:constraints[k] for k in use})
    assert timing["measurement_status"]=="measured" and timing["verification"]["status"]=="complete"
    metrics=timing["metrics"];assert metrics["verified_setup_slack_ns"]>0 and metrics["verified_hold_slack_ns"]>0
    assert metrics["operating_period_ns"]==c["qualified_operating_period_ns"]
    assert abs(metrics["estimated_min_period_ns"]-c["estimated_min_clock_period_ns"])<1e-8
    vv=timing["verification"]; data=Path(vv["run_dir"])/"timing-data.txt"
    assert digest(data)==vv["output_sha256"]["timing-data.txt"]
    vals=dict(l.split(" ",1) for l in data.read_text().splitlines() if " " in l)
    drc={k:int(vals[k+"_violation_count"]) for k in ("max_slew","max_capacitance","max_fanout")}
    assert not any(drc.values()) and vv["specification"]["mapped_verilog_sha256"]==digest(net)
    save(folder/"timing-replay.json",timing)
    return {"mapping_and_transaction_proof":"pass","concrete_netlist_mutation":ref(folder/"mutation.json"),
            "area_library_units":area,"cell_count":stat["num_cells"],"cells_by_type":stat["num_cells_by_type"],
            "area_report":ref(folder/"area.json"),"area_job":area_job,"timing_receipt":ref(folder/"timing-replay.json"),
            "constraints":vv["specification"]["constraints"],"opensta_data":ref(data),"timing_metrics":metrics,
            "electrical_violations":drc, "latency_cycles":c["latency_cycles"],
            "initiation_interval_cycles":c["sustained_initiation_interval_cycles"],
            "latency_ns":c["latency_ns_at_qualified_period"],
            "sustained_operations_per_second":c["sustained_matrix_operations_per_second_at_qualified_period"],
            "source":c["source_files"],"graph":c["architecture_graph"],"final_map":c["final_mapped_netlist"],
            "original_finite_mapped_oracle":c["mapped_oracle_workload"],
            "measured_intervals":c["mapped_repeated_transaction_receipt"]}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    if digest(PARENT)!=PARENT_SHA: raise ValueError("Frozen comparison changed")
    parent=read(PARENT)
    models,proofs=models_check(HERE.parent)
    proofs.append(gold_mac(models,out))
    candidates={arch:characterize(out/arch,arch,top,parent) for arch,top in TOPS.items()}
    result={"schema":"monolith-n4-compositional-qualification-v1","status":"qualified",
            "contract":ref(HERE/"contract.md"),"parent_measurements":ref(PARENT),"proofs":proofs,
            "driver":ref(Path(__file__)), "candidates":candidates,"pareto_relation":"tradeoff",
            "reset_scope":"active-low reset spans a sampled edge; stable release; no recovery/removal claim",
            "evidence_scope":"unbounded ordered transaction equivalence after sampled reset; pre-layout Nangate45",
            "prior_timeout":"sequential unpartitioned multiply-accumulate miter","excluded_claims":["power","post-route","silicon"]}
    save(out/"result.json",result);print("qualified",len(proofs),list(candidates))


if __name__=="__main__":
    main()
