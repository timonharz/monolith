"""Inductive one-stage transaction contract against the actual upstream Keccak round."""
import argparse
from pathlib import Path
from prepare_sources import EDA,checked,execute,read,ref,save,RUN


def prove(folder,files,original,liberty=None,mutation=None):
    folder.mkdir(parents=True,exist_ok=False)
    source=checked(original).read_text()
    golden=folder/"reference_round.v"
    golden.write_text(source.replace("module round(","module reference_round(",1))
    harness=folder/"contract.sv"
    valid="!out_valid" if mutation=="valid" else "out_valid"
    data="(state_out ^ 1600'd1)" if mutation=="data" else "state_out"
    harness.write_text(f"""module contract(input clk,rst,in_valid,input [1599:0] state_in,input [63:0] round_const);
wire in_ready,out_valid;wire [1599:0] state_out;
sha3_round_pipeline dut(clk,rst,in_valid,state_in,round_const,in_ready,out_valid,state_out);
reg past_valid=0;reg previous_accept;reg [1599:0] previous_state;reg [63:0] previous_constant;
wire [1599:0] expected;
reference_round reference(previous_state,previous_constant,expected);
always @(posedge clk) begin
  past_valid<=1;
  previous_accept<=in_valid && !rst;
  previous_state<=state_in;
  previous_constant<=round_const;
  if(past_valid) begin
    assert(in_ready==!rst);
    assert(({valid})==previous_accept);
    if(previous_accept) assert(({data})==expected);
  end
end
endmodule
""")
    ys=folder/"induction.ys"
    lib=f'read_liberty -ignore_miss_func "{liberty}"\n' if liberty else ""
    ys.write_text(lib+"read_verilog -formal -sv "+" ".join('"'+str(p.resolve())+'"' for p in [*files,golden,harness])+"\n"
        "hierarchy -check -top contract\nproc\nflatten\nopt\nasync2sync\ndffunmap\nopt\n"
        "sat -set-def-inputs -prove-asserts -tempinduct -seq 2 -maxsteps 4 -verify -timeout 60 -dump_vcd witness.vcd\n")
    job=execute([EDA/"yosys","-s",ys.name],folder,"induction.log",90)
    log=(folder/"induction.log").read_text()
    passed=job["exit_code"]==0 and "Induction step proven: SUCCESS!" in log
    rejected="FAIL!" in log and (folder/"witness.vcd").exists()
    status="proved_inductively" if passed else "counterexample" if rejected else "unresolved"
    result={"status":status,"driver":ref(Path(__file__)),"job":job,"script":ref(ys),"harness":ref(harness),
            "original_round":original,"source_files":[ref(p) for p in files],"liberty":ref(liberty) if liberty else None,
            "mutation":mutation,"mutation_location":"observed DUT interface" if mutation else None,
            "scope":{"state_bits":1600,"round_constant_bits":64,"output_bits_compared":1600,
                     "latency_stages":1,"initiation_interval":1,"reset":"arbitrary synchronous reset on any sampled edge",
                     "accepted":"in_valid && !rst","validity":"out_valid exactly matches previous accepted transaction",
                     "ordering":"data corresponds to the immediately preceding accepted input; valid may remain high on every cycle",
                     "unbounded_transactions":passed,"data_while_invalid":"unconstrained by the interface contract"}}
    if rejected:result["witness"]=ref(folder/"witness.vcd")
    save(folder/"result.json",result)
    return result


def main(out):
    source_path=RUN/"search/sha3-theta-source-v1/result.json";source=read(source_path);parent=source["programs"]["0"]
    out.mkdir(parents=True,exist_ok=False)
    cases={}
    for mut in [None,"valid","data"]:
        name=mut or "original"
        result=prove(out/name,[checked(parent["rtl"]),checked(parent["wrapper"])],source["original_source"],mutation=mut)
        cases[name]={"receipt":ref(out/name/"result.json"),"status":result["status"]}
        if result["status"]!=("counterexample" if mut else "proved_inductively"):
            raise ValueError(f"Pipeline contract {name}: {result['status']}")
    if len({r["wrapper"]["sha256"] for r in source["programs"].values()})!=1:raise ValueError("Candidate pipeline wrappers differ")
    save(out/"result.json",{"status":"passed","source_menu":ref(source_path),"driver":ref(Path(__file__)),"cases":cases,
        "composition":"All 32 exact combinational round proofs plus a shared byte-identical inductively verified pipeline wrapper.",
        "candidate_physical_evaluations":0,"training_labels_added":0})
    print("Unbounded source pipeline proved; validity and data corruptions rejected",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True);a=p.parse_args();main(a.out.resolve())
