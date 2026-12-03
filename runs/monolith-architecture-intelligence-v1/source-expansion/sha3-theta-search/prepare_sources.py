"""Compile and prove the reserved source-only Keccak sharing menu before physical evaluation."""
import argparse
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;RUN=HERE.parents[1]
sys.path.insert(0,str(HERE.parent/"secworks-encipher-comparison"))
from aes_models import EDA,checked,execute,read,ref,save
from monolith.real_eda import elaborate_rtl

WRAPPER="""module sha3_round_pipeline(input clk,rst,in_valid,input [1599:0] state_in,input [63:0] round_const,
 output in_ready,output reg out_valid,output reg [1599:0] state_out);
 wire [1599:0] result;
 round impl(.in(state_in),.round_const(round_const),.out(result));
 assign in_ready=~rst;
 always @(posedge clk) begin
   state_out<=result;
   if(rst) out_valid<=1'b0; else out_valid<=in_valid;
 end
endmodule
"""


def program(mask):
    if type(mask) is not int or not 0<=mask<32:raise ValueError("Invalid edit selection")
    return [{"op":"share_column_parity","column":c} for c in range(5) if mask&(1<<c)]+[{"op":"STOP"}]


def emit(source,actions):
    if not actions or actions[-1]!={"op":"STOP"}:raise ValueError("Missing STOP")
    columns=[]
    for action in actions[:-1]:
        if set(action)!={"op","column"} or action["op"]!="share_column_parity" or type(action["column"]) is not int:
            raise ValueError("Invalid typed sharing operation")
        c=action["column"]
        if not 0<=c<5 or (columns and c<=columns[-1]):raise ValueError("Columns must be distinct and ascending")
        columns.append(c)
    if not columns:return source
    declaration="    genvar x, y;"
    old="              assign c[x][y] = a[x][y] ^ b[`sub_1(x)] ^ `rot_up_1(b[`add_1(x)]);"
    if source.count(declaration)!=1 or source.count(old)!=1:raise ValueError("Upstream theta structure changed")
    mask=sum(1<<c for c in columns)
    helper="""    wire [63:0] shared_theta[4:0];
    generate for(x=0;x<5;x=x+1) begin : monolith_theta
      assign shared_theta[x]=b[`sub_1(x)] ^ `rot_up_1(b[`add_1(x)]);
    end endgenerate
"""
    replacement=f"""              if ((5'd{mask} >> x) & 1)
                assign c[x][y] = a[x][y] ^ shared_theta[x];
              else
{old}"""
    return source.replace(declaration,declaration+"\n"+helper).replace(old,replacement)


def prove(folder,source,candidate,mutant=False):
    folder.mkdir()
    rtl=folder/"miter.v"
    a=source.replace("module round(","module original(",1)
    b=candidate.replace("module round(","module edited(",1)
    rtl.write_text(a+"\n"+b+"\nmodule proof(input [1599:0] state,input [63:0] rc,output good);\n"
        "wire [1599:0] a,b; original gold(state,rc,a); edited candidate(state,rc,b); assign good=(a==b); endmodule\n")
    ys=folder/"prove.ys"
    ys.write_text("read_verilog miter.v\nprep -top proof -flatten\nsat -set-def-inputs -prove good 1 -verify -timeout 30 -show state -show rc -dump_vcd witness.vcd\n")
    job=execute([EDA/"yosys","-s",ys.name],folder,"proof.log",45)
    log=(folder/"proof.log").read_text()
    status="proved" if job["exit_code"]==0 and "no model found: SUCCESS!" in log else "counterexample" if "model found: FAIL!" in log else "unresolved"
    result={"status":status,"intentional_corruption":mutant,"job":job,"miter":ref(rtl),"script":ref(ys),
            "arbitrary_state_bits":1600,"arbitrary_round_constant_bits":64,"output_bits_compared":1600}
    if status=="counterexample":result["witness"]=ref(folder/"witness.vcd")
    save(folder/"result.json",result)
    if status!=("counterexample" if mutant else "proved"):raise ValueError(f"Source proof {status}")
    return ref(folder/"result.json")


def main(out):
    reservation=RUN/"source-expansion/heldout-freecores-sha3-reservation-v1/reservation.json"
    reserved=read(reservation)
    source_path=next(checked(r) for r in reserved["source_files"] if r["path"].endswith("low_throughput_core/rtl/round.v"))
    source=source_path.read_text();out.mkdir(parents=True,exist_ok=False)
    result={"status":"preparing_source_menu","driver":ref(Path(__file__)),"protocol":ref(HERE/"source-protocol.md"),
            "reservation":ref(reservation),"original_source":ref(source_path),"programs":{},
            "candidate_physical_evaluations":0,"training_labels_added":0}
    for mask in range(32):
        folder=out/f"mask-{mask:02d}";folder.mkdir()
        rtl=folder/"round.v";rtl.write_text(emit(source,program(mask)))
        wrapper=folder/"interface.v";wrapper.write_text(WRAPPER)
        proof=prove(folder/"proof",source,rtl.read_text())
        el=elaborate_rtl([rtl,wrapper],"sha3_round_pipeline",folder/"elaboration",frontend="slang",tool_root=EDA.parent,timeout=60)
        if el["status"]!="complete":raise ValueError("Source hierarchy did not elaborate")
        result["programs"][str(mask)]={"program":program(mask),"rtl":ref(rtl),"wrapper":ref(wrapper),"source_proof":proof,
            "hierarchy":ref(Path(el["hierarchical_json"])),"elaboration":ref(folder/"elaboration/result.json")}
        save(out/"progress.json",result);print("Keccak source program",mask,"proved",flush=True)
    bad=emit(source,program(31)).replace("shared_theta[x]=b[`sub_1(x)]","shared_theta[x]=b[`add_1(x)]")
    result["mutation"]=prove(out/"incorrect_parity",source,bad,True)
    invalid=[[{"op":"share_column_parity","column":5},{"op":"STOP"}],
             [{"op":"share_column_parity","column":1}]*2+[{"op":"STOP"}],
             [{"op":"share_column_parity","column":0}]]
    for actions in invalid:
        try:emit(source,actions)
        except ValueError:continue
        raise ValueError("Malformed edit accepted")
    if len({r["rtl"]["sha256"] for r in result["programs"].values()})!=32:raise ValueError("Duplicate emitted programs")
    result.update(status="complete_source_only",invalid_scripts_rejected=len(invalid))
    save(out/"result.json",result);print("32 source programs qualified; no physical evaluations",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True);a=p.parse_args();main(a.out.resolve())
