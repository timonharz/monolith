#!/usr/bin/env python3
"""Use the native Yosys sequential SAT model to check the CRC induction independently."""
import argparse
import json
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"matrix-transition-equivalence"))
from run import EDA, digest, execute, save
from close_contract import ref


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign",type=Path,required=True);parser.add_argument("--out",type=Path,required=True)
    a=parser.parse_args();out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    report={"driver":ref(Path(__file__)),"campaign":ref(a.campaign/"result.json"),"cases":{}}
    for style in ("loop","reduction"):
        for side in ("source","mapped"):
            d=out/(style+"_"+side);d.mkdir()
            raw=a.campaign/style/side/"binary.json";m=json.loads(raw.read_text())["modules"]["crc_"+style]
            state=m["netnames"]["impl.state_reg"]["bits"]
            assert len(state)==32 and all(isinstance(b,int) for b in state)
            for n in m["netnames"].values():n["attributes"].pop("init",None)
            m["ports"]["feedback"]={"direction":"output","bits":state}
            m["netnames"]["feedback"]={"hide_name":0,"attributes":{},"bits":state}
            m["attributes"].pop("top",None)
            (d/"physical.json").write_text(json.dumps({"modules":{"physical":m}},separators=(",",":")))
            (d/"check.sv").write_text("""module check(input clk,rst,data_in_valid,input [7:0] data_in,output invariant,correct);
wire [31:0] crc,feedback; physical dut(.clk(clk),.rst(rst),.data_in_valid(data_in_valid),.data_in(data_in),.crc_out(crc),.feedback(feedback));
function automatic [31:0] calc(input [31:0] previous,input [7:0] d);
  integer k; reg [31:0] v;
  begin v=~previous; for(k=0;k<8;k=k+1) v=(v>>1)^((v[0]^d[k])?32'hedb88320:32'b0);calc=~v;end
endfunction
reg [31:0] expected;
always @(posedge clk) expected <= rst ? 32'b0 : data_in_valid ? calc(crc,data_in) : crc;
assign invariant=(feedback==~crc);
assign correct=invariant && (expected==crc);
endmodule
""")
            for name,premise in (("reset","-set-at 1 rst 1"),("induction","-set-at 1 invariant 1")):
                # Simplify the independent word recurrence into genuine XORs
                # before lowering to SAT. All 32 output bits are checked.
                body="read_json physical.json\nread_verilog -sv check.sv\nprep -top check -flatten\n"
                (d/(name+".ys")).write_text(body+f"sat -seq 2 {premise} -prove-skip 1 -prove correct 1 -verify\n")
                res=execute([EDA/"yosys","-s",name+".ys"],d,name+".log",35)
                log=(d/(name+".log")).read_text()
                status="proved" if res["status"]=="finished" and "no model found: SUCCESS!" in log else (
                    "counterexample" if "model found: FAIL!" in log else res["status"])
                report["cases"][d.name+"_"+name]={"status":status,"solver":res,"raw":ref(raw),
                                             "property":ref(d/"check.sv"),"script":ref(d/(name+".ys"))}
                save(out/"result.json",report)
                print(d.name,name,status,flush=True)


if __name__=="__main__":
    main()
