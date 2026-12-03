"""Prove the full one-edge transition after checking every physical state dependency."""
import argparse
import copy
from functools import lru_cache
from pathlib import Path
from prepare_sources import EDA,checked,execute,read,ref,save,RUN
from aes_models import binary


def transition_cut(raw,top):
    mod=raw["modules"][top]
    ports=mod["ports"]
    clock=ports["clk"]["bits"]
    cells=mod["cells"];q_to_d={};drivers={};state_cells=[]
    inputs={b for p in ports.values() if p["direction"]=="input" for b in p["bits"]}
    for name,c in cells.items():
        typ=c["type"]
        if typ=="$scopeinfo":
            if c.get("connections"):
                raise ValueError("Metadata cell unexpectedly has hardware connections")
            continue
        if typ=="$_DFF_P_":
            if c["connections"]["C"]!=clock or len(c["connections"]["Q"])!=1 or len(c["connections"]["D"])!=1:
                raise ValueError("Not a single common positive-edge pipeline clock")
            q=c["connections"]["Q"][0]
            if q in q_to_d:raise ValueError("Multiple state drivers")
            q_to_d[q]=c["connections"]["D"][0];state_cells.append(name)
        elif typ not in {"$_NOT_","$_BUF_","$_AND_","$_OR_","$_XOR_","$_XNOR_","$_NAND_","$_NOR_","$_MUX_","$_NMUX_"}:
            raise ValueError(f"Unsupported primitive in transition proof: {typ}")
        for pin,bits in c["connections"].items():
            if c["port_directions"][pin]=="output":
                for bit in bits:
                    if bit in drivers:raise ValueError("Multiple combinational drivers")
                    drivers[bit]=name
    if len(q_to_d)!=1601:raise ValueError("The complete output state must contain 1601 one-bit registers")
    visiting=set()
    @lru_cache(maxsize=None)
    def dependencies(bit):
        if isinstance(bit,str):
            if bit not in {"0","1"}:raise ValueError("Unknown functional state or input")
            return frozenset()
        if bit in q_to_d or bit in inputs:return frozenset([bit])
        if bit in visiting or bit not in drivers:raise ValueError("Cyclic or unbound combinational cone")
        visiting.add(bit);cell=cells[drivers[bit]]
        result=frozenset().union(*(dependencies(b) for pin,bus in cell["connections"].items()
            if cell["port_directions"][pin]=="input" for b in bus))
        visiting.remove(bit);return result
    states=set(q_to_d)
    for bit in q_to_d.values():
        leaves=dependencies(bit)
        if leaves&states or leaves&set(clock):raise ValueError("State feedback or combinational clock dependence is outside this pipeline theorem")
    exposed=set()
    for name in ["state_out","out_valid"]:
        for bit in ports[name]["bits"]:
            leaves=dependencies(bit)
            if not leaves or leaves-states:raise ValueError("Registered outputs depend on current inputs or lack a state driver")
            exposed.update(leaves)
    if exposed!=states:raise ValueError("Unobserved extra state was present")
    if dependencies(ports["in_ready"]["bits"][0])-set(ports["rst"]["bits"]):raise ValueError("Ready has an unexpected dependency")
    cut=copy.deepcopy(mod)
    for name in state_cells:del cut["cells"][name]
    def substitute(bits):return [q_to_d.get(b,b) for b in bits]
    for p in cut["ports"].values():p["bits"]=substitute(p["bits"])
    for c in cut["cells"].values():
        c["connections"]={k:substitute(v) for k,v in c["connections"].items()}
    for n in cut.get("netnames",{}).values():n["bits"]=substitute(n["bits"])
    return {"modules":{top:cut}}, {"state_register_bits":len(states),"all_registers_same_positive_clock":True,
        "no_state_feedback":True,"all_state_observable":True,"registered_outputs_independent_of_current_inputs":True,
        "ready_dependencies":["rst"],"q_to_d":{str(k):v for k,v in sorted(q_to_d.items())}}


def prove(folder,files,original,physical=False,mutation=None):
    folder.mkdir(parents=True,exist_ok=False)
    pointer=binary(folder/"binary",files,"sha3_round_pipeline",physical)
    raw=read(checked(pointer));cut,structure=transition_cut(raw,"sha3_round_pipeline")
    cut_path=folder/"transition.json";save(cut_path,cut)
    reference=folder/"reference.v"
    reference.write_text(checked(original).read_text().replace("module round(","module reference_round(",1))
    harness=folder/"miter.v"
    data="(data ^ 1600'd1)" if mutation=="data" else "data"
    valid="(!ov)" if mutation=="valid" else "ov"
    harness.write_text(f"""module proof(input clk,rst,iv,input [1599:0] state,input [63:0] rc,output good);
wire ready,ov;wire [1599:0] data,expected;
sha3_round_pipeline cut(.clk(clk),.rst(rst),.in_valid(iv),.state_in(state),.round_const(rc),.in_ready(ready),.out_valid(ov),.state_out(data));
reference_round reference(.in(state),.round_const(rc),.out(expected));
assign good=({data}==expected)&&({valid}==(iv&&!rst))&&(ready==!rst);
endmodule
""")
    script=folder/"prove.ys"
    script.write_text('read_json transition.json\nread_verilog reference.v miter.v\nprep -top proof -flatten\ncheck -assert\n'
        'sat -set-def-inputs -prove good 1 -verify -timeout 60 -dump_vcd witness.vcd\n')
    job=execute([EDA/"yosys","-s",script.name],folder,"proof.log",90)
    log=(folder/"proof.log").read_text()
    status="proved" if job["exit_code"]==0 and "no model found: SUCCESS!" in log else "counterexample" if "FAIL!" in log and (folder/"witness.vcd").exists() else "unresolved"
    result={"status":status,"driver":ref(Path(__file__)),"source_files":[ref(p) for p in files],"physical":physical,
        "original_round":original,"binary":pointer,"transition_model":ref(cut_path),"structure":structure,"script":ref(script),
        "miter":ref(harness),"job":job,"mutation":mutation,"mutation_location":"observed transition outputs" if mutation else None,
        "scope":"Exact 1601-bit next registered output function and ready; arbitrary inputs, no state feedback, one common positive clock. Composes for unbounded transactions after the first sampled edge.",
        "data_checked_when_invalid":True}
    if status=="counterexample":result["witness"]=ref(folder/"witness.vcd")
    save(folder/"result.json",result);return result


def main(out):
    source_path=RUN/"search/sha3-theta-source-v1/result.json";source=read(source_path);parent=source["programs"]["0"]
    out.mkdir(parents=True,exist_ok=False);cases={}
    for mutation in [None,"valid","data"]:
        tag=mutation or "original"
        result=prove(out/tag,[checked(parent["rtl"]),checked(parent["wrapper"])],source["original_source"],mutation=mutation)
        cases[tag]={"status":result["status"],"receipt":ref(out/tag/"result.json")}
        if result["status"]!=("counterexample" if mutation else "proved"):raise ValueError("Native transition control failed")
    save(out/"result.json",{"status":"passed","source_menu":ref(source_path),"driver":ref(Path(__file__)),"cases":cases,
        "independent_induction":ref(RUN/"search/sha3-theta-source-contract-v1/result.json"),"candidate_physical_evaluations":0})
    print("Complete pipeline transition theorem and both mutation controls passed",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True);a=p.parse_args();main(a.out.resolve())
