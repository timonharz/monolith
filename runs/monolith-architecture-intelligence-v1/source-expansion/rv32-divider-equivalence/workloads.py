"""Reconcile native RTL and physical-library simulations with an independent RV32 numeric oracle."""
import argparse
import re
import shutil
import statistics
from pathlib import Path
from models import CELLS, EDA, HERE, NAMES, checked, execute, read, ref, save
from screen import OPS, oracle


def expected_cycles(name, op, a, b):
    if name == "picorv32":
        return 36
    # Rank the two preprocessing operands exactly in unbounded integer arithmetic.
    na, nb = bool(op & 1 and a >> 31), bool(op & 1 and b >> 31)
    A = (1 << 32)-a if na else a
    B = (1 << 32)-b if nb else b
    if B == 0 or nb and B == 1:
        return 1
    k = (2*A-1 if na else A).bit_length() - (B-1 if nb else B).bit_length()
    return 1 if k < 0 else k+2


def run(folder, name, design, mode, vectors, lengths):
    folder.mkdir()
    top = design["top"]
    net = checked(design["netlist"])
    bench = folder / "bench.sv"
    bench.write_text((HERE / "workload.sv").read_text().replace("DIVIDER_TOP",top).replace("LONGEST",str(lengths[name])))
    shutil.copyfile(vectors, folder / "vectors.hex")
    if mode == "source":
        files = [checked(r) for r in design["source_files"]]
        command = [EDA/"verilator","--binary","--timing","--top-module","bench","--Mdir",folder/"obj","-j","2","-Wno-fatal",
                   *files,bench]
        sim = [folder / "obj/Vbench"]
    else:
        if mode == "mutated":
            corrupted = folder / "physical-mutant.v"
            original = net.read_text()
            header = "module " + top + "("
            if original.count(header) != 1:
                raise ValueError("Physical module boundary changed")
            top_ports = "input clk,rst_n,request,input [1:0] op,input [31:0] a,b,output valid,output [31:0] result"
            corrupted.write_text(original.replace(header,"module original(",1) + f"\nmodule {top}({top_ports});\n"
                 "wire [31:0] clean; original u(.clk(clk),.rst_n(rst_n),.request(request),.op(op),.a(a),.b(b),"
                 ".valid(valid),.result(clean)); assign result=clean^32'd1; endmodule\n")
            net = corrupted
        files = [CELLS,net]
        command = [EDA/"iverilog","-g2012","-s","bench","-o","sim.vvp",*files,bench]
        sim = [EDA/"vvp","sim.vvp"]
    build = execute(command,folder,"build.log",75)
    run_job = execute(sim,folder,"simulation.log",50) if build["status"]=="finished" else None
    log = (folder/"simulation.log").read_text() if run_job else ""
    record = {"mode":mode,"files":[ref(f) for f in files],"bench":ref(bench),"vectors":ref(folder/"vectors.hex"),
              "build":build,"execution":run_job,"timed_netlist":design["netlist"],"status":"unresolved"}
    if mode == "mutated":
        if run_job and run_job["status"]=="tool_error" and "ARITHMETIC_MISMATCH tag=0" in log:
            record["status"]="counterexample"
    elif run_job and run_job["status"]=="finished" and "COMPLETE" in log:
        lines = re.findall(r"^RETURN (\d+) (\d+) (\d+) ([0-9a-fA-F]+) (\d+)$",log,re.M)
        canceled = list(map(int,re.findall(r"^CANCEL (\d+)$",log,re.M)))
        packed = [int(s,16) for s in vectors.read_text().splitlines()]
        if len(packed)!=1024 or len(lines)!=1025+lengths[name] or canceled!=list(range(lengths[name])):
            raise ValueError("Incomplete transaction or reset coverage")
        observed = []
        for i,(tag,accepted,age,word,_) in enumerate(lines):
            tag = int(tag)
            expected_tag = i if i<1025 else 2000+i-1025
            if tag != expected_tag:
                raise ValueError("Reordered, missing or repeated response")
            v=packed[tag % 1024 if tag<2000 else tag-2000]
            op,a,b = v>>96,(v>>64)&0xffffffff,(v>>32)&0xffffffff
            if int(word,16)!=oracle(op,a,b) or int(age)!=expected_cycles(name,op,a,b):
                raise ValueError("Source argument, oracle, latency or response disagreement")
            observed.append({"tag":tag, "accept_edge":int(accepted), "latency":int(age), "word":int(word,16), "op":OPS[op]})
        first = observed[:1024]
        intervals = [y["accept_edge"]-x["accept_edge"] for x,y in zip(first,observed[1:1025])]
        if any(ii != x["latency"]+1 for ii,x in zip(intervals,first)):
            raise ValueError("Minimum protocol initiation interval differs from the waveform")
        save(folder/"waveforms.json",{"transactions":observed,"cancelled_before_response":canceled,"back_to_back_intervals":intervals})
        record.update(status="passed",waveforms=ref(folder/"waveforms.json"),measured_requests=1024,reset_offsets=canceled,
                      latency_range=[min(x["latency"] for x in first),max(x["latency"] for x in first)],
                      initiation_interval_range=[min(intervals),max(intervals)],mean_latency_cycles=statistics.mean(x["latency"] for x in first),
                      mean_interval_cycles=statistics.mean(intervals),total_service_cycles=sum(intervals))
    save(folder/"result.json",record)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("maps","screen","protocol","out"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    out=a.out.resolve()
    maps=a.maps.resolve()/"result.json"
    screen=a.screen.resolve()/"result.json"
    control=read(a.protocol)
    if control["status"]!="passed" or read(screen)["status"]!="passed_finite_source_screen":
        raise ValueError("Missing functional inputs")
    vectors=checked(read(screen)["vectors"])
    out.mkdir(parents=True,exist_ok=False)
    result={"maps":ref(maps),"screen":ref(screen),"protocol":ref(a.protocol),"driver":ref(Path(__file__)),
            "template":ref(HERE/"workload.sv"),"vectors":ref(vectors),"cases":{}}
    lengths={n:v["longest_latency_edges"] for n,v in control["designs"].items()}
    for name in NAMES:
        for mode in ("source","mapped","mutated"):
            label=name+"-"+mode
            rec=run(out/label,name,read(maps)["designs"][name],mode,vectors,lengths)
            result["cases"][label]=ref(out/label/"result.json")
            save(out/"result.json",result)
            print(label,rec["status"],rec.get("mean_interval_cycles"),flush=True)
        source, physical=[read(checked(result["cases"][name+"-"+mode])) for mode in ("source","mapped")]
        if source["status"]==physical["status"]=="passed" and checked(source["waveforms"]).read_bytes()!=checked(physical["waveforms"]).read_bytes():
            raise ValueError("Observable source and mapped traces differ")
    result["status"]="passed" if all(read(checked(v))["status"]==("counterexample" if n.endswith("-mutated") else "passed")
                                      for n,v in result["cases"].items()) else "unresolved"
    save(out/"result.json",result)


if __name__=="__main__":
    main()
