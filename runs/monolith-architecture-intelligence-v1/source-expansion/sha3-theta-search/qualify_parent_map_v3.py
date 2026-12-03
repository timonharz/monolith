"""Finish the common-parent qualification after a debug-metadata parser repair; reuse its exact map."""
import argparse
import time
from pathlib import Path
from prepare_sources import checked,read,ref,save,RUN
from measure_v4 import TOP,LIB,stat,prove,simulate


def main(previous,out):
    original=read(previous)
    if original["mask"]!=0 or original["status"]!="unqualified" or original["error"]!="Unsupported primitive in transition proof: $scopeinfo":
        raise ValueError("This recovery is restricted to the recorded parent metadata-adapter failure")
    net=checked(original["final_netlist"]);timing=read(checked(original["timing"]))
    if timing["measurement_status"]!="measured" or timing["verification"]["specification"]["mapped_verilog_sha256"]!=ref(net)["sha256"]:
        raise ValueError("The original exact map has no qualified timing")
    if timing["verification"]["specification"]["liberty_sha256"]!=ref(LIB)["sha256"]:raise ValueError("Technology changed")
    data=timing["verification"]["timing_data"]
    if any(int(data[k+"_violation_count"]) for k in ["max_slew","max_capacitance","max_fanout"]) or data["clock_check_violations"]:
        raise ValueError("Original timing violated an electrical constraint")
    if min(timing["metrics"]["verified_setup_slack_ns"],timing["metrics"]["verified_hold_slack_ns"])<0:raise ValueError("Original timing has negative slack")
    out.mkdir(parents=True,exist_ok=False);start=time.perf_counter()
    result={k:v for k,v in original.items() if k not in ["error","traceback","gate_proofs","runtime_seconds"]}
    result.update(status="qualifying_exact_existing_map",driver=ref(Path(__file__)),prior_attempt=ref(previous),new_synthesis_calls=0,new_timing_calls=0)
    cases={}
    for mut in [None,"valid","data"]:
        tag=mut or "original";receipt=prove(out/("gate-"+tag),[net],original["original_round"],physical=True,mutation=mut)
        cases[tag]={"status":receipt["status"],"receipt":ref(out/("gate-"+tag)/"result.json")}
        if receipt["status"]!=("counterexample" if mut else "proved"):raise ValueError("Final gate qualification failed")
    result["prior_mapped_simulation_timeout"]=ref(RUN/"search/sha3-theta-matched-v1/parent-qualified-v2/simulation-mapped/result.json")
    result["extended_mapped_simulation_timeout"]=ref(RUN/"search/sha3-theta-matched-v1/parent-mapped-simulation-retry-v1/result.json")
    result["gate_proofs"]=cases
    vector_manifest=RUN/"search/sha3-theta-vectors-v1/result.json";vectors=read(vector_manifest);vector_file=checked(vectors["vectors"])
    if vectors["status"]!="oracle_crosschecked":raise ValueError("Independent software oracle failed")
    files=[checked(original["source"]["rtl"]),checked(original["source"]["wrapper"])]
    result["simulation"]={"vectors":ref(vector_manifest)}
    for side in ["source","mapped","mutant"]:
        physical=checked(read(checked(cases["original"]["receipt"]))["binary"]) if side!="source" else None
        simulate(out/("simulation-"+side),files,vector_file,physical_binary=physical,mutant=side=="mutant")
        result["simulation"][side]=ref(out/("simulation-"+side)/"result.json")
    area=stat(net,TOP,out/"area");a=read(checked(area));result["area_receipt"]=area
    if a["flip_flops"]!=1601:raise ValueError("Physical register coverage changed")
    period=timing["metrics"]["operating_period_ns"]
    result["metrics"]={"area":a["area"],"cells":a["cells"],"flip_flops":a["flip_flops"],"operating_period_ns":period,
        "estimated_min_period_ns":timing["metrics"]["estimated_min_period_ns"],"latency_cycles":1,"initiation_interval_cycles":1,
        "latency_ns":period,"rounds_per_second":1e9/period,"setup_slack_ns":timing["metrics"]["verified_setup_slack_ns"],
        "hold_slack_ns":timing["metrics"]["verified_hold_slack_ns"],"power_watts":None}
    result.update(status="qualified",functional_pass=True,timing_qualified=True,runtime_seconds=original["runtime_seconds"]+time.perf_counter()-start)
    save(out/"result.json",result);print("Common parent qualified",result["metrics"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--previous",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();main(a.previous.resolve(),a.out.resolve())
