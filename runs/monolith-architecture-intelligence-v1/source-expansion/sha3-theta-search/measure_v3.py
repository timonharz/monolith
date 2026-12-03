"""Qualify a charged Keccak proposal using strict Nangate45 timing and full transition proofs."""
import argparse
import time
import traceback
from pathlib import Path
from prepare_sources import EDA,checked,execute,read,ref,save,RUN
from aes_models import LIB
from map_timing import stat
from prove_transition_v4 import prove
from simulate_v2 import simulate
from monolith.architecture_eda import synthesize_architecture
from monolith.architecture_timing import run_sequential_timing
from monolith.nangate45_capacitance_repair import repair_netlist

TOP="sha3_round_pipeline"


def characterize(net,out):
    t=run_sequential_timing(net,TOP,LIB,out,clock_port="clk",reset_port="rst",reset_inactive_value=0,
                            clock_period_ns=100,timeout=90,resume=False)
    if t["measurement_status"]=="measured":
        d=t["verification"]["timing_data"]
        if min(t["metrics"]["verified_setup_slack_ns"],t["metrics"]["verified_hold_slack_ns"])<0 or any(
            int(d[k+"_violation_count"]) for k in ("max_slew","max_capacitance","max_fanout")) or d["clock_check_violations"]:
            raise ValueError("An invalid timing result was marked measured")
    return t


def measure(mask,folder,seal_file,request_file):
    started=time.perf_counter();seal=read(seal_file);request=read(request_file)
    if seal["status"]!="sealed_before_physical_evaluation" or request["sealed_policies"]!=ref(seal_file) or request["mask"]!=mask:
        raise ValueError("A candidate cannot be evaluated before its charged request is sealed")
    source=read(checked(seal["source_menu"]));row=source["programs"][str(mask)]
    if read(checked(row["source_proof"]))["status"]!="proved":raise ValueError("No complete source equivalence proof")
    contract=RUN/"search/sha3-theta-source-contract-v1/result.json"
    if read(contract)["status"]!="passed":raise ValueError("No unbounded transaction contract")
    folder.mkdir(parents=True,exist_ok=False)
    result={"status":"running","driver":ref(Path(__file__)),"request":ref(request_file),"sealed_policies":ref(seal_file),
            "source":row,"source_contract":ref(contract),"mask":mask,"program":row["program"],"liberty":ref(LIB),"repairs":[],
            "original_round":source["original_source"],"scope":"Registered real Keccak round; throughput is rounds/s, not complete hashes/s."}
    try:
        files=[checked(row["rtl"]),checked(row["wrapper"])]
        syn=synthesize_architecture(files,TOP,folder/"synthesis",frontend="slang",liberty=LIB,tool_root=EDA.parent,
                                    driving_cell="BUF_X1",output_load_ff=5.0,timeout=180,resume=False)
        result["synthesis"]=ref(folder/"synthesis/result.json")
        if syn["status"]!="complete":raise RuntimeError("Synthesis did not complete")
        net=Path(syn["mapped_verilog"]);result["raw_netlist"]=ref(net)
        if result["raw_netlist"]["sha256"]!=syn["output_sha256"]["mapped.v"]:raise ValueError("Mapped output identity differs")
        timing=characterize(net,folder/"sta-raw");result["initial_timing"]=ref(folder/"sta-raw/result.json")
        save(folder/"progress.json",result)
        for i in range(1,5):
            if timing["measurement_status"]!="design_rule_violations":break
            repaired=folder/f"repair-{i}/final.v"
            repair_netlist(net,Path(timing["log_path"]),repaired,max_loads_per_buffer=3,declare_before_use=True)
            detail=read(repaired.with_suffix(".v.repair.json"))
            if detail["timing_constraints_modified"] or detail["input_netlist_sha256"]!=ref(net)["sha256"]:
                raise ValueError("Capacitance repair changed its input or constraints")
            # Every repaired map is proved against the actual upstream function,
            # rather than relying on a two-cycle zero-initialized repair miter.
            transition=prove(repaired.parent/"transition",[repaired],source["original_source"],physical=True)
            entry={"input":ref(net),"output":ref(repaired),"receipt":ref(repaired.with_suffix(".v.repair.json")),
                   "transition":ref(repaired.parent/"transition/result.json")}
            result["repairs"].append(entry)
            if transition["status"]!="proved":raise RuntimeError("Repaired transition equivalence unresolved")
            net=repaired;timing=characterize(net,folder/f"sta-repair-{i}");entry["timing"]=ref(Path(timing["run_dir"])/"result.json")
            save(folder/"progress.json",result)
        result["final_netlist"]=ref(net);result["timing"]=ref(Path(timing["run_dir"])/"result.json")
        if timing["measurement_status"]!="measured":raise RuntimeError("Strict timing qualification failed: "+timing["measurement_status"])
        cases={}
        for mutation in [None,"valid","data"]:
            name=mutation or "original"
            receipt=prove(folder/f"gate-{name}",[net],source["original_source"],physical=True,mutation=mutation)
            cases[name]={"status":receipt["status"],"receipt":ref(folder/f"gate-{name}/result.json")}
            result["gate_proofs"]=cases;save(folder/"progress.json",result)
            if receipt["status"]!=("counterexample" if mutation else "proved"):raise RuntimeError("Final gate transition or negative control failed")
        vector_manifest=RUN/"search/sha3-theta-vectors-v1/result.json"
        vectors=read(vector_manifest)
        if vectors["status"]!="oracle_crosschecked":raise ValueError("Software oracle was not independently checked")
        vector_file=checked(vectors["vectors"])
        result["simulation"]={"vectors":ref(vector_manifest)}
        for side in ["source","mapped","mutant"]:
            physical=checked(read(checked(cases["original"]["receipt"]))["binary"]) if side!="source" else None
            sim=simulate(folder/("simulation-"+side),files,vector_file,physical_binary=physical,mutant=side=="mutant")
            result["simulation"][side]=ref(folder/("simulation-"+side)/"result.json")
        area=stat(net,TOP,folder/"area");a=read(checked(area));result["area_receipt"]=area
        if a["flip_flops"]!=1601:raise ValueError("Unexpected physical output register count")
        period=timing["metrics"]["operating_period_ns"]
        result["metrics"]={"area":a["area"],"cells":a["cells"],"flip_flops":a["flip_flops"],"operating_period_ns":period,
            "estimated_min_period_ns":timing["metrics"]["estimated_min_period_ns"],"latency_cycles":1,"initiation_interval_cycles":1,
            "latency_ns":period,"rounds_per_second":1e9/period,"setup_slack_ns":timing["metrics"]["verified_setup_slack_ns"],
            "hold_slack_ns":timing["metrics"]["verified_hold_slack_ns"],"power_watts":None}
        result.update(status="qualified",functional_pass=True,timing_qualified=True)
    except Exception as exc:
        result.update(status="unqualified",functional_pass=False,timing_qualified=False,error=str(exc),traceback=traceback.format_exc())
    result["runtime_seconds"]=time.perf_counter()-started
    save(folder/"result.json",result)
    print("Keccak",mask,result["status"],result.get("metrics",result.get("error")),flush=True)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mask",type=int,required=True)
    for k in ["out","seal","request"]:p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();measure(a.mask,a.out.resolve(),a.seal.resolve(),a.request.resolve())
