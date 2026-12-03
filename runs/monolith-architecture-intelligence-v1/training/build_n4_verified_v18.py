#!/usr/bin/env python3
"""Re-admit only the N=4 comparison after checking the new end-to-end proofs."""

import argparse
import json
import math
import sys
from pathlib import Path

from build_verified_architecture_comparisons_v10 import preference
from validate_verified_architecture_comparisons_v1 import expected_front
from validate_verified_architecture_comparisons_v17 import leakage_components

RUN=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(RUN/"source-expansion/matrix-transition-equivalence"))
from close_contract import read, ref
from run import ROOT, checked, digest, save

PARENT=RUN/"dataset/verified-architecture-comparisons-v17"
PAIR="bgordeev_int8_matmul__sequential_vs_systolic__N4"
QUAL=RUN/"source-expansion/matrix-qualification-v3/result.json"
OBJECTIVES={"mapped_area_library_units":"mapped_area_library_units_after_buffer_repair",
            **{n:n for n in ("minimum_period_ns","mean_latency_ns","mean_initiation_interval_cycles","mean_sustained_operations_per_second")}}


def rows(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def line(row):
    return json.dumps(row,sort_keys=True,allow_nan=False)+"\n"


def counts(population):
    authentic=[r for r in population if r["provenance_tier"].startswith("A_")]
    comps=leakage_components(authentic)
    tasks=sorted({r["functional_task_group"] for r in authentic})
    families=sorted({f for r in authentic for f in r["source_family_identity"]})
    fronts=[expected_front(r["candidates"]) for r in authentic]
    return {"record_count":len(population),"authentic_pair_count":len(authentic),
            "authentic_source_families":families,"authentic_source_family_count":len(families),
            "authentic_functional_task_groups":tasks,"authentic_functional_task_group_count":len(tasks),
            "distinct_authentic_architectures":len({c["candidate_id"] for r in authentic for c in r["candidates"]}),
            "source_family_task_connected_component_count":len(comps),"leakage_components":comps,
            "fully_qualified_authentic_performance_pairs":len(authentic),
            "pareto_dominant_authentic_pairs":sum(len(f)==1 for f in fronts),
            "pareto_tradeoff_authentic_pairs":sum(len(f)==2 for f in fronts),
            "actually_assigned_holdout_components":0,
            "maximum_holdouts_if_one_component_each_reserved_for_train_and_validation":max(0,len(comps)-2),
            "target_independent_components":5,"training_ready":False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=RUN/"dataset/verified-architecture-comparisons-v18")
    a=p.parse_args();out=a.out.resolve()
    man=read(PARENT/"manifest.json")
    for k in ("records","quarantine","summary"):checked({"path":man[k+"_path"],"sha256":man[k+"_sha256"]})
    for n in ("quality-audit.json","quality-audit-v17.json"):assert read(PARENT/n)["status"]=="passed"
    q=read(QUAL);assert q["status"]=="qualified" and len(q["proofs"])==41
    for r in q["proofs"]+q["drivers"]+[q["contract"],q["parent_measurements"]]:checked(r)
    old=RUN/"dataset/verified-architecture-comparisons-v7/comparisons.jsonl"
    new=next(r for r in rows(old) if r["comparison_id"]==PAIR)
    new["pair_formal_equivalence"]={"status":"pass","receipt":ref(QUAL),
        "scope":"common exact dot product across ordered transactions after sampled reset; individual response cycles differ"}
    new["source_family_task_connected_component"]="source_family_task_component_3"
    new["training_exclusion_reason"]="Shares Bgordeev source with the running MAC; three independent components across v18."
    new["scope"]="Final repaired Nangate45 maps, clean operating periods, consecutive-transaction induction and arithmetic oracle"
    for cand in new["candidates"]:
        arch={"matmul_controller":"systolic","sequential_matmul":"sequential"}[cand["architecture_name"]]
        c=q["candidates"][arch];m=c["timing_metrics"]
        metrics={"mapped_area_library_units_after_buffer_repair":c["area_library_units"],
                 "minimum_period_ns":m["estimated_min_period_ns"],"operating_period_ns":m["operating_period_ns"],
                 "mean_latency_cycles":c["latency_cycles"],"mean_initiation_interval_cycles":c["initiation_interval_cycles"],
                 "mean_latency_ns":c["latency_ns"],"mean_sustained_operations_per_second":c["sustained_operations_per_second"]}
        for n,v in metrics.items(): assert math.isclose(v,cand["performance"][n],rel_tol=1e-10)
        cand["performance"].update(metrics)
        cand["outcome_artifact"]=ref(QUAL)
        cand["verification"]["source_to_mapped"]={"status":"pass","receipt":ref(QUAL),"proof_method":"induction over certified final-map transitions"}
        cand["verification"]["functional_simulation"]={"status":"passed","receipt":c["original_finite_mapped_oracle"]}
        cand["verification"]["initiation_interval_measurement"]=c["measured_intervals"]
        cand["verification"]["concrete_mutation"]=c["concrete_netlist_mutation"]
        cand["timing"]["timing_receipt"]=c["timing_receipt"]
        cand["area_report"]=c["area_report"];cand["mapped_netlist"]=c["final_map"]
        old_t=read(checked(c["timing_receipt"]))
        assert old_t["measurement_status"]=="measured" and not any(c["electrical_violations"].values())
        assert checked(c["graph"])==checked(cand["graph_reference"])
        cand["evaluation_runtime_seconds"]={"opensta_replay":old_t["elapsed_seconds"],
             "original_stage_breakdown":read(checked(q["parent_measurements"]))["candidates"][arch]["evaluation_runtime_seconds"]}
    new["objective_preferences"]={k:preference(new["candidates"],v,"higher_is_better" if "operations_per_second" in v else "lower_is_better") for k,v in OBJECTIVES.items()}
    new["pareto_front_area_period_latency_throughput"]=expected_front(new["candidates"])
    parent_rows=rows(PARENT/"comparisons.jsonl")
    assert PAIR not in [r["comparison_id"] for r in parent_rows]
    population=parent_rows+[new];stats=counts(population)
    assert stats["authentic_pair_count"]==9 and stats["source_family_task_connected_component_count"]==3
    quarantined=(PARENT/"quarantined-comparisons.jsonl").read_text().splitlines(keepends=True)
    keep=[l for l in quarantined if json.loads(l)["comparison_id"]!=PAIR]
    assert len(keep)+1==len(quarantined)
    summary=read(PARENT/"summary.json");summary.update(stats)
    comp={k:list(v) for k,v in summary["source_family_task_connected_components"].items()}
    comp[new["source_family_task_connected_component"]].append(PAIR)
    comp={k:sorted(v) for k,v in comp.items()};assert sorted(comp.values())==stats["leakage_components"]
    summary.update(dataset_id=out.name,status="complete_with_N4_transaction_proof",addition={"qualification":ref(QUAL)},
       source_family_task_connected_components=comp,quarantined_authentic_pair_count=len(keep),
       qualification_note="The N=4 pair now has response-covering and consecutive-transaction proofs.",
       training_readiness_reason="Nine authentic pairs form three independent hardware-family/task components. The exploratory target is five.",
       reproduction_command="./.venv/bin/python "+str(Path(__file__).resolve().relative_to(ROOT)))
    out.mkdir(parents=True,exist_ok=False)
    (out/"comparisons.jsonl").write_bytes((PARENT/"comparisons.jsonl").read_bytes()+line(new).encode())
    (out/"quarantined-comparisons.jsonl").write_text("".join(keep));save(out/"summary.json",summary)
    m={"schema_version":man["schema_version"],"dataset_id":out.name,"record_count":len(population),
       "parent_artifacts":[ref(PARENT/n) for n in ("manifest.json","summary.json","comparisons.jsonl","quarantined-comparisons.jsonl","quality-audit.json","quality-audit-v17.json")]+[ref(old)],
       "new_qualification":ref(QUAL),"builder_path":ref(Path(__file__))["path"],"builder_sha256":digest(Path(__file__))}
    for k,n in (("records","comparisons.jsonl"),("quarantine","quarantined-comparisons.jsonl"),("summary","summary.json")):
        f=ref(out/n);m[k+"_path"]=f["path"];m[k+"_sha256"]=f["sha256"]
    save(out/"manifest.json",m)
    print(stats["authentic_pair_count"],len(comp),stats["pareto_tradeoff_authentic_pairs"])


if __name__=="__main__":
    main()
