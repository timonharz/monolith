"""Explicit development admission for previously verified outcomes; old flags stay unchanged."""
import copy
import math
import sys
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent;RUN=HERE.parent
sys.path.insert(0,str(RUN/"source-expansion/uart-source-comparison"))
from gnn_transfer import original_graph
from build_n4_verified_v18 import checked,read,ref,rows
from transformer_prior_search import _universal_candidate
from verified_pair_loader import operator_counts,OPERATOR_GROUPS

PARENTS={"uart":"zipcpu_wbuart32__lite_8n1_div8","crc":"alexforencich_verilog_lfsr__crc32_reduction",
         "aes":"secworks_aes__aes128_encipher_rom"}


def load():
    index_path=RUN/"dataset/verified-circuit-inputs-v5/index.json"
    index=read(index_path);gates={}
    for name,p in {"native_preflight":HERE/"circuit-mps-preflight-v8/result.json",
        "source_semantics":RUN/"regression/source-semantic-fidelity-v1/result.json",
        "final_model":RUN/"regression/final-source-model-v1/result.json"}.items():
        if read(p)["status"]!="passed":
            raise ValueError(f"Closed learning gate: {name}")
        gates[name]=ref(p)
    reserved=RUN/"source-expansion/heldout-freecores-sha3-reservation-v1/reservation.json"
    if read(reserved)["status"]!="reserved_source_only" or read(reserved)["hardware_measurements"]:
        raise ValueError("An independent source family was not reserved before training")
    authentic=RUN/"dataset/verified-architecture-comparisons-v22/comparisons.jsonl"
    generated=RUN/"dataset/verified-generated-search-outcomes-v2/outcomes.jsonl"
    observations={};examples=[];old={};programs={}
    for pair in rows(authentic):
        if not pair.get("training_eligible"):
            continue
        for c in pair["candidates"]:
            key=c["candidate_id"];p=c["performance"]
            observations[key]={"area":p["mapped_area_library_units_after_buffer_repair"],"period":p["operating_period_ns"],
                "latency_cycles":p["mean_latency_cycles"],"initiation_interval_cycles":p["mean_initiation_interval_cycles"],
                "throughput":p["mean_sustained_operations_per_second"],"receipt":c["outcome_artifact"]}
            old[key]=original_graph(c)[0]
        parent,candidate=[c["candidate_id"] for c in pair["candidates"]]
        examples.append({"id":"authentic-"+pair["comparison_id"],"parent":parent,"candidate":candidate,
                         "component":pair["study_group"],"task":pair["functional_task_group"],"tier":"authentic_source"})
    for row in rows(generated):
        if row["training_eligible"] or not row["verification_passed"] or not row["operating_point_qualified"]:
            raise ValueError("Generated development admission lost its verification boundary")
        key="edit-"+row["id"];p=row["metrics"]
        throughput=next(v for k,v in p.items() if k.endswith("_per_second"))
        observations[key]={"area":p["area"],"period":p["operating_period_ns"],"latency_cycles":p["latency_cycles"],
                           "initiation_interval_cycles":p["initiation_interval_cycles"],"throughput":throughput,"receipt":row["physical_receipt"]}
        old[key]=read(checked(row["graph"]));programs[key]=row["program"]
        examples.append({"id":key,"parent":PARENTS[row["menu"]],"candidate":key,"component":row["split_group"],
                         "task":row["task"],"tier":"generated_verified_development"})
    for ex in examples:
        p,c=observations[ex["parent"]],observations[ex["candidate"]]
        if min(p["area"],p["period"],c["area"],c["period"])<=0:
            raise ValueError("Invalid qualified measurements")
        ex["target"]=[math.log(c["area"]/p["area"]),math.log(c["period"]/p["period"])]
        ex["constraints"]=[math.log(p["area"]),math.log(p["period"])]
        ex["timing_feasible"]=c["period"]<=p["period"]
        if index["graphs"][ex["parent"]]["component"]!=ex["component"]:
            raise ValueError("A descendant crossed its parent provenance component")
    if len(examples)!=76 or len(observations)!=89 or set(observations)!=set(index["graphs"]):
        raise ValueError("Development corpus is incomplete")
    folds=read(RUN/"dataset/verified-architecture-comparisons-v22/splits.json")["folds"]
    views={k:read(checked(v["graph"])) for k,v in index["graphs"].items()}
    old_views={k:_universal_candidate(v,k) for k,v in old.items()}
    for v in old_views.values():
        v["condition"]={"values":{}}
    for key,v in views.items():
        if v["measurement_labels"] or v["condition"]["values"]:
            raise ValueError("A measured outcome entered source-only graph features")
    manifest={"status":"qualified_development_only","examples":examples,"observations":observations,
        "original_data":[ref(authentic),ref(generated)],"index":ref(index_path),"validation_gates":gates,
        "independent_reservation":ref(reserved),"protocol":ref(HERE/"source-aware-ranking-protocol-v1.md"),
        "folds":folds,"original_eligibility_flags_modified":False,"independent_family_increment":0,
        "aes_is_development_data":True,"scope":"76 relative outcomes, 89 measured architectures, four conservative provenance components"}
    return manifest,index,views,old_views,old,programs
