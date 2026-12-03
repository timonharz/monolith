"""Build complete source-primitive model views for the audited authentic and generated outcome corpora."""
import argparse
import json
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
RUN=HERE.parent
sys.path.insert(0,str(RUN/"source-expansion/uart-source-comparison"))
from circuit_semantics_v4 import extract
from gnn_transfer import original_graph
from build_n4_verified_v18 import checked,read,ref,rows,save
from validate_verified_v22 import audit


def build(out):
    authentic=RUN/"dataset/verified-architecture-comparisons-v22"
    generated=RUN/"dataset/verified-generated-search-outcomes-v2"
    if audit(authentic)!=read(authentic/"quality-audit.json"):
        raise ValueError("Authentic evidence changed")
    release=RUN/"regression/secworks-search-release-v1/result.json"
    if read(release)["status"]!="passed" or read(release)["dataset"]!=ref(generated/"summary.json"):
        raise ValueError("Generated evidence has no checked release")
    out.mkdir(parents=True,exist_ok=False)
    graph_dir=out/"graphs"
    graph_dir.mkdir()
    candidates={}
    for pair in rows(authentic/"comparisons.jsonl"):
        if not pair["training_eligible"]:
            continue
        for c in pair["candidates"]:
            if c["candidate_id"] in candidates:
                raise ValueError("Duplicate authentic observation")
            raw,_=original_graph(c)
            candidates[c["candidate_id"]]={"raw":raw,"component":pair["study_group"],"task":pair["functional_task_group"],
                "provenance_tier":"authentic_source","source_family":c["source_family"],
                "outcome":c["outcome_artifact"],"source_record":ref(authentic/"comparisons.jsonl")}
    for row in rows(generated/"outcomes.jsonl"):
        if row["training_eligible"] or not row["verification_passed"] or not row["operating_point_qualified"]:
            raise ValueError("Invalid generated outcome")
        key="edit-"+row["id"]
        if key in candidates:
            raise ValueError("Duplicate generated observation")
        candidates[key]={"raw":read(checked(row["graph"])),"component":row["split_group"],"task":row["task"],
            "provenance_tier":row["provenance_tier"],"source_family":row["source_family"],
            "outcome":row["physical_receipt"],"source_record":ref(generated/"outcomes.jsonl")}
    index={}
    for key,entry in candidates.items():
        old=entry.pop("raw")
        provenance=old["provenance"]
        path=Path(provenance["hierarchical_json"])
        if ref(path)["sha256"]!=provenance["hierarchical_json_sha256"]:
            raise ValueError("Stale hierarchical source")
        for source in provenance["source_files"]:
            checked(source)
        obj=extract(read(path),old["source_top"],key,provenance)
        target=graph_dir/(key+".json")
        save(target,obj)
        index[key]={**entry,"source_hierarchy":ref(path),"graph":ref(target),"nodes":len(obj["nodes"]),
            "edges":len(obj["edges"]),"groups":len(obj["groups"]),"coverage":obj["coverage"]}
        if len(index)%20==0:
            print("source graphs",len(index),flush=True)
    if len(index)!=89:
        raise ValueError("Incomplete outcome corpus")
    save(out/"index.json",{"status":"complete_source_inputs","driver":ref(Path(__file__)),"extractor":ref(HERE/"circuit_semantics_v4.py"),
        "protocol":ref(HERE/"circuit-semantics-protocol-v2.md"),"authentic_gate":ref(authentic/"quality-audit.json"),
        "generated_release":ref(release),"graphs":index,"performance_values_in_features":False,"optimizer_updates":0,
        "observations":len(index),"largest_graph_nodes":max(r["nodes"] for r in index.values())})
    print("complete",len(index),"largest",max(r["nodes"] for r in index.values()),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    build(p.parse_args().out.resolve())
