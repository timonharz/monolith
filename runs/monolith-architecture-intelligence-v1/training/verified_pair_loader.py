"""Load authentic same-spec pairs, structural graphs, context and objective-wise labels."""

from collections import Counter
import math
import sys
from pathlib import Path

from build_n4_verified_v18 import ROOT, counts, rows
from close_contract import read, ref
from run import checked
from graph_ir import normalize_record
from pairwise_architecture_ranker import OBJECTIVES
from validate_verified_architecture_comparisons_v1 import canonical_sha, expected_front
sys.path.insert(0,str(ROOT))
from monolith.architecture_extraction import extract_observed_architecture
from monolith.architecture_graph import validate_architecture

OPERATOR_GROUPS=("all_operators","$xor","$reduce_xor","$mux","$mul","$add","clocked_cells")


def operator_counts(modules,top):
    cache={}
    def subtree(name):
        if name in cache:return cache[name]
        counts=Counter()
        for cell in modules[name]["cells"].values():
            typ=cell["type"]
            if typ in modules:counts.update(subtree(typ))
            elif typ!="$scopeinfo":
                counts["all_operators"]+=1;counts[typ]+=1
                if "dff" in typ.lower():counts["clocked_cells"]+=1
        cache[name]=counts
        return counts
    counts=subtree(top)
    return {k:counts[k] for k in OPERATOR_GROUPS}


def graph(candidate,families):
    g=candidate["graph_reference"]
    if g["kind"]!="yosys_hierarchical_graph":raise ValueError(f"Unqualified graph type {g['kind']}")
    path=checked(g);ir=read(path)
    if "top_modules" in ir:
        entry=read(checked(ir["provenance"]["elaboration"]))
        path=Path(entry["hierarchical_json"])
        if ref(path)["sha256"]!=entry["output_sha256"]["hierarchy.json"]:raise ValueError("Unpinned hierarchy")
        ir=read(path)
    modules=ir["modules"]
    roots=[n for n,m in modules.items() if int(str(m["attributes"].get("top","0")),2)]
    if not roots:
        children={c["type"] for m in modules.values() for c in m.get("cells",{}).values()}
        roots=[n for n in modules if n not in children]
    if len(roots)!=1:raise ValueError(f"Ambiguous top in {path}: {roots}")
    pins=candidate["rtl_source_hashes"]+[candidate["transparent_parameter_wrapper"]] if "transparent_parameter_wrapper" in candidate else candidate["rtl_source_hashes"]
    desc={"design_id":candidate["candidate_id"],"family":candidate["source_family"],
          "top":roots[0],"hierarchical_json":str(path),"source_repository":candidate["repository"],
          "source_commit":candidate["source_commit"],"license_spdx":candidate["license_spdx"],"authentic_source":True,
          "augmentation":False,"training_eligible":False,"source_files":[{"path":str(checked(f)),"sha256":f["sha256"]} for f in pins]}
    raw=extract_observed_architecture(desc)
    if not validate_architecture(raw)["valid"]:raise ValueError(f"Invalid source hierarchy {path}")
    # The legacy normalizer requires a split to encode a graph. No split is
    # allocated for this loader; admission comes exclusively from the pair.
    rec=normalize_record(raw,str(path.relative_to(ROOT)),split_override="validation",admitted_source_families=families)
    rec["split"]="deferred_family_holdout";rec["admission"]["training_eligible"]=False
    rec["source_operator_counts"]=operator_counts(modules,roots[0])
    if rec["measurement_labels"] or rec["condition"]["values"]:raise ValueError("Outcome entered graph features")
    return rec


def load(dataset):
    summary=read(dataset/"summary.json");manifest=read(dataset/"manifest.json")
    for k in ("records","summary","quarantine"):checked({"path":manifest[k+"_path"],"sha256":manifest[k+"_sha256"]})
    if read(dataset/"quality-audit.json")["status"]!="passed":raise ValueError("Generic audit failed")
    all_rows=rows(dataset/"comparisons.jsonl")
    stat=counts(all_rows)
    if any(summary[k]!=stat[k] for k in ("authentic_pair_count","leakage_components","authentic_functional_task_groups","authentic_source_families")):
        raise ValueError("Independent split or population count disagrees")
    families=frozenset(stat["authentic_source_families"])
    graphs={};pairs=[]
    components={r:i for i,rs in enumerate(stat["leakage_components"]) for r in rs}
    for row in all_rows:
        if not row["provenance_tier"].startswith("A_"):continue
        if not row["label_eligible"] or len(row["candidates"])!=2:raise ValueError("Unqualified comparison")
        if canonical_sha(row["functional_contract"]["definition"])!=row["functional_contract"]["sha256"]:raise ValueError("Spec changed")
        cs=row["candidates"]
        if expected_front(cs)!=row["pareto_front_area_period_latency_throughput"]:raise ValueError("Pareto mismatch")
        ids=[c["candidate_id"] for c in cs]
        for id_,c in zip(ids,cs,strict=True):
            if id_ not in graphs:graphs[id_]=graph(c,families)
        if cs[0]["timing"]["timing_policy_sha256"]!=cs[1]["timing"]["timing_policy_sha256"]:raise ValueError("Timing cohorts differ")
        # Older records omit the reference period from their shared policy
        # dictionary. Read the actual reference STA inputs from both receipts.
        policies=[read(checked(c["timing"]["timing_receipt"]))["constraints"] for c in cs]
        if policies[0]!=policies[1] or any(p["clock_period_ns"]!=c["timing"]["reference_clock_period_ns"]
                                           for p,c in zip(policies,cs,strict=True)):
            raise ValueError("Reference STA constraints disagree across the pair")
        targets={n:[c["performance"][n] for c in cs] for n in OBJECTIVES}
        preference=[]
        for n,(a,b) in targets.items():
            preference.append(0 if math.isclose(a,b,abs_tol=1e-12,rel_tol=0) else
                              1 if ((a>b) if n=="mean_sustained_operations_per_second" else (a<b)) else -1)
        pairs.append({"id":row["comparison_id"],"candidates":ids,"component":components[row["comparison_id"]],
            "task":row["functional_task_group"],"specification":row["functional_contract"],"library":row["technology"],
            "timing_policy":policies[0],"targets":targets,"signed_objective_preferences":preference,
            "nondominated_candidates":expected_front(cs),"training_eligible":False})
    return graphs,pairs,stat
