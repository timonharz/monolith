"""Reconcile the AES search release against the independent replay and rebuilt dataset."""
import argparse
import hashlib
import json
from pathlib import Path

from prepare_menu import HERE, checked, read, ref, save
from qualify_dividers import require, verify_refs
from analyze_search import verify_ledger

RUN=HERE.parents[1]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    campaign=RUN/"search/secworks-mixcolumns-matched-v1/result.json"
    study=RUN/"search/secworks-mixcolumns-complete-menu-v1/result.json"
    repeat=RUN/"search/secworks-mixcolumns-confirmation-v1/result.json"
    dataset=RUN/"dataset/verified-generated-search-outcomes-v2"
    rebuild=RUN/"regression/secworks-edit-dataset-rebuild-v1"
    ca,st,rp=map(read,(campaign,study,repeat))
    inputs=read(checked(ca["inputs"]))
    seal=read(checked(inputs["seal"]))
    evidence,history=verify_ledger(ca,seal,inputs["period_target_ns"])
    require(len(evidence)==ca["physical_evaluations"]==15 and ca["charged_proposals"]==140,"Budget mismatch")
    require(st["status"]=="complete" and rp["status"]=="passed" and rp["study"]==ref(study),"Unconfirmed study")
    formal_count=mutation_count=sim_count=0
    for rec in evidence.values():
        require(rec["status"]=="qualified" and rec["legal"] and rec["correct"] and rec["qualified"],"Unqualified release case")
        verify_refs(rec)
        for side in ("source","mapped"):
            for name,ptr in rec[side+"_proofs"].items():
                obj=read(checked(ptr))
                formal_count+=sum(c["status"]=="proved" for c in obj["cases"].values())
                mutation_count+=sum(c["status"]=="counterexample" for c in obj["cases"].values())
            sim_count+=sum(read(checked(ptr))["status"]=="counterexample" for ptr in rec[side+"_simulations"].values())
    require((formal_count,mutation_count,sim_count)==(750,60,30),"Incomplete proof or negative-control count")
    for field in ("orders","prefixes","targets","fold","candidates"):
        first,other=seal[field],read(checked(inputs["seal_replay"]))[field]
        if field=="candidates":
            first={k:{f:v for f,v in d.items() if f!="graph"} for k,d in first.items()}
            other={k:{f:v for f,v in d.items() if f!="graph"} for k,d in other.items()}
        require(first==other,"Nonreproducible MPS outputs")
    for f in ("outcomes.jsonl","quarantine.json"):
        require((dataset/f).read_bytes()==(rebuild/f).read_bytes(),"Dataset rebuild differs")
    require(read(dataset/"summary.json")["records"]==63 and read(dataset/"quality-audit.json")["status"]=="passed","Dataset gate")
    for row in map(json.loads,(dataset/"outcomes.jsonl").read_text().splitlines()):
        verify_refs(row)
    cone=RUN/"training/secworks-source-cone-observability-v1/result.json"
    probe=read(cone)
    require([len(probe[k]) for k in ("model_input_groups","operator_groups","ordered_cone_groups")]==[1,5,16]
            and probe["matching_masks"]==probe["rename_controls"]==16,"Unreproduced representation observation")
    regression=RUN/"regression/secworks-search-regression-v1/result.json"
    test=read(regression)
    require(test["returncode"]==0 and test["summary"]=="175 passed, 9 subtests passed in 22.40s"
            and hashlib.sha256(Path(test["log"]).read_bytes()).hexdigest()==test["sha256"],"Regression evidence changed")
    sources=[ref(f) for f in sorted(HERE.glob("*.py"))]
    verify_refs(sources)
    save(a.out/"result.json",{"status":"passed","driver":ref(Path(__file__)),"campaign":ref(campaign),"study":ref(study),
        "physical_confirmation":ref(repeat),"dataset":ref(dataset/"summary.json"),"quality_audit":ref(dataset/"quality-audit.json"),
        "rebuilt_dataset":ref(rebuild/"summary.json"),"source_and_gate_obligations":formal_count,
        "formal_mutations":mutation_count,"simulation_mutations":sim_count,"mps_replay":inputs["seal_replay"],
        "graph_observability":ref(cone),"regression":ref(regression),"sources":sources,
        "report":ref(RUN/"research-report.md"),"reproduction":ref(HERE/"reproduce.md")})
    print("release passed, 750 obligations, 90 negative controls, 63 reproduced dataset rows",flush=True)
