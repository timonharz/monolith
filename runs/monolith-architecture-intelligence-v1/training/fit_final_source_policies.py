"""Freeze small development-trained readouts before any reserved-family PPA exists."""
import argparse
import os
import time
from pathlib import Path
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"]="0"
import torch
from build_n4_verified_v18 import read,ref,save
from run_source_aware_ranking_v2 import ARMS,SEEDS,embeddings,fit_head
from source_outcome_development import load,HERE,RUN
from runtime_device import resolve_training_device


def main(out):
    dev=resolve_training_device("mps")
    study=HERE/"source-aware-ranking-mps-v2/result.json"
    if read(study)["status"]!="completed_bounded_development_study":raise ValueError("Development comparison incomplete")
    source=RUN/"search/sha3-theta-source-v1/result.json"
    if read(source)["status"]!="complete_source_only" or read(source)["candidate_physical_evaluations"]:
        raise ValueError("Prospective source preparation is not clean")
    manifest,index,views,old_views,raw,programs=load()
    groups=sorted({e["component"] for e in manifest["examples"]})
    manifest["folds"]=[{"test_group":"all_development","train_groups":groups,"validation_group":None,
                        "test":[],"train":[e["id"] for e in manifest["examples"]],"validation":[]}]
    manifest["scope"]="Final development fit only; independent SHA3 PPA is excluded and unobserved."
    out.mkdir(parents=True,exist_ok=False);save(out/"manifest.json",manifest)
    started=time.perf_counter()
    features,heuristics,evidence,timings=embeddings(out,manifest,index,views,old_views,raw,programs,dev)
    heads={}
    for arm in ARMS:
        heads[arm]={}
        for seed in SEEDS:
            data,predictions,losses,seconds=fit_head(manifest["examples"],manifest["examples"],features["all_development"][arm],seed,dev)
            target=out/f"{arm}-{seed}.pt"
            torch.save({**data,"arm":arm,"manifest":ref(out/"manifest.json"),"encoder":evidence["all_development"]},target)
            heads[arm][str(seed)]={"checkpoint":ref(target),"loss":losses,"training_seconds":seconds,"optimizer_updates":32}
        print("final frozen readout",arm,flush=True)
    save(out/"result.json",{"status":"frozen_without_heldout_ppa","driver":ref(Path(__file__)),
        "development_study":ref(study),"source_menu":ref(source),"protocol":ref(RUN/"source-expansion/sha3-theta-search/search-protocol.md"),
        "manifest":ref(out/"manifest.json"),"features":ref(out/"features.pt"),"encoders":evidence,"heads":heads,
        "selected_seed":11,"device":str(dev),"fallback":os.environ["PYTORCH_ENABLE_MPS_FALLBACK"],
        "encoder_optimizer_updates":0,"new_hardware_outcomes":0,"heldout_performance_values_read":0,
        "elapsed_seconds":time.perf_counter()-started})
    print("Final policies frozen without reserved-family PPA",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True);a=p.parse_args();main(a.out.resolve())
