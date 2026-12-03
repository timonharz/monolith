#!/usr/bin/env python3
"""Device and feature preflight for verified pair ranking. No optimizer is constructed."""
import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import time
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"]="0"
import torch
from verified_pair_loader import OPERATOR_GROUPS, ROOT, load
from graph_transformer import GraphTransformerConfig, HierarchicalGraphTransformer
from pairwise_architecture_ranker import OBJECTIVES, PairwiseArchitectureRanker
from train_graph_transformer import _encode_record, _collate
from runtime_device import resolve_training_device
from close_contract import read, ref
from run import digest, save

HERE=Path(__file__).resolve().parent
SEED=20261202
FEATURES=("clock_period_ns","input_delay_ns","input_min_delay_ns","output_delay_ns","output_min_delay_ns",
          "input_slew_ns","clock_slew_ns","output_load_ff","setup_uncertainty_ns","hold_uncertainty_ns")


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if not torch.backends.mps.is_available() or platform.machine()!="arm64":raise RuntimeError("Native Apple Silicon MPS unavailable; no CPU fallback")
    device=resolve_training_device("mps")
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    data=HERE.parent/"dataset/verified-architecture-comparisons-v19"
    gs,ps,stat=load(data);summary=read(data/"summary.json")
    assert not summary["training_ready"] and stat["source_family_task_connected_component_count"]<5
    torch.manual_seed(SEED)
    path=HERE/"source-architecture-conditioned-pilot/checkpoint.pt"
    dec=HERE/"typed-edit-decoder-pilot/checkpoint.pt";typed=read(HERE/"typed-edit-decoder-pilot/summary.json")
    init_hash=(digest(path),digest(dec))
    checkpoint=torch.load(path,map_location="cpu",weights_only=False)
    model=HierarchicalGraphTransformer(GraphTransformerConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model_state"],strict=True);model.eval().requires_grad_(False)
    tasks=sorted({p["task"] for p in ps})
    form={"structural_features":list(OPERATOR_GROUPS),"constraints":list(FEATURES),"tasks":tasks,
          "technology":"Nangate45 typical","objectives":list(OBJECTIVES),"labels":"+1 left, -1 right, 0 tie"}
    save(out/"pair-examples.json",{"feature_schema":form,"pairs":ps,
            "graphs":{k:{"normalized_graph_id":v["record_id"],"source_operator_counts":v["source_operator_counts"],
                   "node_count":len(v["nodes"]),"group_count":len(v["groups"])} for k,v in gs.items()}})
    tensors={};hashes={}
    for k,g in gs.items():
        enc=_collate([_encode_record(g,checkpoint["metadata"])],checkpoint["metadata"])
        tensors[k]={n:t for n,t in enc.items() if n not in {"target_kind","target_features","mask_targets","target_feature_mask"}}
        h=hashlib.sha256()
        for n,t in sorted(tensors[k].items()):h.update(n.encode());h.update(str(tuple(t.shape)).encode());h.update(t.numpy().tobytes())
        hashes[k]=h.hexdigest()
    contexts=[]
    for pair in ps:
        policy=pair["timing_policy"]
        contexts.append([float(pair["task"]==t) for t in tasks]+[math.log1p(policy[n]) for n in FEATURES]+[1.0])
    structural={k:torch.tensor([math.log1p(g["source_operator_counts"][f]) for f in OPERATOR_GROUPS]) for k,g in gs.items()}
    def forward_on(dev):
        model.to(dev)
        transferred={k:{n:v.to(dev) for n,v in inputs.items()} for k,inputs in tensors.items()}
        def sync():
            if dev.type=="mps":torch.mps.synchronize()
        def batch():
            return {k:model(inputs)["graph_embedding"][0] for k,inputs in transferred.items()}
        with torch.inference_mode():
            batch();sync();times=[]
            for _ in range(3):
                start=time.perf_counter();vectors=batch();sync();times.append(time.perf_counter()-start)
            host={k:v.detach().cpu() for k,v in vectors.items()}
        return host,times
    cpu,cput=forward_on(torch.device("cpu"));gpu,gput=forward_on(device)
    error=max((cpu[k]-gpu[k]).abs().max().item() for k in gs);assert error<2e-3
    h=PairwiseArchitectureRanker(next(iter(gpu.values())).numel()+len(OPERATOR_GROUPS),len(contexts[0]),hidden_dim=64).to(device)
    h.eval().requires_grad_(False);raw=torch.tensor(contexts,dtype=torch.float32,device=device)
    cats={k:torch.cat((gpu[k],structural[k])) for k in gs}
    left=torch.stack([cats[p["candidates"][0]] for p in ps]).to(device)
    right=torch.stack([cats[p["candidates"][1]] for p in ps]).to(device)
    with torch.inference_mode():
        forward=h(left,right,raw);reverse=h(right,left,raw)
        assert forward.device.type=="mps" and forward.shape==(len(ps),len(OBJECTIVES)) and torch.isfinite(forward).all()
        mismatch=(forward+reverse).abs().max().item();assert mismatch<=1e-6
    assert init_hash==(digest(path),digest(dec))
    collision=[p["id"] for p in ps if hashes[p["candidates"][0]]==hashes[p["candidates"][1]]]
    same=[p["id"] for p in ps if torch.equal(cats[p["candidates"][0]],cats[p["candidates"][1]])]
    trade=sum(1 in p["signed_objective_preferences"] and -1 in p["signed_objective_preferences"] for p in ps)
    assert trade==stat["pareto_tradeoff_authentic_pairs"] and not same
    modelparams=typed["model"] if "model" in typed else next(v for v in typed.values() if isinstance(v,dict) and "combined_parameters" in v)
    report={"status":"native_mps_forward_passed_training_gate_closed","device":{"type":device.type,"machine":platform.machine(),
        "torch":str(torch.__version__),"built":torch.backends.mps.is_built(),"available":torch.backends.mps.is_available(),
        "mps_fallback_environment":os.environ["PYTORCH_ENABLE_MPS_FALLBACK"]},"data":ref(data/"manifest.json"),
        "pairs":len(ps),"graphs":len(gs),"encoder_parameters":sum(t.numel() for t in model.parameters()),
        "baseline_encoder_and_typed_decoder_parameters":modelparams["combined_parameters"],
        "unchanged_checkpoints":[ref(path),ref(dec)],"seed":SEED,"gate":stat,"objective_tradeoffs":trade,
        "pair_feature_examples":ref(out/"pair-examples.json"),"driver":ref(Path(__file__)),"loader":ref(HERE/"verified_pair_loader.py"),
        "identical_baseline_input_pairs":collision,"indistinguishable_pairs_after_source_counts":same,
        "cpu_forward_seconds":cput,"mps_forward_seconds":gput,"cpu_over_mps_median":statistics.median(cput)/statistics.median(gput),
        "benchmark_scope":"one warmed forward-only pass over every candidate graph; data transfers and input preparation excluded",
        "max_cpu_mps_embedding_abs_error":error,"max_swap_antisymmetry_error":mismatch,"output_shape":list(forward.shape),
        "training_started":False,"optimizer_updates":0,"new_checkpoints":0,"heldout_performance_estimated":False}
    save(out/"result.json",report)
    print(report["status"],len(ps),len(gs),trade,report["cpu_over_mps_median"],collision,flush=True)


if __name__=="__main__":
    main()
