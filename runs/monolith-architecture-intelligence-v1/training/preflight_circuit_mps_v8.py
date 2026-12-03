"""Verify that the source-circuit representation is visible to the existing encoder before any optimization."""
import argparse
import copy
import itertools
import os
import platform
import random
import statistics
import time
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"]="0"
import torch
from build_n4_verified_v18 import checked,read,ref,save
from circuit_semantics_v4 import extract
from runtime_device import resolve_training_device
from wire_graph_transformer_v8 import fit_metadata as _fit_metadata
from wire_graph_transformer_v8 import encode,transfer,checkpoint

HERE=Path(__file__).resolve().parent


def renamed(view):
    result=copy.deepcopy(view)
    random.Random(20261203).shuffle(result["nodes"])
    random.Random(31).shuffle(result["groups"])
    nodes={n["id"]:f"node_{i}" for i,n in enumerate(result["nodes"])}
    groups={g["id"]:f"group_{i}" for i,g in enumerate(result["groups"])}
    for n in result["nodes"]:
        n["id"]=nodes[n["id"]]
        n["parent"]=groups[n["parent"]]
    for g in result["groups"]:
        g["id"]=groups[g["id"]]
        g["parent"]=groups[g["parent"]] if g["parent"] else None
    result["hierarchy_edges"]=[[groups[a],groups[b]] for a,b in result["hierarchy_edges"]]
    for edge in result["edges"]:
        edge["src"],edge["dst"]=nodes[edge["src"]],nodes[edge["dst"]]
    random.Random(37).shuffle(result["edges"])
    return result


def execute(model,view,meta,dev):
    batch=encode([view],meta)
    model.to(dev)
    tensors={k:v.to(dev) for k,v in batch.items()}
    if dev.type=="mps":
        torch.mps.synchronize()
    start=time.perf_counter()
    with torch.inference_mode():
        vec=model(tensors)["graph_embedding"][0]
        if dev.type=="mps":
            torch.mps.synchronize()
        seconds=time.perf_counter()-start
        value=vec.detach().cpu().clone()
    del tensors,batch
    if dev.type=="mps":
        torch.mps.empty_cache()
    return value,seconds


def preflight(index_file,out):
    if platform.machine()!="arm64":
        raise RuntimeError("Run natively on Apple Silicon")
    dev=resolve_training_device("mps")
    index=read(index_file)
    if index["status"]!="complete_source_inputs":
        raise ValueError("Incomplete source corpus")
    out.mkdir(parents=True,exist_ok=False)
    views={}
    for key,entry in index["graphs"].items():
        obj=read(checked(entry["graph"]))
        raw=read(checked(entry["source_hierarchy"]))
        regenerated=extract(raw,obj["source_reference"]["top"],key,obj["provenance"])
        if obj!=regenerated or obj["measurement_labels"] or obj["condition"]["values"]:
            raise ValueError(f"Unbound or mislabeled circuit view {key}")
        views[key]=obj
    fold=next(f for f in read(HERE.parent/"dataset/verified-architecture-comparisons-v22/splits.json")["folds"] if f["test_group"]=="aes")
    train=[]
    for key,view in views.items():
        if index["graphs"][key]["component"] in fold["train_groups"]:
            row=copy.deepcopy(view)
            row["split"]="train"
            train.append(row)
    if any("secworks" in r["provenance"]["family"] for r in train):
        raise ValueError("AES entered the feature fit")
    metadata=_fit_metadata(train,20261203)
    frozen_path=HERE/"source-architecture-conditioned-pilot/checkpoint.pt"
    frozen=torch.load(frozen_path,map_location="cpu",weights_only=False)
    model,transfer_info=transfer(frozen,metadata)
    model.eval().requires_grad_(False)
    save(out/"metadata.json",metadata)
    result={"status":"running","driver":ref(Path(__file__)),"index":ref(index_file),
        "implementation":[ref(HERE/"circuit_graph.py"),ref(HERE/"wire_graph_transformer.py"),ref(HERE/"wire_graph_transformer_v2.py"),ref(HERE/"wire_graph_transformer_v3.py"),ref(HERE/"wire_graph_transformer_v4.py"),ref(HERE/"wire_graph_transformer_v5.py"),ref(HERE/"wire_graph_transformer_v6.py"),ref(HERE/"wire_graph_transformer_v7.py"),ref(HERE/"circuit_semantics.py"),ref(HERE/"circuit_semantics_v3.py"),ref(HERE/"circuit_semantics_v4.py"),ref(HERE/"typed_source_edits.py"),ref(HERE/"wire_graph_transformer_v8.py")],
        "original_checkpoint":ref(frozen_path),"transfer":transfer_info,"metadata":ref(out/"metadata.json"),
        "training_graphs":[r["record_id"] for r in train],"training_groups":fold["train_groups"],"optimizer_updates":0,
        "device":str(dev),"fallback":os.environ["PYTORCH_ENABLE_MPS_FALLBACK"],"regenerated_source_graphs":len(views)}
    selected=["secworks_aes__aes128_encipher_rom"]+[f"edit-aes-{i}" for i in range(1,16)]
    saved,comparisons={},{}
    for key in selected:
        cpu,seconds=execute(model,views[key],metadata,torch.device("cpu"))
        gpu,ms=execute(model,views[key],metadata,dev)
        err=(cpu-gpu).abs().max().item()
        if err>2e-5:
            raise ValueError("MPS numerical check failed")
        saved[key]=gpu
        comparisons[key]={"cpu_seconds":seconds,"mps_seconds":ms,"max_abs_error":err}
    relabel,rt=execute(model,renamed(views[selected[0]]),metadata,dev)
    rename_error=(saved[selected[0]]-relabel).abs().max().item()
    candidates={i:saved[f"edit-aes-{i}"] for i in range(1,16)}
    same_size=[(a,b,(candidates[a]-candidates[b]).abs().max().item()) for a,b in itertools.combinations(candidates,2)
               if a.bit_count()==b.bit_count()]
    minimum=min(v for _,_,v in same_size)
    # A geometric distinction must exceed the observed floating-point sensitivity
    # to a pure permutation, including on equal-size programs.
    result.update(encoder_comparison=comparisons,rename_max_error=rename_error,
        same_count_distances=same_size,minimum_equal_count_difference=minimum,
        geometry_observable=minimum>max(1e-6,5*rename_error),graph_observations=len(views))
    large=max(index["graphs"],key=lambda k:index["graphs"][k]["nodes"])
    large_vector,large_seconds=execute(model,views[large],metadata,dev)
    result["largest_graph"]={"id":large,"nodes":index["graphs"][large]["nodes"],"seconds":large_seconds,
                             "finite":torch.isfinite(large_vector).all().item(),
                             "driver_allocated_memory":torch.mps.driver_allocated_memory()}
    result["cpu_median_seconds"]=statistics.median(c["cpu_seconds"] for c in comparisons.values())
    result["mps_median_seconds"]=statistics.median(c["mps_seconds"] for c in comparisons.values())
    torch.save(checkpoint(model,metadata,embeddings=saved,index=ref(index_file),optimizer_updates=0),out/"initial.pt")
    result["initial_checkpoint"]=ref(out/"initial.pt")
    result["status"]="passed" if result["geometry_observable"] and result["largest_graph"]["finite"] else "observability_failed"
    save(out/"result.json",result)
    print(result["status"],"equal-count minimum",minimum,"rename error",rename_error,
          "largest",index["graphs"][large]["nodes"],"parameters",transfer_info["parameters"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    preflight(a.index.resolve(),a.out.resolve())
