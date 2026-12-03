"""Backend-portable runner; v2 remains the immutable source of recorded experiments."""
"""Matched frozen-representation development study using verified relative PPA outcomes."""
import argparse
import copy
import math
import os
import time
from collections import Counter,defaultdict
from pathlib import Path
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"]="0"
import numpy as np
import torch
from torch import nn
from build_n4_verified_v18 import checked,read,ref,save
from source_outcome_development import load,HERE,RUN
from graph_transformer import GraphTransformerConfig,HierarchicalGraphTransformer
from train_graph_transformer import _encode_record,_collate
from wire_graph_transformer_v8 import encode,transfer,fit_metadata,checkpoint
from reuse_source_batch import with_metadata,with_edit
from typed_source_edits import development_bindings,bind_operations
from verified_pair_loader import operator_counts,OPERATOR_GROUPS
from monolith.architecture_learning import load_architecture_model,encode_architectures
from runtime_device import resolve_training_device


def synchronize(dev):
    if dev.type=="mps":torch.mps.synchronize()
    elif dev.type=="cuda":torch.cuda.synchronize(dev)


ARMS=("old_transformer","source_transformer","source_edit_conditioned","gnn_and_counts","counts_head")
SEEDS=(11,23,37)


def pad(x):
    result=torch.zeros(512)
    if x.numel()>512:raise ValueError("Representation exceeds the matched head input")
    result[:x.numel()]=x.flatten().cpu()
    return result


def run_encoder(model,batch,dev,keys):
    tensors={k:v.to(dev) for k,v in batch.items()}
    synchronize(dev)
    start=time.perf_counter()
    with torch.inference_mode():
        value=model(tensors)
        output={k:value[k][0].detach().cpu().clone() for k in keys}
    synchronize(dev)
    elapsed=time.perf_counter()-start
    del tensors,value
    if dev.type=="mps":torch.mps.empty_cache()
    return output,elapsed


def logic_cost(view):
    score=0.
    for n in view["nodes"]:
        if not n["source_reference"].get("cell_type"):continue
        width=n["features"].get("output_width") or n["features"].get("input_width") or 1
        kind=n["kind"]
        factor=4 if n["role"]=="sequential" else 2 if "xor" in kind else 1
        if "$mul" in kind:factor=max(1,(n["features"].get("input_width") or 1)/2)
        score+=width*factor
    return score


def embeddings(out,manifest,index,views,old_views,raw_old,programs,dev):
    frozen_path=HERE/"source-architecture-conditioned-pilot/checkpoint.pt"
    frozen=torch.load(frozen_path,map_location="cpu",weights_only=False)
    old_model=HierarchicalGraphTransformer(GraphTransformerConfig(**frozen["model_config"]))
    old_model.load_state_dict(frozen["model_state"],strict=True);old_model.eval().requires_grad_(False).to(dev)
    gnn_path=RUN.parent/"monolith-v0.3/architecture-checkpoints/latest.pt"
    gnn,saved=load_architecture_model(gnn_path,str(dev));gnn.eval().requires_grad_(False)
    models={};metas={};evidence={}
    for fold in manifest["folds"]:
        group=fold["test_group"]
        train=[dict(v,split="train") for k,v in views.items() if index["graphs"][k]["component"] in fold["train_groups"]]
        meta=fit_metadata(train,20261203);model,receipt=transfer(frozen,meta)
        model.eval().requires_grad_(False).to(dev);models[group]=model;metas[group]=meta
        cp=out/(group+"-encoder.pt");torch.save(checkpoint(model,meta,optimizer_updates=0,index=manifest["index"],fold=fold),cp)
        evidence[group]={"checkpoint":ref(cp),"transfer":receipt,"normalizer_training_graphs":[r["record_id"] for r in train]}
    features={group:{arm:{} for arm in ARMS} for group in models};heuristics={};timings=[]
    first=next(iter(models))
    for number,(key,view) in enumerate(views.items(),1):
        source=read(checked(index["graphs"][key]["source_hierarchy"]))
        counts=operator_counts(source["modules"],view["source_reference"]["top"])
        count_vector=torch.tensor([math.log1p(counts[k]) for k in OPERATOR_GROUPS])
        heuristics[key]={"operators":counts["all_operators"],"logic_cost":logic_cost(view)}
        batch=_collate([_encode_record(old_views[key],frozen["metadata"])],frozen["metadata"])
        old_z,old_time=run_encoder(old_model,batch,dev,["graph_embedding"])
        tensors={k:v.to(dev) for k,v in encode_architectures([raw_old[key]],saved).items()}
        with torch.inference_mode():
            gnn_z=gnn.encode(tensors,sample=False)["global_mean"][0].cpu().clone()
        del tensors,batch
        base=encode([view],metas[first])
        conditioned=None
        if key in programs:
            bindings=development_bindings(view,source,programs[key]);conditioned=bind_operations(view,source,bindings)
        for group,model in models.items():
            batch=base if group==first else with_metadata(base,view,metas[group])
            z,seconds=run_encoder(model,batch,dev,["graph_embedding"])
            edited=z["graph_embedding"]
            if conditioned:
                zedit,_=run_encoder(model,with_edit(batch,conditioned),dev,["proposal_embedding"])
                edited=zedit["proposal_embedding"]
            features[group]["old_transformer"][key]=old_z["graph_embedding"]
            features[group]["source_transformer"][key]=z["graph_embedding"]
            features[group]["source_edit_conditioned"][key]=edited
            features[group]["gnn_and_counts"][key]=pad(torch.cat((gnn_z,count_vector)))
            features[group]["counts_head"][key]=pad(count_vector)
            timings.append({"graph":key,"fold":group,"source_forward_seconds":seconds,"old_forward_seconds":old_time})
            del batch
        del base,source,conditioned
        if dev.type=="mps":torch.mps.empty_cache()
        if number%5==0:print("encoded",number,"/",len(views),"graphs across",len(models),"folds",flush=True)
        save(out/"progress.json",{"stage":"frozen_source_encoding","completed_graphs":number,"total_graphs":len(views)})
    target=out/"features.pt"
    torch.save({"vectors":features,"heuristics":heuristics,"encoders":evidence,"timings":timings,
                "manifest":ref(out/"manifest.json"),"original_transformer":ref(frozen_path),"gnn":ref(gnn_path)},target)
    return features,heuristics,evidence,timings


class Head(nn.Module):
    def __init__(self):
        super().__init__();self.shared=nn.Sequential(nn.Linear(514,16),nn.GELU())
        self.area=nn.Linear(16,1);self.period=nn.Linear(16,1);self.feasible=nn.Linear(16,1)
    def forward(self,x):
        z=self.shared(x)
        return torch.cat((self.area(z),self.period(z),self.feasible(z)),dim=-1)


def weights(examples):
    groups=defaultdict(lambda:defaultdict(int))
    for e in examples:groups[e["component"]][e["parent"]]+=1
    return [1/(len(groups)*len(groups[e["component"]])*groups[e["component"]][e["parent"]]) for e in examples]


def tensor_inputs(examples,vectors):
    return torch.stack([torch.cat((vectors[e["candidate"]]-vectors[e["parent"]],torch.tensor(e["constraints"]))) for e in examples])


def fit_head(train,all_examples,vectors,seed,dev):
    torch.manual_seed(seed);head=Head().to(dev)
    # All float64 statistics are computed on CPU before float32 device transfer.
    raw=tensor_inputs(train,vectors).double();center=raw.mean(0);sd=raw.std(0,unbiased=False)
    keep=sd>1e-6;scale=torch.where(keep,sd,torch.ones_like(sd))
    def normalized(examples):return (((tensor_inputs(examples,vectors).double()-center)/scale).clamp(-5,5)*keep).float().to(dev)
    x=normalized(train);y=torch.tensor([e["target"] for e in train],dtype=torch.float64)
    ym=y.mean(0);ys=y.std(0,unbiased=False).clamp_min(.01)
    yy=((y-ym)/ys).float().to(dev);feasible=torch.tensor([e["timing_feasible"] for e in train],dtype=torch.float32,device=dev)
    weight=torch.tensor(weights(train),dtype=torch.float32,device=dev)
    pairs=[(i,j) for i,a in enumerate(train) for j,b in enumerate(train) if i<j and a["parent"]==b["parent"]]
    opt=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.01);losses=[]
    if pairs:
        left=torch.tensor([i for i,j in pairs],device=dev);right=torch.tensor([j for i,j in pairs],device=dev)
        dy=y[[i for i,j in pairs]]-y[[j for i,j in pairs]];mask=(dy.abs()>1e-12).float().to(dev)
        direction=(dy>0).float().to(dev)
        pair_weights=torch.tensor([float(weight[i].cpu()+weight[j].cpu()) for i,j in pairs],device=dev)[:,None]*mask
    synchronize(dev);start=time.perf_counter()
    for _ in range(32):
        opt.zero_grad(set_to_none=True);pred=head(x)
        regression=((pred[:,:2]-yy)**2).mean(1)
        loss=(weight*(regression+.25*torch.nn.functional.binary_cross_entropy_with_logits(pred[:,2],feasible,reduction="none"))).sum()
        if pairs:
            ranking=torch.nn.functional.binary_cross_entropy_with_logits(pred[left,:2]-pred[right,:2],direction,reduction="none")
            loss=loss+.25*(ranking*pair_weights).sum()/pair_weights.sum().clamp_min(1)
        loss.backward()
        if any(p.grad is None or p.grad.device.type!=dev.type for p in head.parameters()):raise ValueError("Head training left the explicitly requested device")
        opt.step();losses.append(loss.detach())
    synchronize(dev);elapsed=time.perf_counter()-start
    head.eval()
    data={"model_state":{k:v.detach().cpu().clone() for k,v in head.state_dict().items()},
          "center":center,"scale":scale,"keep":keep,"target_mean":ym,"target_scale":ys,"seed":seed,
          "optimizer_updates":32,"parameters":sum(p.numel() for p in head.parameters()),"training_ids":[e["id"] for e in train]}
    replay=Head().to(dev);replay.load_state_dict(data["model_state"],strict=True);replay.eval()
    with torch.inference_mode():
        values=head(normalized(all_examples));test=replay(normalized(all_examples))
        if not torch.allclose(values,test,atol=1e-6,rtol=0):raise ValueError("Head checkpoint replay mismatch")
    cpu=values.cpu();predictions=torch.cat((cpu[:,:2].double()*ys+ym,cpu[:,2:].sigmoid().double()),dim=-1)
    if not torch.isfinite(predictions).all():raise ValueError("Nonfinite performance predictions")
    return data,predictions.tolist(),torch.stack(losses).cpu().tolist(),elapsed


def metrics(examples,predictions):
    y=np.asarray([e["target"] for e in examples]);p=np.asarray(predictions)
    out={"examples":len(examples),"area_relative_absolute_error_mean":float(np.abs(np.exp(p[:,0]-y[:,0])-1).mean()),
         "period_relative_absolute_error_mean":float(np.abs(np.exp(p[:,1]-y[:,1])-1).mean())}
    truth=np.asarray([e["timing_feasible"] for e in examples],dtype=float);out["timing_brier"]=float(((p[:,2]-truth)**2).mean())
    bins=[];ece=0
    for i in range(5):
        use=(p[:,2]>=i/5)&(p[:,2]<((i+1)/5) if i<4 else p[:,2]<=1)
        if use.any():
            confidence=float(p[use,2].mean());frequency=float(truth[use].mean());ece+=use.mean()*abs(confidence-frequency)
            bins.append({"bin":i,"count":int(use.sum()),"predicted":confidence,"observed":frequency})
    out["timing_ece"]=float(ece);out["calibration"]=bins
    scored=[[],[]];dom=[]
    for i,a in enumerate(examples):
        for j,b in enumerate(examples):
            if i>=j or a["parent"]!=b["parent"]:continue
            actual=y[i]-y[j];pred=p[i,:2]-p[j,:2]
            for k in (0,1):
                if abs(actual[k])>1e-12:scored[k].append(.5 if abs(pred[k])<1e-8 else float(actual[k]*pred[k]>0))
            def relation(x):return -1 if np.all(x<=0) and np.any(x<0) else 1 if np.all(x>=0) and np.any(x>0) else 0
            dom.append(float(relation(actual)==relation(pred)))
    for k,name in enumerate(("area","period")):
        out[name+"_ranking_pairs"]=len(scored[k]);out[name+"_ranking_accuracy"]=float(np.mean(scored[k])) if scored[k] else None
    out["area_period_dominance_accuracy"]=float(np.mean(dom)) if dom else None
    return out


def main(out,reuse=None,requested_device="mps"):
    dev=resolve_training_device(requested_device)
    manifest,index,views,old_views,raw_old,programs=load()
    out.mkdir(parents=True,exist_ok=False);save(out/"manifest.json",manifest)
    start=time.perf_counter()
    if reuse:
        stored=torch.load(reuse,map_location="cpu",weights_only=False)
        if read(checked(stored["manifest"]))!=manifest:raise ValueError("Cached features belong to different data")
        features,heuristics,evidence,timings=[stored[k] for k in ["vectors","heuristics","encoders","timings"]]
    else:
        features,heuristics,evidence,timings=embeddings(out,manifest,index,views,old_views,raw_old,programs,dev)
    encoding_seconds=time.perf_counter()-start
    results={};predicted=[]
    for fold in manifest["folds"]:
        group=fold["test_group"];results[group]={}
        train=[e for e in manifest["examples"] if e["component"] in fold["train_groups"]]
        test=[e for e in manifest["examples"] if e["component"]==group]
        for arm in ARMS:
            results[group][arm]=[]
            for seed in SEEDS:
                data,preds,losses,seconds=fit_head(train,test,features[group][arm],seed,dev)
                cp=out/f"{group}-{arm}-{seed}.pt"
                torch.save({**data,"fold":fold,"arm":arm,"manifest":ref(out/"manifest.json"),"encoder":evidence[group]},cp)
                m=metrics(test,preds)
                results[group][arm].append({"seed":seed,"metrics":m,"checkpoint":ref(cp),"loss":losses,"training_seconds":seconds})
                predicted.extend({"fold":group,"arm":arm,"seed":seed,"example":e["id"],"prediction":p} for e,p in zip(test,preds))
            print("fitted",group,arm,"train",len(train),"test",len(test),flush=True)
            save(out/"progress.json",{"stage":"head_fitting","results":results})
    result={"status":"completed_bounded_development_study","driver":ref(Path(__file__)),"protocol":manifest["protocol"],
        "manifest":ref(out/"manifest.json"),"feature_cache":ref(reuse if reuse else out/"features.pt"),
        "device":str(dev),"fallback":os.environ["PYTORCH_ENABLE_MPS_FALLBACK"],"encoder_optimizer_updates":0,
        "head_optimizer_updates":32,"head_parameters":8291,"seeds":list(SEEDS),"arms":list(ARMS),
        "results":results,"predictions":predicted,"heuristics":heuristics,"encoders":evidence,
        "encoding_wall_seconds":encoding_seconds,"total_wall_seconds":time.perf_counter()-start,
        "inference_timings":timings,"strong_neural_advantage_demonstrated":False,"independent_final_evaluation":False}
    save(out/"result.json",result)
    print(result["status"],"fits",sum(len(rs) for v in results.values() for rs in v.values()),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True);p.add_argument("--reuse-features",type=Path);p.add_argument("--device",choices=("mps","cuda"),default="mps")
    a=p.parse_args();main(a.out.resolve(),a.reuse_features.resolve() if a.reuse_features else None,a.device)
