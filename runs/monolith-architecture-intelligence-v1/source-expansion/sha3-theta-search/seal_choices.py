"""Seal all static SHA3 proposal orders before reading any reserved-family PPA."""
import argparse
import math
import os
import random
import sys
from pathlib import Path
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"]="0"
HERE=Path(__file__).resolve().parent;RUN=HERE.parents[1]
sys.path.insert(0,str(RUN/"training"))
import torch
from build_n4_verified_v18 import checked,read,ref,save
from run_source_aware_ranking_v2 import Head,logic_cost,pad,run_encoder
from graph_transformer import GraphTransformerConfig,HierarchicalGraphTransformer
from train_graph_transformer import _encode_record,_collate
from transformer_prior_search import _universal_candidate
from circuit_semantics_v4 import extract
from typed_source_edits import bind_operations
from wire_graph_transformer_v8 import encode,load_checkpoint
from reuse_source_batch import with_edit
from monolith.architecture_extraction import extract_search_candidate
from monolith.architecture_learning import load_architecture_model,encode_architectures
from verified_pair_loader import operator_counts,OPERATOR_GROUPS
from runtime_device import resolve_training_device
from audit_existing_representation import fingerprint

SEEDS=(11,23,37,53,71)
NEURAL=("old_transformer","source_transformer","source_edit_conditioned","gnn_and_counts")


def bindings_for(view,raw,program):
    scope="source/sha3_round_pipeline/instance/impl"
    name=next(n["source_reference"]["module"] for n in view["nodes"] if n["parent"]==scope)
    mod=raw["modules"][name];a=mod["netnames"]["a"]["bits"];c=mod["netnames"]["c"]["bits"]
    source=mod["ports"]["in"]["bits"]
    if len(a)!=len(c) or len(a)!=1600:raise ValueError("Keccak array dimensions changed")
    layout={}
    for chunk in range(25):
        part=a[64*chunk:64*(chunk+1)]
        words=[i for i in range(25) if source[64*i:64*(i+1)]==part]
        if len(words)!=1:raise ValueError("Unresolved upstream array layout")
        column=(24-words[0])%5;layout.setdefault(column,[]).append(chunk)
    if sorted(map(len,layout.values()))!=[5]*5:raise ValueError("Incomplete theta columns")
    result=[]
    for op in program:
        if op["op"]=="STOP":continue
        selectors=[{"kind":"signal_cone","scope":scope,"module":name,"signal":"c","slice":[64*i,64*(i+1)]}
                   for i in layout[op["column"]]]
        result.append({"operation":op,"selectors":selectors,
            "arguments":{"location_center":(op["column"]+.5)/5,"location_span":.2}})
    return result


def predict(ck,vector,dev):
    head=Head();head.load_state_dict(ck["model_state"],strict=True);head.eval().to(dev)
    # Unknown parent PPA: missing context is the fixed training mean, not a held-out measurement.
    x=torch.cat((vector.double(),ck["center"][-2:]))
    x=(((x-ck["center"])/ck["scale"]).clamp(-5,5)*ck["keep"]).float().to(dev)
    with torch.inference_mode():value=head(x[None])[0].cpu()
    regress=value[:2].double()*ck["target_scale"]+ck["target_mean"]
    return [*regress.tolist(),value[2].sigmoid().item()]


def main(policies_path,out):
    dev=resolve_training_device("mps");policies=read(policies_path)
    if policies["status"]!="frozen_without_heldout_ppa" or policies["heldout_performance_values_read"]:
        raise ValueError("Policies are not frozen")
    source=read(checked(policies["source_menu"]))
    if source["candidate_physical_evaluations"] or len(source["programs"])!=32:raise ValueError("Source menu is not prospective")
    out.mkdir(parents=True,exist_ok=False)
    frozen_path=RUN/"training/source-architecture-conditioned-pilot/checkpoint.pt"
    frozen=torch.load(frozen_path,map_location="cpu",weights_only=False)
    old=HierarchicalGraphTransformer(GraphTransformerConfig(**frozen["model_config"]));old.load_state_dict(frozen["model_state"],strict=True)
    old.eval().requires_grad_(False).to(dev)
    src_path=checked(policies["encoders"]["all_development"]["checkpoint"])
    src=torch.load(src_path,map_location="cpu",weights_only=False);model=load_checkpoint(src).eval().requires_grad_(False).to(dev)
    gnn_path=RUN.parent/"monolith-v0.3/architecture-checkpoints/latest.pt";gnn,metadata=load_architecture_model(gnn_path,str(dev));gnn.eval().requires_grad_(False)
    heads={arm:torch.load(checked(policies["heads"][arm]["11"]["checkpoint"]),map_location="cpu",weights_only=False) for arm in NEURAL}
    vectors={arm:{} for arm in NEURAL};records={}
    for mask,row in sorted(source["programs"].items(),key=lambda x:int(x[0])):
        el=read(checked(row["elaboration"]));raw=read(checked(row["hierarchy"]))
        desc={"design_id":"sha3_program_"+mask,"top":"sha3_round_pipeline","family":"freecores_sha3",
              "source_repository":"https://github.com/freecores/sha3","source_commit":read(checked(source["reservation"]))["commit"],
              "license_spdx":"Apache-2.0","hierarchical_json":str(checked(row["hierarchy"]))}
        architecture=extract_search_candidate(desc,el)
        view=extract(raw,desc["top"],desc["design_id"],architecture["provenance"])
        conditioned=bind_operations(view,raw,bindings_for(view,raw,row["program"]))
        old_view=_universal_candidate(architecture,desc["design_id"]);old_view["condition"]={"values":{}}
        old_input=_collate([_encode_record(old_view,frozen["metadata"])],frozen["metadata"])
        original,_=run_encoder(old,old_input,dev,["graph_embedding"])
        batch=encode([view],src["metadata"]);z,_=run_encoder(model,batch,dev,["graph_embedding"])
        edits=with_edit(batch,conditioned);ze,_=run_encoder(model,edits,dev,["proposal_embedding"])
        counts=operator_counts(raw["modules"],desc["top"])
        b={k:v.to(dev) for k,v in encode_architectures([architecture],metadata).items()}
        with torch.inference_mode():gz=gnn.encode(b,sample=False)["global_mean"][0].cpu()
        vectors["old_transformer"][mask]=original["graph_embedding"]
        vectors["source_transformer"][mask]=z["graph_embedding"]
        vectors["source_edit_conditioned"][mask]=ze["proposal_embedding"]
        vectors["gnn_and_counts"][mask]=pad(torch.cat((gz,torch.tensor([math.log1p(counts[k]) for k in OPERATOR_GROUPS]))))
        folder=out/f"mask-{int(mask):02d}";folder.mkdir()
        save(folder/"architecture.json",architecture);save(folder/"circuit-view.json",conditioned)
        records[mask]={"program":row["program"],"source":row,"architecture":ref(folder/"architecture.json"),
            "circuit":ref(folder/"circuit-view.json"),"operators":counts,"logic_cost":logic_cost(view),
            "input_hashes":{"old":fingerprint(old_input),"source":fingerprint(batch),"edit":fingerprint(edits)},
            "affected_nodes":len(conditioned["edit_condition"]["affected_nodes"])}
        del b,batch,edits,old_input
        torch.mps.empty_cache()
    orders={};scores={};choices=list(range(1,32))
    for arm in NEURAL:
        scores[arm]={k:predict(heads[arm],v-vectors[arm]["0"],dev) for k,v in vectors[arm].items()}
        orders[arm]=sorted(choices,key=lambda k:(sum(scores[arm][str(k)][:2]),k))
    orders["operators"]=sorted(choices,key=lambda k:(records[str(k)]["operators"]["all_operators"],k))
    orders["logic_cost"]=sorted(choices,key=lambda k:(records[str(k)]["logic_cost"],k))
    static={str(seed):{**{k:v[:4] for k,v in orders.items()},"uniform":random.Random(seed).sample(choices,4),
                      "evolutionary_initial":random.Random(seed+1000).sample(choices,2)} for seed in SEEDS}
    torch.save({"vectors":vectors,"models":policies["encoders"],"heads":policies["heads"]},out/"vectors.pt")
    result={"status":"sealed_before_physical_evaluation","driver":ref(Path(__file__)),"protocol":ref(HERE/"search-protocol.md"),
            "policies":ref(policies_path),"source_menu":policies["source_menu"],"records":records,"scores":scores,"orders":orders,
            "initial_choices":static,"vectors":ref(out/"vectors.pt"),"raw_slots_per_arm_seed":4,"seeds":list(SEEDS),
            "parent_ppa_context":"training mean, because all held-out PPA is unobserved", "device":str(dev),
            "heldout_performance_values_read":0,"new_optimizer_updates":0,"candidate_physical_evaluations":0}
    save(out/"sealed.json",result)
    print("Sealed source-only choices",{k:v[:4] for k,v in orders.items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--policies",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();main(a.policies.resolve(),a.out.resolve())
