"""Run actual harmless-source and six semantic controls through the final MPS encoder."""
import argparse
import os
from pathlib import Path
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"]="0"
import torch
from build_n4_verified_v18 import checked,read,ref,rows,save
from circuit_semantics_v4 import extract
from runtime_device import resolve_training_device
from typed_source_edits import development_bindings,bind_operations
from wire_graph_transformer_v8 import encode,load_checkpoint

HERE=Path(__file__).resolve().parent;RUN=HERE.parent


def execute(model,view,metadata,device):
    batch={k:v.to(device) for k,v in encode([view],metadata).items()}
    with torch.inference_mode():
        output=model(batch)
        result={k:output[k][0].detach().cpu().clone() for k in ["graph_embedding","proposal_embedding"]}
    del batch,output
    if device.type=="mps":
        torch.mps.empty_cache()
    return result


def main(checkpoint_path,out):
    dev=resolve_training_device("mps")
    ck=torch.load(checkpoint_path,map_location="cpu",weights_only=False)
    if ck["optimizer_updates"]!=0:
        raise ValueError("Representation validation must precede optimization")
    model=load_checkpoint(ck).eval().requires_grad_(False).to(dev)
    out.mkdir(parents=True,exist_ok=False)
    original_rows={r["id"]:r for r in rows(RUN/"dataset/verified-generated-search-outcomes-v2/outcomes.jsonl")}
    invariant=read(RUN/"regression/source-transformations-v3/result.json")
    if invariant["status"]!="passed":
        raise ValueError("Source isomorphism prerequisite failed")
    records={};cache={}
    cases={"aes":"aes-11","uart":"uart-10","crc":"crc-7-reduction-loop"}
    for key,case in invariant["cases"].items():
        ev=read(checked(case["receipt"]));row=original_rows[cases[ev["family"]]]
        top=read(checked(row["graph"]))["source_top"]
        if ev["family"] not in cache:
            raw=read(checked(ev["original_hierarchy"]))
            view=extract(raw,top,"invariance-original",{})
            bindings=development_bindings(view,raw,row["program"])
            conditioned=bind_operations(view,raw,bindings)
            cache[ev["family"]]=(execute(model,conditioned,ck["metadata"],dev),bindings)
        old,bindings=cache[ev["family"]]
        raw=read(checked(ev["modified_hierarchy"]))
        view=extract(raw,top,"invariance-modified",{})
        # A renamed evidence selector follows the recorded lexical mapping; the
        # name itself never enters the tensors.
        import copy
        bindings=copy.deepcopy(bindings)
        for b in bindings:
            for selector in b["selectors"]:
                if "signal" in selector:
                    selector["signal"]=ev["transformation"].get("renamed_signals",{}).get(selector["signal"],selector["signal"])
        conditioned=bind_operations(view,raw,bindings)
        value=execute(model,conditioned,ck["metadata"],dev)
        errors={k:(old[k]-value[k]).abs().max().item() for k in old}
        if max(errors.values())>2e-5:
            raise ValueError(f"Harmless source edit affected model output: {key}: {errors}")
        records[key]={"evidence":case["receipt"],"max_absolute_error":errors,"affected_nodes":len(conditioned["edit_condition"]["affected_nodes"])}
        save(out/"progress.json",records)
        print("invariance",key,errors,flush=True)
    sensitivity=read(RUN/"regression/circuit-sensitivity-v2/result.json")
    observed={}
    for key,case in sensitivity["cases"].items():
        el=read(checked(case["elaboration"]))
        raw=read(Path(el["hierarchical_json"]))
        view=extract(raw,"edited",key,{})
        observed[key]=execute(model,view,ck["metadata"],dev)["graph_embedding"]
    distances={k:(v-observed["baseline"]).abs().max().item() for k,v in observed.items() if k!="baseline"}
    if any(v<1e-5 for v in distances.values()):
        raise ValueError("A structural sensitivity control was hidden")
    # Identical parent and operation arguments, different real AES source cones.
    index=read(checked(ck["index"]))
    parent=index["graphs"]["secworks_aes__aes128_encipher_rom"]
    raw=read(checked(parent["source_hierarchy"]));view=read(checked(parent["graph"]))
    proposals={};regions={}
    for column in range(4):
        binds=development_bindings(view,raw,[{"op":"share_column_parity","column":column}])
        # Remove the numeric column position to isolate the structural region.
        binds[0]["arguments"]={}
        conditioned=bind_operations(view,raw,binds)
        regions[column]=conditioned["edit_condition"]["affected_nodes"]
        proposals[column]=execute(model,conditioned,ck["metadata"],dev)["proposal_embedding"]
    minimum=min((proposals[a]-proposals[b]).abs().max().item() for a in range(4) for b in range(a+1,4))
    if minimum<1e-5 or len({tuple(v) for v in regions.values()})!=4:
        raise ValueError("Different edit locations collapsed")
    save(out/"result.json",{"status":"passed","driver":ref(Path(__file__)),"checkpoint":ref(checkpoint_path),
        "source_invariance":ref(RUN/"regression/source-transformations-v3/result.json"),
        "source_sensitivity":ref(RUN/"regression/circuit-sensitivity-v2/result.json"),
        "invariance":records,"sensitivity_max_differences":distances,"edit_region_minimum_difference":minimum,
        "edit_region_sizes":{k:len(v) for k,v in regions.items()},"device":str(dev),"fallback":os.environ["PYTORCH_ENABLE_MPS_FALLBACK"],
        "optimizer_updates":0,"new_performance_labels":0})
    print("Final source and edit-conditioning model validation passed",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();main(a.checkpoint.resolve(),a.out.resolve())
