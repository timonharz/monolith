"""Reproduce the AES collision at each conversion boundary and compare it with exact primitive connectivity."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch
from build_n4_verified_v18 import checked,read,ref,save
from monolith.architecture_graph import architecture_fingerprint,architectures_isomorphic
from monolith.rtl_graph import extract_yosys_graph,module_fingerprint
from train_graph_transformer import _encode_record,_collate
from transformer_prior_search import _universal_candidate

HERE=Path(__file__).resolve().parent
RUN=HERE.parent


def fingerprint(tensors):
    digest=hashlib.sha256()
    for name,value in sorted(tensors.items()):
        host=value.detach().contiguous().cpu()
        digest.update(name.encode())
        digest.update(str(tuple(host.shape)).encode())
        digest.update(host.numpy().tobytes())
    return digest.hexdigest()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    menu_file=RUN/"search/secworks-mixcolumns-source-v1/result.json"
    policy_file=RUN/"search/secworks-mixcolumns-policies-v1/sealed.json"
    study_file=RUN/"search/secworks-mixcolumns-complete-menu-v1/result.json"
    new_file=RUN/"dataset/verified-circuit-inputs-v2/index.json"
    menu,policy,study,new=map(read,(menu_file,policy_file,study_file,new_file))
    frozen_path=HERE/"source-architecture-conditioned-pilot/checkpoint.pt"
    metadata=torch.load(frozen_path,map_location="cpu",weights_only=False)["metadata"]
    records={}
    original=read(checked(policy["candidates"]["0"]["graph"]))
    for mask in range(16):
        key=str(mask)
        p=menu["programs"][key]
        raw=read(checked(policy["candidates"][key]["graph"]))
        hierarchy=read(checked(p["hierarchy"]))
        view=_universal_candidate(raw,"aes-"+key)
        view["condition"]["values"]={}
        tensors=_collate([_encode_record(view,metadata)],metadata)
        tensors={k:v for k,v in tensors.items() if k not in {"target_kind","target_features","mask_targets","target_feature_mask"}}
        digest=fingerprint(tensors)
        if digest!=policy["candidates"][key]["input_tensor_sha256"]:
            raise ValueError("Original model-input collision did not reproduce")
        provenance={**raw["provenance"],"source_id":"secworks_aes","design_id":"diagnostic-"+key}
        detailed=extract_yosys_graph(hierarchy,provenance,raw["source_top"])
        target=out/f"primitive-graph-{mask:02d}.json"
        save(target,detailed)
        name=f"edit-aes-{mask}" if mask else "secworks_aes__aes128_encipher_rom"
        new_view=read(checked(new["graphs"][name]["graph"]))
        records[key]={"source":p["emitted_rtl"],"frontend_hierarchy":p["hierarchy"],"architecture_graph":policy["candidates"][key]["graph"],
            "architecture_fingerprint":architecture_fingerprint(raw),"architecture_isomorphic_to_parent":architectures_isomorphic(original,raw),
            "architecture_node_types":dict(Counter(n["kind"] for n in raw["nodes"])),"architecture_edges":len(raw["edges"]),
            "operator_counts":policy["candidates"][key]["operators"],"model_input_sha256":digest,"primitive_graph":ref(target),
            "primitive_top_fingerprint":module_fingerprint(detailed,raw["source_top"]),"primitive_counts":detailed["counts"],
            "new_view":new["graphs"][name]["graph"],"new_nodes":len(new_view["nodes"]),
            "qualified_metrics":study["incumbent_metrics"] if mask==0 else study["candidates"][key]["metrics"]}
    def groups(field):
        result={}
        for key,row in records.items():
            result.setdefault(json.dumps(row[field],sort_keys=True),[]).append(int(key))
        return list(result.values())
    save(out/"result.json",{"status":"reproduced","driver":ref(Path(__file__)),"menu":ref(menu_file),
        "frozen_policies":ref(policy_file),"physical_study":ref(study_file),"new_circuit_index":ref(new_file),
        "encoder_checkpoint":ref(frozen_path),"records":records,"classes":{k:groups(k) for k in (
            "architecture_fingerprint","model_input_sha256","primitive_top_fingerprint","operator_counts")},
        "old_graphs_isomorphic_to_parent":sum(r["architecture_isomorphic_to_parent"] for r in records.values()),
        "location_of_loss":"architecture_extraction._extract_hierarchy contracts Boolean cells into region routing nodes; model_view discards their internal witnesses",
        "predictive_hash_features_added":False})
    print("classes", {k:len(groups(k)) for k in ("architecture_fingerprint","model_input_sha256","primitive_top_fingerprint","operator_counts")},flush=True)
