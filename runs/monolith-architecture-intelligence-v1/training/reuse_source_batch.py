"""Reuse topology tensors across fold-specific vocabularies; never reuse fitted scalers."""
import math
import numpy as np
import torch
from graph_ir import FEATURES
from wire_graph_transformer_v2 import directional_relations
from circuit_semantics_v4 import EDIT_FEATURES


def with_metadata(batch,view,metadata):
    if metadata["features"]!=list(FEATURES) or batch["node_mask"].shape[0]!=1:
        raise ValueError("Fold metadata adapter expects one complete source graph")
    result=dict(batch)
    for field,items,table in [("node_kind",view["nodes"],"node_kinds"),("node_role",view["nodes"],"node_roles"),
                              ("group_kind",view["groups"],"group_kinds")]:
        key="role" if field=="node_role" else "kind"
        result[field]=torch.tensor([[metadata[table].get(n[key],0) for n in items]],dtype=torch.long)
    means=np.asarray(metadata["feature_normalizer"]["mean"]);stds=np.asarray(metadata["feature_normalizer"]["std"])
    features=np.zeros((1,len(view["nodes"]),len(FEATURES)),dtype=np.float32)
    for i,n in enumerate(view["nodes"]):
        for j,k in enumerate(FEATURES):
            if n["features"][k] is not None:
                value=float(n["features"][k]);value=value if k in {"signed","sequential"} else math.log1p(value)
                features[0,i,j]=(value-means[j])/stds[j]
    result["features"]=torch.from_numpy(features)
    result["edge_relation"]=torch.zeros_like(batch["edge_relation"])
    indexes={n["id"]:i for i,n in enumerate(view["nodes"])}
    for (a,b),label in directional_relations(view).items():
        result["edge_relation"][0,indexes[a],indexes[b]]=metadata["edge_relations"].get(label,0)
    return result


def with_edit(batch,view):
    result=dict(batch)
    result["node_wire_geometry"]=batch["node_wire_geometry"].clone()
    result["node_wire_geometry"][:,:,-len(EDIT_FEATURES):]=0
    result["edit_mask"]=torch.zeros_like(batch["edit_mask"])
    result["edit_features"]=torch.zeros_like(batch["edit_features"])
    indexes={n["id"]:i for i,n in enumerate(view["nodes"])}
    edit=view.get("edit_condition")
    if not edit:
        return result
    for key in edit["affected_nodes"]:
        result["edit_mask"][0,indexes[key]]=1
    result["edit_features"][0]=torch.tensor(edit["values"])
    local=torch.zeros((len(indexes),len(EDIT_FEATURES)));count=torch.zeros(len(indexes),1)
    for op in edit.get("operation_bindings",[]):
        for key in op["affected_nodes"]:
            local[indexes[key]]+=torch.tensor(op["values"]);count[indexes[key]]+=1
    result["node_wire_geometry"][0,:,-len(EDIT_FEATURES):]=local/count.clamp_min(1)
    return result
