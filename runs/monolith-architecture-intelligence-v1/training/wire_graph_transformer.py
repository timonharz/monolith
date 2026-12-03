"""Use the existing encoder architecture with source-port geometry in its attention bias."""
from collections import defaultdict

import numpy as np
import torch
from torch import nn

from circuit_graph import WIRE_FEATURES,geometry
from graph_transformer import GraphTransformerConfig,HierarchicalGraphTransformer
from monolith.rtl_graph import cell_semantics
from train_graph_transformer import _collate,_encode_record


def encode(records,metadata):
    examples=[_encode_record(r,metadata) for r in records]
    batch=_collate(examples,metadata)
    batch={k:v for k,v in batch.items() if k not in {"target_kind","target_features","mask_targets","target_feature_mask"}}
    largest=batch["node_mask"].shape[1]
    values=np.zeros((len(records),largest,largest,len(WIRE_FEATURES)),dtype=np.float32)
    for row_index,record in enumerate(records):
        indexes={n["id"]:i for i,n in enumerate(record["nodes"])}
        witnesses=defaultdict(list)
        for edge in record["edges"]:
            a,b=indexes[edge["src"]],indexes[edge["dst"]]
            witnesses[a,b].append(geometry(edge["connections"]))
            witnesses[b,a].append(geometry(edge["connections"],reverse=True))
        for (a,b),entries in witnesses.items():
            values[row_index,a,b]=np.mean(entries,axis=0)
    batch["wire_geometry"]=torch.from_numpy(values)
    return batch


class WireGraphTransformer(HierarchicalGraphTransformer):
    def __init__(self,config):
        super().__init__(config)
        self.wire_projection=nn.Linear(len(WIRE_FEATURES),config.heads,bias=False)
        nn.init.normal_(self.wire_projection.weight,std=.02)

    def forward(self,batch):
        valid=batch["node_mask"]
        condition=self.condition(torch.cat((batch["condition"],batch["condition_mask"]),dim=-1))
        node=(self.node_kind(batch["node_kind"])+self.node_role(batch["node_role"])
              +self.node_features(torch.cat((batch["features"],batch["feature_mask"]),dim=-1))
              +self.in_degree(batch["in_degree"].clamp_max(64))+self.out_degree(batch["out_degree"].clamp_max(64))
              +condition[:,None,:])
        node=node*valid[...,None]
        relation_bias=self.edge_bias(batch["edge_relation"]).permute(0,3,1,2)
        relation_bias=relation_bias*(batch["edge_relation"]!=0)[:,None]
        node_bias=relation_bias+self.distance_bias(batch["node_distance"]).permute(0,3,1,2)
        node_bias=node_bias+self.wire_projection(batch["wire_geometry"]).permute(0,3,1,2)
        for block in self.node_blocks:
            node=block(node,node_bias,valid)
        membership=batch["membership"]*valid[:,:,None]
        group_mask=batch["group_mask"]
        group_counts=membership.sum(dim=1).clamp_min(1.0)
        group=torch.bmm(membership.transpose(1,2),node)/group_counts[...,None]
        group=group+self.group_kind(batch["group_kind"])
        group=group+self.group_size(torch.log1p(group_counts)[...,None])
        group=group+condition[:,None,:]
        group=group*group_mask[...,None]
        group_bias=(self.group_edge_bias(batch["group_relation"]).permute(0,3,1,2)
                    +self.group_distance_bias(batch["group_distance"]).permute(0,3,1,2))
        for block in self.group_blocks:
            group=block(group,group_bias,group_mask)
        node_group=torch.bmm(membership,group)
        node=self.node_group_norm(node+node_group)*valid[...,None]
        node_logits=self.node_kind_head(node)
        feature_prediction=self.feature_head(node)
        node_mean=node.sum(1)/valid.sum(1,keepdim=True).clamp_min(1)
        group_mean=group.sum(1)/group_mask.sum(1,keepdim=True).clamp_min(1)
        output={"node_kind_logits":node_logits,"feature_prediction":feature_prediction,
                "node_embedding":node,"group_embedding":group,"graph_embedding":torch.cat((node_mean,group_mean),dim=-1)}
        if self.performance_head is not None:
            output["performance_prediction"]=self.performance_head(output["graph_embedding"])
        if self.edit_head is not None:
            output["edit_logits"]=self.edit_head(node)
        return output


def previous_kind(name):
    if name.startswith("arch:"):
        return name
    typ=name.removeprefix("rtl:")
    arithmetic={"$add":"add","$sub":"subtract","$mul":"mul"}
    if typ in arithmetic:
        return "arch:"+arithmetic[typ]
    if cell_semantics(typ)["sequential"]:
        return "arch:bank"
    return "arch:routing"


def previous_relation(name):
    direction=name.split(":",1)[0]
    role="control" if "control" in name else ("write" if "write" in name else "data")
    return direction+":arch:"+role


def transfer(frozen,metadata):
    old_meta=frozen["metadata"]
    config=GraphTransformerConfig(**{**frozen["model_config"],"node_kinds":len(metadata["node_kinds"]),
        "node_roles":len(metadata["node_roles"]),"group_kinds":len(metadata["group_kinds"]),
        "edge_relations":len(metadata["edge_relations"])})
    torch.manual_seed(20261203)
    model=WireGraphTransformer(config)
    values=model.state_dict()
    original=frozen["model_state"]
    vocab={
        "node_kind.weight":("node_kinds",previous_kind),
        "node_role.weight":("node_roles",lambda n:n),
        "group_kind.weight":("group_kinds",lambda n:n),
        "edge_bias.weight":("edge_relations",previous_relation),
        "node_kind_head.2.weight":("node_kinds",previous_kind),
        "node_kind_head.2.bias":("node_kinds",previous_kind)}
    receipt={"copied_tensors":[],"vocabulary_rows":{},"new_tensors":["wire_projection.weight"]}
    for name,value in values.items():
        if name in vocab:
            table,convert=vocab[name]
            value[0].copy_(original[name][0])
            rows={}
            for label,index in metadata[table].items():
                source=label if label in old_meta[table] else convert(label)
                old_index=old_meta[table].get(source,0)
                value[index].copy_(original[name][old_index])
                rows[label]={"initial_kind":source,"old_row":old_index,"new_row":index}
            if name=="node_kind.weight":
                value[-1].copy_(original[name][-1])
            receipt["vocabulary_rows"][name]=rows
        elif name!="wire_projection.weight":
            if value.shape!=original[name].shape:
                raise ValueError(f"Unexpected pretrained tensor shape {name}")
            value.copy_(original[name])
            receipt["copied_tensors"].append(name)
    model.load_state_dict(values,strict=True)
    receipt.update(original_parameters=sum(v.numel() for v in original.values()),
                   parameters=sum(p.numel() for p in model.parameters()),wire_parameters=model.wire_projection.weight.numel())
    return model,receipt
