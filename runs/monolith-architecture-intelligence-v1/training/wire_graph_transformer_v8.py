"""Apply each operation's semantic arguments at its source-resolved circuit nodes."""
import copy
import torch
from torch import nn
from circuit_semantics_v4 import SEMANTIC_FEATURES,EDIT_FEATURES,SCHEMA
from graph_transformer import GraphTransformerConfig
from wire_graph_transformer_v7 import WireGraphTransformer as PreviousTransformer
from wire_graph_transformer_v7 import encode as previous_encode,transfer as previous_transfer,fit_metadata

MODEL_SCHEMA="monolith-source-aware-transformer-v8"
CHECKPOINT_SCHEMA="monolith-source-conditioned-checkpoint-v2"


def encode(records,metadata):
    batch=previous_encode(records,metadata)
    b,n=batch["node_mask"].shape
    local=torch.zeros(b,n,len(EDIT_FEATURES))
    count=torch.zeros(b,n,1)
    for i,r in enumerate(records):
        indexes={v["id"]:j for j,v in enumerate(r["nodes"])}
        for op in r.get("edit_condition",{}).get("operation_bindings",[]):
            if op["feature_names"]!=list(EDIT_FEATURES):
                raise ValueError("Operation conditioning schema mismatch")
            values=torch.tensor(op["values"])
            for key in op["affected_nodes"]:
                local[i,indexes[key]]+=values
                count[i,indexes[key]]+=1
    batch["node_wire_geometry"]=torch.cat((batch["node_wire_geometry"],local/count.clamp_min(1)),dim=-1)
    return batch


class WireGraphTransformer(PreviousTransformer):
    def __init__(self,config):
        super().__init__(config)
        self.node_wire_projection=nn.Linear(24+len(SEMANTIC_FEATURES)+len(EDIT_FEATURES),config.hidden,bias=False)
        nn.init.normal_(self.node_wire_projection.weight,std=.025)


def transfer(frozen,metadata):
    old,receipt=previous_transfer(frozen,metadata)
    torch.manual_seed(20261207)
    model=WireGraphTransformer(old.config)
    state=old.state_dict()
    state["node_wire_projection.weight"]=torch.cat((state["node_wire_projection.weight"],
        model.node_wire_projection.weight[:,-len(EDIT_FEATURES):].detach().clone()),dim=1)
    model.load_state_dict(state,strict=True)
    receipt.update(model_schema=MODEL_SCHEMA,parameters=sum(p.numel() for p in model.parameters()),
                   local_edit_initialization={"std":.025,"seed":20261207,"features":list(EDIT_FEATURES)})
    return model,receipt


def checkpoint(model,metadata,**evidence):
    return {"checkpoint_schema":CHECKPOINT_SCHEMA,"model_schema":MODEL_SCHEMA,"input_schema":SCHEMA,
            "attention_hops":2,"semantic_features":list(SEMANTIC_FEATURES),"edit_features":list(EDIT_FEATURES),
            "operation_regions":True,"metadata":metadata,"model_config":model.config.to_dict(),
            "state_dict":{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},**evidence}


def load_checkpoint(value):
    expected={"checkpoint_schema":CHECKPOINT_SCHEMA,"model_schema":MODEL_SCHEMA,"input_schema":SCHEMA,
              "attention_hops":2,"semantic_features":list(SEMANTIC_FEATURES),"edit_features":list(EDIT_FEATURES),
              "operation_regions":True}
    if any(value.get(k)!=v for k,v in expected.items()):
        raise ValueError("Incompatible source-conditioned checkpoint semantics")
    model=WireGraphTransformer(GraphTransformerConfig(**value["model_config"]))
    model.load_state_dict(value["state_dict"],strict=True)
    return model
