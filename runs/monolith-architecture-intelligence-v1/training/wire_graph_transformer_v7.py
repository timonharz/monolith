"""Versioned source semantics and local typed-edit inputs on the existing encoder."""
import torch
from torch import nn

from circuit_semantics_v4 import SEMANTIC_FEATURES, EDIT_FEATURES, SCHEMA
from graph_transformer import GraphTransformerConfig
from wire_graph_transformer_v6 import WireGraphTransformer as PreviousTransformer
from wire_graph_transformer_v6 import encode as previous_encode, transfer as previous_transfer, fit_metadata

MODEL_SCHEMA = "monolith-source-aware-transformer-v7"
CHECKPOINT_SCHEMA = "monolith-source-conditioned-checkpoint-v1"


def encode(records, metadata):
    if any(r["source_schema_version"] != SCHEMA for r in records):
        raise ValueError("Source-semantic inputs require the v4 graph schema")
    batch = previous_encode(records, metadata)
    b,n = batch["node_mask"].shape
    features = torch.zeros(b,n,len(SEMANTIC_FEATURES))
    edit_mask = torch.zeros(b,n)
    edits = torch.zeros(b,len(EDIT_FEATURES))
    for i,r in enumerate(records):
        if r["semantic_feature_names"] != list(SEMANTIC_FEATURES):
            raise ValueError("Primitive feature semantics changed")
        features[i,:len(r["nodes"])] = torch.tensor([x["semantic_features"] for x in r["nodes"]])
        edit = r.get("edit_condition")
        if edit:
            if edit["feature_names"] != list(EDIT_FEATURES):
                raise ValueError("Edit feature semantics changed")
            indexes = {x["id"]: j for j,x in enumerate(r["nodes"])}
            for key in edit["affected_nodes"]:
                edit_mask[i,indexes[key]] = 1
            edits[i] = torch.tensor(edit["values"])
    batch["node_wire_geometry"] = torch.cat((batch["node_wire_geometry"],features),dim=-1)
    batch["edit_mask"], batch["edit_features"] = edit_mask, edits
    return batch


class WireGraphTransformer(PreviousTransformer):
    def __init__(self, config):
        super().__init__(config)
        self.node_wire_projection = nn.Linear(24+len(SEMANTIC_FEATURES),config.hidden,bias=False)
        nn.init.normal_(self.node_wire_projection.weight,std=.025)
        self.edit_projection = nn.Linear(len(EDIT_FEATURES),2*config.hidden,bias=False)
        nn.init.normal_(self.edit_projection.weight,std=.025)

    def forward(self,batch):
        output = super().forward(batch)
        mask = batch["edit_mask"]*batch["node_mask"]
        local = (output["node_embedding"]*mask[...,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        graph = output["graph_embedding"]
        active = (mask.sum(1,keepdim=True)>0).float()
        difference = (local-graph[:,:self.config.hidden])*active
        output["local_embedding"] = local
        output["proposal_embedding"] = graph+.5*torch.cat((difference,difference),dim=-1)+self.edit_projection(batch["edit_features"])
        return output


def transfer(frozen,metadata):
    old,receipt = previous_transfer(frozen,metadata)
    torch.manual_seed(20261206)
    model = WireGraphTransformer(old.config)
    state = old.state_dict()
    state["node_wire_projection.weight"] = torch.cat((state["node_wire_projection.weight"],
        model.node_wire_projection.weight[:,24:].detach().clone()),dim=1)
    state["edit_projection.weight"] = model.edit_projection.weight.detach().clone()
    model.load_state_dict(state,strict=True)
    generator = torch.Generator(device="cpu").manual_seed(20261206)
    with torch.no_grad():
        # Distinguish newly visible input pins at initialization, rather than copying
        # the same old routing bias to every primitive operand.
        for label,index in metadata["edge_relations"].items():
            model.edge_bias.weight[index].add_(.05*torch.randn(model.config.heads,generator=generator))
    receipt.update(model_schema=MODEL_SCHEMA,parameters=sum(p.numel() for p in model.parameters()),
                   input_schema=SCHEMA,semantic_features=list(SEMANTIC_FEATURES),edit_features=list(EDIT_FEATURES),
                   semantic_initialization={"std":.025,"seed":20261206},
                   pin_bias_initialization={"std":.05,"seed":20261206})
    receipt["new_tensors"].append("edit_projection.weight")
    return model,receipt


def checkpoint(model,metadata,**evidence):
    return {"checkpoint_schema":CHECKPOINT_SCHEMA,"model_schema":MODEL_SCHEMA,"input_schema":SCHEMA,
            "attention_hops":2,"semantic_features":list(SEMANTIC_FEATURES),"edit_features":list(EDIT_FEATURES),
            "metadata":metadata,"model_config":model.config.to_dict(),
            "state_dict":{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},**evidence}


def load_checkpoint(value):
    expected={"checkpoint_schema":CHECKPOINT_SCHEMA,"model_schema":MODEL_SCHEMA,"input_schema":SCHEMA,
              "attention_hops":2,"semantic_features":list(SEMANTIC_FEATURES),"edit_features":list(EDIT_FEATURES)}
    if any(value.get(k)!=v for k,v in expected.items()):
        raise ValueError("Incompatible source-conditioned checkpoint semantics")
    model=WireGraphTransformer(GraphTransformerConfig(**value["model_config"]))
    model.load_state_dict(value["state_dict"],strict=True)
    return model
