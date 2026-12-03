"""Preserve primitive neighborhoods with two-hop attention and global module context."""
from collections import defaultdict

import numpy as np
import torch
from torch import nn

from circuit_graph import geometry
from wire_graph_transformer_v4 import fit_metadata
from wire_graph_transformer_v4 import transfer as previous_transfer
from wire_graph_transformer_v2 import encode as previous_encode
from wire_graph_transformer import WireGraphTransformer as PreviousTransformer


def encode(records, metadata):
    batch = previous_encode(records, metadata)
    maximum = batch["node_mask"].shape[1]
    values = np.zeros((len(records), maximum, 24), dtype=np.float32)
    for row_index, record in enumerate(records):
        indexes = {node["id"]: i for i, node in enumerate(record["nodes"])}
        incoming, outgoing = defaultdict(list), defaultdict(list)
        for edge in record["edges"]:
            feature = geometry(edge["connections"])
            outgoing[edge["src"]].append(feature)
            incoming[edge["dst"]].append(feature)
        for node, index in indexes.items():
            for direction, observations in enumerate((incoming[node], outgoing[node])):
                if observations:
                    start = 6 * direction
                    values[row_index, index, start:start+6] = np.mean(observations, axis=0)
                    values[row_index, index, 12+start:18+start] = 1
    batch["node_wire_geometry"] = torch.from_numpy(values)
    return batch


class WireGraphTransformer(PreviousTransformer):
    def __init__(self, config):
        super().__init__(config)
        self.node_wire_projection = nn.Linear(24, config.hidden, bias=False)
        nn.init.normal_(self.node_wire_projection.weight, std=.1)

    def forward(self, batch):
        valid = batch["node_mask"]
        condition = self.condition(torch.cat((batch["condition"], batch["condition_mask"]), dim=-1))
        node = (
            self.node_kind(batch["node_kind"])
            + self.node_role(batch["node_role"])
            + self.node_features(torch.cat((batch["features"], batch["feature_mask"]), dim=-1))
            + self.in_degree(batch["in_degree"].clamp_max(64))
            + self.out_degree(batch["out_degree"].clamp_max(64))
            + condition[:, None, :]
            + self.node_wire_projection(batch["node_wire_geometry"])
        )
        node = node * valid[..., None]
        relation_bias = self.edge_bias(batch["edge_relation"]).permute(0, 3, 1, 2)
        relation_bias = relation_bias * (batch["edge_relation"] != 0)[:, None]
        node_bias = relation_bias + self.distance_bias(batch["node_distance"]).permute(0, 3, 1, 2)
        node_bias = node_bias + self.wire_projection(batch["wire_geometry"]).permute(0, 3, 1, 2)
        node_bias = node_bias.masked_fill(batch["node_distance"][:, None] > 2, -10000.0)
        for block in self.node_blocks:
            node = block(node, node_bias, valid)
        membership = batch["membership"] * valid[:, :, None]
        group_mask = batch["group_mask"]
        group_counts = membership.sum(dim=1).clamp_min(1.0)
        group = torch.bmm(membership.transpose(1, 2), node) / group_counts[..., None]
        group = group + self.group_kind(batch["group_kind"])
        group = group + self.group_size(torch.log1p(group_counts)[..., None])
        group = group + condition[:, None, :]
        group = group * group_mask[..., None]
        group_bias = (
            self.group_edge_bias(batch["group_relation"]).permute(0, 3, 1, 2)
            + self.group_distance_bias(batch["group_distance"]).permute(0, 3, 1, 2)
        )
        for block in self.group_blocks:
            group = block(group, group_bias, group_mask)
        node_group = torch.bmm(membership, group)
        node = self.node_group_norm(node + node_group) * valid[..., None]
        node_mean = node.sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        group_mean = group.sum(1) / group_mask.sum(1, keepdim=True).clamp_min(1)
        output = {
            "node_kind_logits": self.node_kind_head(node),
            "feature_prediction": self.feature_head(node),
            "node_embedding": node,
            "group_embedding": group,
            "graph_embedding": torch.cat((node_mean, group_mean), dim=-1),
        }
        if self.performance_head is not None:
            output["performance_prediction"] = self.performance_head(output["graph_embedding"])
        if self.edit_head is not None:
            output["edit_logits"] = self.edit_head(node)
        return output


def transfer(frozen, metadata):
    old, receipt = previous_transfer(frozen, metadata)
    torch.manual_seed(20261205)
    model = WireGraphTransformer(old.config)
    missing, extra = model.load_state_dict(old.state_dict(), strict=False)
    if missing != ["node_wire_projection.weight"] or extra:
        raise ValueError("Unexpected checkpoint compatibility difference")
    receipt["attention_hops"] = 2
    receipt["model_schema"] = "monolith-source-aware-transformer-v6"
    receipt["new_tensors"].append("node_wire_projection.weight")
    receipt["node_wire_initialization"] = {"std": .1, "seed": 20261205, "dimensions": 24}
    receipt["parameters"] = sum(p.numel() for p in model.parameters())
    return model, receipt
