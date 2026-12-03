"""Scalable hierarchical, relation-aware Graph Transformer for authentic RTL.

Six attention blocks are split across physical-node and module/group graphs.
Pairwise graph-distance and typed edge biases make connectivity visible to the
attention layers. Optional measurement and edit heads are available when
audited labels/actions exist; the current source-only pilot leaves both off.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn


@dataclass
class GraphTransformerConfig:
    node_kinds: int
    node_roles: int
    edge_relations: int
    group_kinds: int
    feature_count: int = 10
    condition_count: int = 8
    hidden: int = 256
    heads: int = 8
    feedforward: int = 1280
    node_layers: int = 4
    group_layers: int = 2
    dropout: float = 0.1
    performance_targets: int = 0
    edit_kinds: int = 0

    def to_dict(self):
        return asdict(self)


class GraphTransformerBlock(nn.Module):
    """Pre-norm full attention with per-head structural and relation biases."""

    def __init__(self, hidden: int, heads: int, feedforward: int, dropout: float):
        super().__init__()
        if hidden % heads:
            raise ValueError("hidden must be divisible by heads")
        self.hidden, self.heads, self.head_dim = hidden, heads, hidden // heads
        self.qkv = nn.Linear(hidden, 3 * hidden)
        self.output = nn.Linear(hidden, hidden)
        self.norm_attention = nn.LayerNorm(hidden)
        self.norm_ffn = nn.LayerNorm(hidden)
        self.ffn = nn.Sequential(nn.Linear(hidden, feedforward), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(feedforward, hidden))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, bias, valid_mask):
        batch, length, _ = x.shape
        qkv = self.qkv(self.norm_attention(x)).view(
            batch, length, 3, self.heads, self.head_dim
        ).permute(2, 0, 3, 1, 4)
        query, key, value = qkv.unbind(0)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores + bias
        scores = scores.masked_fill(~valid_mask[:, None, None, :], -1e4)
        weights = torch.softmax(scores, dim=-1)
        attended = torch.matmul(weights, value).transpose(1, 2).reshape(batch, length, self.hidden)
        x = x + self.dropout(self.output(attended))
        x = x + self.dropout(self.ffn(self.norm_ffn(x)))
        return x * valid_mask[..., None]


class HierarchicalGraphTransformer(nn.Module):
    """Universal typed graph encoder with masked reconstruction and future heads."""

    def __init__(self, config: GraphTransformerConfig):
        super().__init__()
        self.config = config
        h, heads = config.hidden, config.heads
        # IDs: zero is unknown/padding; the final node-kind ID is the mask token.
        self.mask_kind_id = config.node_kinds + 1
        self.node_kind = nn.Embedding(config.node_kinds + 2, h, padding_idx=0)
        self.node_role = nn.Embedding(config.node_roles + 1, h, padding_idx=0)
        self.group_kind = nn.Embedding(config.group_kinds + 1, h, padding_idx=0)
        self.edge_bias = nn.Embedding(config.edge_relations + 1, heads, padding_idx=0)
        self.group_edge_bias = nn.Embedding(4, heads, padding_idx=0)
        self.distance_bias = nn.Embedding(9, heads)
        self.group_distance_bias = nn.Embedding(9, heads)
        self.in_degree = nn.Embedding(65, h)
        self.out_degree = nn.Embedding(65, h)
        self.node_features = nn.Sequential(nn.Linear(2 * config.feature_count, h), nn.GELU(), nn.Linear(h, h))
        self.group_size = nn.Linear(1, h)
        self.condition = nn.Sequential(nn.Linear(2 * config.condition_count, h), nn.GELU(), nn.Linear(h, h))
        self.node_blocks = nn.ModuleList(
            GraphTransformerBlock(h, heads, config.feedforward, config.dropout)
            for _ in range(config.node_layers)
        )
        self.group_blocks = nn.ModuleList(
            GraphTransformerBlock(h, heads, config.feedforward, config.dropout)
            for _ in range(config.group_layers)
        )
        self.node_group_norm = nn.LayerNorm(h)
        self.node_kind_head = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Linear(h, config.node_kinds + 1))
        self.feature_head = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Linear(h, config.feature_count))
        self.performance_head = (nn.Sequential(nn.Linear(2 * h, h), nn.GELU(),
                                                nn.Linear(h, config.performance_targets))
                                 if config.performance_targets else None)
        self.edit_head = (nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Linear(h, config.edit_kinds))
                          if config.edit_kinds else None)

    @staticmethod
    def parameter_count(model: nn.Module) -> int:
        return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

    def forward(self, batch):
        valid = batch["node_mask"]
        condition = self.condition(torch.cat((batch["condition"], batch["condition_mask"]), dim=-1))
        node = (self.node_kind(batch["node_kind"]) + self.node_role(batch["node_role"])
                + self.node_features(torch.cat((batch["features"], batch["feature_mask"]), dim=-1))
                + self.in_degree(batch["in_degree"].clamp_max(64))
                + self.out_degree(batch["out_degree"].clamp_max(64))
                + condition[:, None, :])
        node = node * valid[..., None]
        relation_bias = self.edge_bias(batch["edge_relation"]).permute(0, 3, 1, 2)
        relation_bias = relation_bias * (batch["edge_relation"] != 0)[:, None]
        node_bias = relation_bias + self.distance_bias(batch["node_distance"]).permute(0, 3, 1, 2)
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
        group_bias = (self.group_edge_bias(batch["group_relation"]).permute(0, 3, 1, 2)
                      + self.group_distance_bias(batch["group_distance"]).permute(0, 3, 1, 2))
        for block in self.group_blocks:
            group = block(group, group_bias, group_mask)

        node_group = torch.bmm(membership, group)
        node = self.node_group_norm(node + node_group) * valid[..., None]
        node_logits = self.node_kind_head(node)
        feature_prediction = self.feature_head(node)
        node_mean = node.sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        group_mean = group.sum(1) / group_mask.sum(1, keepdim=True).clamp_min(1)
        output = {"node_kind_logits": node_logits, "feature_prediction": feature_prediction,
                  "node_embedding": node, "group_embedding": group,
                  "graph_embedding": torch.cat((node_mean, group_mean), dim=-1)}
        if self.performance_head is not None:
            output["performance_prediction"] = self.performance_head(output["graph_embedding"])
        if self.edit_head is not None:
            output["edit_logits"] = self.edit_head(node)
        return output
