"""Hierarchical graph VAE for authentic observed architecture organization.

Every proposal score comes from a decoder head supervised on real source
graphs. There are no separate, untrained compiler-action heads. The executable
grammar and arithmetic contract live in architecture_graph, not this network.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn

from .model import DirectedMessageLayer


@dataclass
class ArchitectureModelConfig:
    node_kinds: int
    edge_kinds: int
    group_kinds: int
    features: int = 8
    conditions: int = 9
    hidden: int = 96
    global_latent: int = 32
    local_latent: int = 16
    layers: int = 2
    label_targets: int = 0

    def to_dict(self):
        return asdict(self)


def _positions(count, device):
    """Source-name-free continuous coordinates; no fixed maximum graph size."""
    x = torch.arange(count, device=device, dtype=torch.float32)
    normalized = x / max(1, count - 1)
    return torch.stack((normalized, torch.sin(x), torch.cos(x),
                        torch.sin(x / 8), torch.cos(x / 8), torch.log1p(x)), -1)


class HierarchicalArchitectureVAE(nn.Module):
    def __init__(self, config: ArchitectureModelConfig):
        super().__init__()
        self.config = config
        h = config.hidden
        self.node_types = nn.Embedding(config.node_kinds + 2, h)
        self.group_types = nn.Embedding(config.group_kinds + 2, h)
        self.edge_types = nn.Embedding(config.edge_kinds + 2, h)
        self.features = nn.Linear(2 * config.features, h)
        self.condition = nn.Sequential(nn.Linear(2 * config.conditions, h), nn.SiLU(), nn.Linear(h, h))
        self.edge_width = nn.Linear(1, h)
        self.local_layers = nn.ModuleList(DirectedMessageLayer(h) for _ in range(config.layers))
        self.group_layers = nn.ModuleList(DirectedMessageLayer(h) for _ in range(config.layers))
        self.group_count_embedding = nn.Linear(1, h)
        self.global_posterior = nn.Linear(3 * h, 2 * config.global_latent)
        self.local_posterior = nn.Linear(h + config.global_latent, 2 * config.local_latent)
        self.global_decode = nn.Sequential(nn.Linear(config.global_latent + h, h), nn.SiLU(), nn.Linear(h, h))
        self.group_decode = nn.Sequential(nn.Linear(config.local_latent + h + 6, h), nn.SiLU(), nn.Linear(h, h))
        self.node_decode = nn.Sequential(nn.Linear(h + 6, h), nn.SiLU(), nn.Linear(h, h))
        self.parent_query, self.parent_key = nn.Linear(h, h), nn.Linear(h, h)
        self.parent_norm = nn.LayerNorm(h)
        self.node_head = nn.Linear(h, config.node_kinds)
        self.feature_head = nn.Linear(h, config.features)
        self.group_head = nn.Linear(h, config.group_kinds)
        self.group_parent_query, self.group_parent_key = nn.Linear(h, h), nn.Linear(h, h)
        self.edge_pair = nn.Sequential(nn.Linear(3 * h, h), nn.SiLU())
        self.edge_presence_head = nn.Linear(h, 1)
        self.edge_kind_head = nn.Linear(h, config.edge_kinds)
        self.edge_width_head = nn.Linear(h, 1)
        # Counts are observed graph quantities, not invented schedule labels.
        self.count_head = nn.Linear(h, 3)
        self.label_head = nn.Linear(h, config.label_targets) if config.label_targets else None

    @staticmethod
    def _sample(mean, logvar, sample):
        return mean + torch.randn_like(mean) * (0.5 * logvar).exp() if sample else mean

    def encode(self, batch, sample=True):
        mask = batch["mask"].float()
        adjacency = batch["adjacency"] * mask[:, :, None] * mask[:, None, :]
        h = (self.node_types(batch["types"]) + self.features(batch["features"])) * mask[..., None]
        edge = self.edge_types(batch["edge_types"]) + self.edge_width(batch["edge_width"][..., None])
        for layer in self.local_layers:
            h = layer(h, adjacency, edge, mask)
        membership = batch["membership"] * mask[..., None]
        counts = membership.sum(1).clamp_min(1)
        group = torch.bmm(membership.transpose(1, 2), h) / counts[..., None]
        group += self.group_types(batch["group_types"]) + self.group_count_embedding(counts.log1p()[..., None])
        group_mask = batch["group_mask"].float()
        group_adjacency = torch.bmm(membership.transpose(1, 2), torch.bmm(adjacency, membership)).clamp_max(1)
        group_adjacency = torch.maximum(group_adjacency, batch["group_adjacency"])
        empty_edge = torch.zeros((*group_adjacency.shape, h.shape[-1]), device=h.device)
        for layer in self.group_layers:
            group = layer(group, group_adjacency, empty_edge, group_mask)
        mean = group.sum(1) / group_mask.sum(1, keepdim=True).clamp_min(1)
        maximum = group.masked_fill(~batch["group_mask"][..., None], -1e4).max(1).values
        condition = self.condition(batch["condition"])
        global_mean, global_logvar = self.global_posterior(torch.cat((mean, maximum, condition), -1)).chunk(2, -1)
        global_logvar = global_logvar.clamp(-8, 6)
        global_z = self._sample(global_mean, global_logvar, sample)
        local_mean, local_logvar = self.local_posterior(
            torch.cat((group, global_z[:, None, :].expand(-1, group.shape[1], -1)), -1)).chunk(2, -1)
        local_logvar = local_logvar.clamp(-8, 6)
        local_z = self._sample(local_mean, local_logvar, sample)
        return {"global_z": global_z, "local_z": local_z, "global_mean": global_mean,
                "global_logvar": global_logvar, "local_mean": local_mean, "local_logvar": local_logvar}

    def decode(self, global_z, local_z, condition, node_count, *, group_mask=None):
        batch, groups = local_z.shape[:2]
        context = self.global_decode(torch.cat((global_z, self.condition(condition)), -1))
        group = self.group_decode(torch.cat((local_z, context[:, None, :].expand(-1, groups, -1),
                                            _positions(groups, global_z.device)[None].expand(batch, -1, -1)), -1))
        node = self.node_decode(torch.cat((context[:, None, :].expand(-1, node_count, -1),
                                          _positions(node_count, global_z.device)[None].expand(batch, -1, -1)), -1))
        parent_logits = torch.bmm(self.parent_query(node), self.parent_key(group).transpose(1, 2)) / math.sqrt(self.config.hidden)
        if group_mask is not None:
            parent_logits = parent_logits.masked_fill(~group_mask[:, None, :], -1e4)
        # No teacher-forced parent lookup leaks the target into parent decoding.
        node = self.parent_norm(node + torch.bmm(parent_logits.softmax(-1), group))
        src = node[:, :, None, :].expand(-1, -1, node_count, -1)
        dst = node[:, None, :, :].expand(-1, node_count, -1, -1)
        pair = self.edge_pair(torch.cat((src, dst, src * dst), -1))
        result = {"node_logits": self.node_head(node), "feature_prediction": self.feature_head(node),
                  "parent_logits": parent_logits, "group_logits": self.group_head(group),
                  "group_parent_logits": torch.bmm(self.group_parent_query(group), self.group_parent_key(group).transpose(1, 2)) / math.sqrt(self.config.hidden),
                  "edge_presence_logits": self.edge_presence_head(pair).squeeze(-1),
                  "edge_kind_logits": self.edge_kind_head(pair),
                  "edge_width_prediction": self.edge_width_head(pair).squeeze(-1),
                  "log_count_prediction": self.count_head(context), "node_hidden": node, "group_hidden": group}
        if group_mask is not None:
            result["group_parent_logits"] = result["group_parent_logits"].masked_fill(~group_mask[:, None, :], -1e4)
        if self.label_head is not None:
            result["label_prediction"] = self.label_head(context)
        return result

    def forward(self, batch, sample=True):
        latent = self.encode(batch, sample=sample)
        return {**latent, **self.decode(latent["global_z"], latent["local_z"], batch["condition"],
                                       batch["types"].shape[1], group_mask=batch["group_mask"])}
