"""Compact masked graph completion over authentic RTL cell graphs.

This model reuses Monolith's directed message passing, but does not pretend that
RTL cells are the primitive architectures or acyclic graphs of the v0 model.
The decoder proposes local cell types and input drivers; it is not a processor
compiler or a claim that a generated edit preserves the source's function.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn

from .model import DirectedMessageLayer


@dataclass
class RealModelConfig:
    cell_types: int
    port_roles: int
    hidden: int = 128
    layers: int = 3
    node_features: int = 5
    label_targets: int = 0

    def to_dict(self):
        return asdict(self)


class RealMaskedGraphModel(nn.Module):
    def __init__(self, config: RealModelConfig):
        super().__init__()
        self.config = config
        h = config.hidden
        self.unknown_type = config.cell_types
        self.mask_type = config.cell_types + 1
        self.padding_type = config.cell_types + 2
        self.types = nn.Embedding(config.cell_types + 3, h, padding_idx=self.padding_type)
        self.features = nn.Sequential(nn.Linear(config.node_features, h), nn.SiLU(), nn.Linear(h, h))
        self.degrees = nn.Linear(2, h)
        self.edge_width = nn.Linear(1, h)
        self.src_ports = nn.Embedding(config.port_roles + 1, h)
        self.dst_ports = nn.Embedding(config.port_roles + 1, h)
        self.input_norm = nn.LayerNorm(h)
        self.message_layers = nn.ModuleList(DirectedMessageLayer(h) for _ in range(config.layers))
        self.type_head = nn.Sequential(nn.Linear(h, h), nn.SiLU(), nn.Linear(h, config.cell_types))
        self.source_head = nn.Sequential(nn.Linear(4 * h, h), nn.SiLU(), nn.Linear(h, 1))
        self.label_head = (nn.Sequential(nn.Linear(2 * h, h), nn.SiLU(), nn.Linear(h, config.label_targets))
                           if config.label_targets else None)

    def encode(self, batch):
        mask = batch["mask"].float()
        adjacency = batch["adjacency"] * mask[:, :, None] * mask[:, None, :]
        degrees = torch.stack((adjacency.sum(1), adjacency.sum(2)), -1)
        h = self.input_norm(self.types(batch["types"]) + self.features(batch["features"])
                            + self.degrees(torch.log1p(degrees))) * mask[:, :, None]
        edges = (self.edge_width(batch["edge_width"][..., None])
                 + self.src_ports(batch["src_ports"]) + self.dst_ports(batch["dst_ports"]))
        edges = edges * batch["edge_feature_mask"][..., None]
        for layer in self.message_layers:
            h = layer(h, adjacency, edges, mask)
        return h

    def forward(self, batch):
        h = self.encode(batch)
        output = {"type_logits": self.type_head(h), "hidden": h}
        if self.label_head is not None:
            mask = batch["mask"].float()
            mean = h.sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
            maximum = h.masked_fill(~batch["mask"][..., None], -1e4).max(1).values
            output["label_prediction"] = self.label_head(torch.cat((mean, maximum), -1))
        return output

    def source_logits(self, hidden, target_nodes, port_roles, mask):
        rows = torch.arange(len(hidden), device=hidden.device)
        destination = hidden[rows, target_nodes].unsqueeze(1).expand_as(hidden)
        role = self.dst_ports(port_roles).unsqueeze(1).expand_as(hidden)
        logits = self.source_head(torch.cat((hidden, destination, hidden * destination, role), -1)).squeeze(-1)
        return logits.masked_fill(~mask, -1e4)
