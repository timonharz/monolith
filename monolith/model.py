"""Small, from-scratch conditional graph VAE for typed acyclic architectures.

The decoder predicts graph size, node types, attributes and edge distributions.
Sampling is grammar constrained: source/sink positions, DAG direction and port
compatibility are fixed by the schema; all internal nodes and chosen links are
sampled from learned logits. No architecture template is used during decoding.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F


ATTRIBUTE_NAMES = ("lanes", "precision", "capacity", "bandwidth")


@dataclass
class ModelConfig:
    max_nodes: int = 24
    hidden: int = 128
    latent: int = 64
    layers: int = 3
    condition_dim: int = 13

    def __post_init__(self) -> None:
        if self.max_nodes < 3 or min(self.hidden, self.latent, self.layers, self.condition_dim) < 1:
            raise ValueError("Model dimensions must be positive; max_nodes must be at least 3")

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


class DirectedMessageLayer(nn.Module):
    """Aggregate incoming and outgoing streams separately; preserve direction."""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.in_projection = nn.Linear(hidden, hidden)
        self.out_projection = nn.Linear(hidden, hidden)
        self.update = nn.Sequential(nn.Linear(3 * hidden, 2 * hidden), nn.SiLU(), nn.Linear(2 * hidden, hidden))
        self.norm = nn.LayerNorm(hidden)

    def forward(self, h: Tensor, adjacency: Tensor, edge_embeddings: Tensor, mask: Tensor) -> Tensor:
        incoming_degree = adjacency.sum(dim=1).unsqueeze(-1).clamp_min(1)
        outgoing_degree = adjacency.sum(dim=2).unsqueeze(-1).clamp_min(1)
        incoming = (torch.bmm(adjacency.transpose(1, 2), self.in_projection(h))
                    + (edge_embeddings * adjacency.unsqueeze(-1)).sum(dim=1)) / incoming_degree
        outgoing = (torch.bmm(adjacency, self.out_projection(h))
                    + (edge_embeddings * adjacency.unsqueeze(-1)).sum(dim=2)) / outgoing_degree
        return self.norm(h + self.update(torch.cat((h, incoming, outgoing), dim=-1))) * mask.unsqueeze(-1)


class GraphVAE(nn.Module):
    """Directed message passing encoder, slot decoder and graph-based predictor.

    ``batch`` contains ``types``, ``attrs`` in ATTRIBUTE_NAMES order,
    ``adjacency`` (source, destination), ``edge_bandwidth``, ``mask`` and ``size``.
    Padding's type index is ``len(node_types)``. Predictions are standardized
    log metrics in latency, energy, area order; scaling lives in the checkpoint.
    """

    def __init__(self, config: ModelConfig, node_types: Sequence[str], attr_values: Mapping[str, Sequence[int]]) -> None:
        super().__init__()
        self.config = config
        self.node_types = tuple(node_types)
        self.attr_values = {key: tuple(attr_values[key]) for key in ATTRIBUTE_NAMES}
        self.pad_index = len(self.node_types)
        h = config.hidden
        self.type_embedding = nn.Embedding(len(self.node_types) + 1, h, padding_idx=self.pad_index)
        self.attribute_embeddings = nn.ModuleDict({key: nn.Embedding(len(self.attr_values[key]), h) for key in ATTRIBUTE_NAMES})
        self.edge_embedding = nn.Embedding(len(self.attr_values["bandwidth"]), h)
        self.edge_kind_embedding = nn.Embedding(2, h)
        self.degree_embedding = nn.Linear(2, h)
        self.input_norm = nn.LayerNorm(h)
        self.message_layers = nn.ModuleList([DirectedMessageLayer(h) for _ in range(config.layers)])
        self.posterior = nn.Sequential(nn.Linear(2 * h + config.condition_dim, 2 * h), nn.SiLU(), nn.Linear(2 * h, 2 * config.latent))
        self.performance_predictor = nn.Sequential(
            nn.Linear(2 * h + config.condition_dim, 2 * h), nn.SiLU(),
            nn.Linear(2 * h, h), nn.SiLU(), nn.Linear(h, 3))
        self.decoder_context = nn.Sequential(
            nn.Linear(config.latent + config.condition_dim, 4 * h), nn.SiLU(),
            nn.Linear(4 * h, 4 * h), nn.SiLU(), nn.Linear(4 * h, h))
        self.positions = nn.Embedding(config.max_nodes, h)
        self.node_decoder = nn.Sequential(nn.Linear(2 * h, 2 * h), nn.SiLU(), nn.Linear(2 * h, h), nn.SiLU())
        self.size_head = nn.Linear(h, config.max_nodes - 2)
        self.type_head = nn.Linear(h, len(self.node_types))
        self.attribute_heads = nn.ModuleDict({key: nn.Linear(h, len(self.attr_values[key])) for key in ATTRIBUTE_NAMES})
        self.edge_decoder = nn.Sequential(nn.Linear(3 * h, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU())
        self.edge_head = nn.Linear(h, 1)
        self.edge_bandwidth_head = nn.Linear(h, len(self.attr_values["bandwidth"]))
        self.edge_kind_head = nn.Linear(h, 2)

    def encode_graph(self, batch: Mapping[str, Tensor]) -> Tensor:
        mask = batch["mask"].to(dtype=self.type_embedding.weight.dtype)
        adjacency = batch["adjacency"].to(dtype=mask.dtype) * mask.unsqueeze(1) * mask.unsqueeze(2)
        h = self.type_embedding(batch["types"])
        for index, key in enumerate(ATTRIBUTE_NAMES):
            h = h + self.attribute_embeddings[key](batch["attrs"][..., index])
        degree = torch.stack((adjacency.sum(1), adjacency.sum(2)), dim=-1)
        h = self.input_norm(h + self.degree_embedding(torch.log1p(degree))) * mask.unsqueeze(-1)
        edge_kinds = batch.get("edge_kind", torch.zeros_like(batch["edge_bandwidth"]))
        edge_embeddings = self.edge_embedding(batch["edge_bandwidth"]) + self.edge_kind_embedding(edge_kinds)
        for layer in self.message_layers:
            h = layer(h, adjacency, edge_embeddings, mask)
        mean = h.sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1)
        maximum = h.masked_fill(~batch["mask"].bool().unsqueeze(-1), -1e4).max(dim=1).values
        return torch.cat((mean, maximum), dim=-1)

    def encode(self, batch: Mapping[str, Tensor], condition: Tensor) -> tuple[Tensor, Tensor]:
        posterior = self.posterior(torch.cat((self.encode_graph(batch), condition), dim=-1))
        mu, logvar = posterior.chunk(2, dim=-1)
        return mu, logvar.clamp(-12, 8)

    def predict(self, batch: Mapping[str, Tensor], condition: Tensor) -> Tensor:
        """Predict from the actual candidate graph, not only its sampled latent."""
        return self.performance_predictor(torch.cat((self.encode_graph(batch), condition), dim=-1))

    def decode(self, z: Tensor, condition: Tensor) -> dict[str, Any]:
        context = self.decoder_context(torch.cat((z, condition), dim=-1))
        count = z.shape[0]
        positions = self.positions.weight.unsqueeze(0).expand(count, -1, -1)
        nodes = self.node_decoder(torch.cat((positions, context.unsqueeze(1).expand(-1, self.config.max_nodes, -1)), dim=-1))
        left = nodes.unsqueeze(2).expand(-1, -1, self.config.max_nodes, -1)
        right = nodes.unsqueeze(1).expand(-1, self.config.max_nodes, -1, -1)
        edges = self.edge_decoder(torch.cat((left, right, left * right), dim=-1))
        return {
            "size_logits": self.size_head(context),
            "type_logits": self.type_head(nodes),
            "attr_logits": {key: head(nodes) for key, head in self.attribute_heads.items()},
            "edge_logits": self.edge_head(edges).squeeze(-1),
            "edge_bandwidth_logits": self.edge_bandwidth_head(edges),
            "edge_kind_logits": self.edge_kind_head(edges),
        }

    def forward(self, batch: Mapping[str, Tensor], condition: Tensor) -> dict[str, Any]:
        encoded = self.encode_graph(batch)
        joint = torch.cat((encoded, condition), dim=-1)
        mu, logvar = self.posterior(joint).chunk(2, dim=-1)
        logvar = logvar.clamp(-12, 8)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if self.training else mu
        output = self.decode(z, condition)
        output.update(mu=mu, logvar=logvar, prediction=self.performance_predictor(joint))
        return output

    @torch.no_grad()
    def sample_graphs(self, condition: Tensor, temperature: float = 1.0, max_nodes: int | None = None) -> list[Any]:
        """Sample one graph per row, applying the schema as a decoding grammar.

        Edge decisions are drawn once in topological order. For each nonterminal
        data node a sampled parent is required; for each nonsink a sampled child
        is required. Remaining legal edges are Bernoulli draws. This ensures
        reachability without inserting a template or repairing a completed graph.
        Control nodes draw readiness edges, separately from data reachability.
        """
        from .graph import Architecture, Edge, Node, edge_allowed

        if temperature <= 0:
            raise ValueError("temperature must be positive")
        size_limit = min(max_nodes, self.config.max_nodes) if max_nodes is not None else self.config.max_nodes
        if size_limit < 3:
            raise ValueError("Decoder max_nodes must be at least 3")
        self.eval()
        z = torch.randn(condition.shape[0], self.config.latent, device=condition.device)
        output = self.decode(z, condition)
        # Sampling on CPU also works when the model is evaluated on MPS. The
        # caller seeds torch, so this retains deterministic sampling per device.
        output = {key: ({name: value.detach().cpu() for name, value in values.items()}
                        if isinstance(values, dict) else values.detach().cpu())
                  for key, values in output.items()}

        def draw(logits: Tensor, choices: Sequence[int] | None = None) -> int:
            if choices is None:
                choices = list(range(logits.numel()))
            if not choices:
                raise ValueError("Decoder grammar has no legal action")
            selected = logits[list(choices)].float() / temperature
            return int(choices[int(torch.multinomial(F.softmax(selected, dim=0), 1).item())])

        internal_types = [i for i, kind in enumerate(self.node_types) if kind not in ("io_in", "io_out")]
        graphs = []
        for row in range(condition.shape[0]):
            size = draw(output["size_logits"][row], list(range(size_limit - 2))) + 3
            kinds = ["io_in"] + [self.node_types[draw(output["type_logits"][row, index], internal_types)] for index in range(1, size - 1)] + ["io_out"]
            nodes = []
            for index, kind in enumerate(kinds):
                attributes = {}
                for name in ATTRIBUTE_NAMES:
                    choices = list(range(len(self.attr_values[name])))
                    if name == "capacity":
                        choices = [j for j, value in enumerate(self.attr_values[name]) if (value > 0) == (kind in ("register", "scratchpad"))]
                    value_index = draw(output["attr_logits"][name][row, index], choices)
                    attributes[name] = self.attr_values[name][value_index]
                nodes.append(Node(index, kind, attributes))

            # Required links are sampled directly from learned edge logits before
            # optional links. All data nodes remain on input-to-output paths.
            selected_edges: dict[tuple[int, int], str] = {}
            data_nodes = [index for index, kind in enumerate(kinds) if kind != "control"]
            edge_logits = output["edge_logits"][row]
            for dst in data_nodes[1:]:
                choices = [src for src in data_nodes if src < dst and edge_allowed(kinds[src], kinds[dst], "data")]
                src = draw(edge_logits[:, dst], choices)
                selected_edges[(src, dst)] = "data"
            for src in data_nodes[:-1]:
                if not any(edge_src == src and kind == "data" for (edge_src, _), kind in selected_edges.items()):
                    choices = [dst for dst in data_nodes if dst > src and edge_allowed(kinds[src], kinds[dst], "data")]
                    dst = draw(edge_logits[src], choices)
                    selected_edges[(src, dst)] = "data"
            for index, kind in enumerate(kinds):
                if kind == "control":
                    parent = draw(edge_logits[:, index], [src for src in range(index) if edge_allowed(kinds[src], kind, "control")])
                    child = draw(edge_logits[index], [dst for dst in range(index + 1, size) if edge_allowed(kind, kinds[dst], "control")])
                    selected_edges[(parent, index)] = "control"
                    selected_edges[(index, child)] = "control"
            for src in range(size):
                for dst in range(src + 1, size):
                    if (src, dst) in selected_edges:
                        continue
                    allowed_kinds = [i for i, kind in enumerate(("data", "control")) if edge_allowed(kinds[src], kinds[dst], kind)]
                    if not allowed_kinds:
                        continue
                    if torch.rand(()).item() < torch.sigmoid(edge_logits[src, dst] / temperature).item():
                        edge_kind = ("data", "control")[draw(output["edge_kind_logits"][row, src, dst], allowed_kinds)]
                        selected_edges[(src, dst)] = edge_kind
            edges = []
            for (src, dst), edge_kind in sorted(selected_edges.items()):
                bandwidth_index = draw(output["edge_bandwidth_logits"][row, src, dst])
                edges.append(Edge(src, dst, self.attr_values["bandwidth"][bandwidth_index], edge_kind))
            graphs.append(Architecture(nodes, edges, metadata={"generator": "monolith-v0", "decoder": "constrained_stochastic", "repair": False}))
        return graphs
