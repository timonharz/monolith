"""Small multi-objective ranking head over frozen Monolith graph embeddings.

The existing Graph Transformer remains the structural encoder. This module
scores each candidate graph under the same functional/technology context and
returns a separate pairwise margin for every hardware objective. It never
collapses area, timing, latency, initiation interval, and throughput into one
weighted target.
"""
from __future__ import annotations

import torch
from torch import nn


OBJECTIVES = (
    "mapped_area_library_units_after_buffer_repair",
    "minimum_period_ns",
    "mean_latency_ns",
    "mean_initiation_interval_cycles",
    "mean_sustained_operations_per_second",
)


class PairwiseArchitectureRanker(nn.Module):
    """Score graph A relative to graph B for each separate objective.

    A positive returned margin means A is predicted preferable. Labels must
    already encode each objective's direction (lower area/delay/latency/II or
    higher throughput is preferable).
    """

    def __init__(self, graph_embedding_dim: int, context_dim: int,
                 hidden_dim: int = 128, objective_count: int = len(OBJECTIVES),
                 dropout: float = 0.0) -> None:
        super().__init__()
        if min(graph_embedding_dim, context_dim, hidden_dim, objective_count) <= 0:
            raise ValueError("All ranker dimensions must be positive")
        self.graph_embedding_dim = graph_embedding_dim
        self.context_dim = context_dim
        self.objective_count = objective_count
        self.scorer = nn.Sequential(
            nn.Linear(graph_embedding_dim + context_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, objective_count),
        )

    def forward(self, graph_a: torch.Tensor, graph_b: torch.Tensor,
                common_context: torch.Tensor) -> torch.Tensor:
        if graph_a.shape != graph_b.shape:
            raise ValueError("Candidate graph embedding batches must have matching shapes")
        if graph_a.ndim != 2 or common_context.ndim != 2:
            raise ValueError("Expected [batch, feature] graph and context tensors")
        if graph_a.shape[0] != common_context.shape[0]:
            raise ValueError("Each pair must receive exactly one shared context vector")
        if graph_a.shape[1] != self.graph_embedding_dim:
            raise ValueError("Graph embedding width differs from the configured encoder output")
        if common_context.shape[1] != self.context_dim:
            raise ValueError("Context width differs from the configured timing/specification fields")
        score_a = self.scorer(torch.cat((graph_a, common_context), dim=-1))
        score_b = self.scorer(torch.cat((graph_b, common_context), dim=-1))
        return score_a - score_b
