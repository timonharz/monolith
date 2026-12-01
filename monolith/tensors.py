"""Padded graph tensors and training-only fitted normalization."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch

from .graph import Architecture, ATTR_VALUES, NODE_TYPES, canonical_order
from .workload import ResourceBudget, Workload

ATTR_NAMES = ("lanes", "precision", "capacity", "bandwidth")
TARGET_NAMES = ("latency", "energy", "area")


@dataclass
class Normalizer:
    mean: list[float]
    std: list[float]
    log: bool = False
    fit_count: int = 0
    fit_split: str = "train"

    @classmethod
    def fit(cls, values: np.ndarray, *, log: bool = False) -> "Normalizer":
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 2 or len(values) == 0 or not np.isfinite(values).all():
            raise ValueError("Normalizer requires a nonempty finite training matrix")
        if log:
            if (values < 0).any():
                raise ValueError("Log-normalized targets must be nonnegative")
            values = np.log1p(values)
        deviation = values.std(0)
        # A constant training feature has no empirical scale. Unit scale avoids
        # million-fold amplification when a held-out size or resource differs.
        deviation = np.where(deviation < 1e-6, 1.0, deviation)
        return cls(values.mean(0).tolist(), deviation.tolist(), log, len(values))

    def transform(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        if self.log:
            values = np.log1p(values)
        return ((values - np.asarray(self.mean)) / np.asarray(self.std)).astype(np.float32)

    def inverse(self, values: np.ndarray) -> np.ndarray:
        result = np.asarray(values, dtype=np.float64) * np.asarray(self.std) + np.asarray(self.mean)
        if self.log:
            # Overflow guards protect reporting from an untrained predictor. This
            # is numerical clipping, never a replacement for evaluator ranking.
            result = np.expm1(np.clip(result, 0, 40))
        return result

    def to_dict(self) -> dict[str, Any]:
        return dict(mean=self.mean, std=self.std, log=self.log, fit_count=self.fit_count, fit_split=self.fit_split)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Normalizer":
        return cls(**data)


def condition_features(workload: Workload, budget: ResourceBudget, objective: str) -> list[float]:
    if objective not in ("latency", "energy"):
        raise ValueError("objective must be latency or energy")
    return [*workload.features(), math.log1p(budget.max_area), budget.max_nodes / 24.0,
            math.log1p(budget.offchip_bandwidth), float(objective == "latency"), float(objective == "energy")]


def tensorize_graphs(graphs: list[Architecture], max_nodes: int = 24) -> dict[str, torch.Tensor]:
    """Encode a consistent topological ordering; padding is never a real node."""
    count = len(graphs)
    types = torch.full((count, max_nodes), len(NODE_TYPES), dtype=torch.long)
    attrs = torch.zeros(count, max_nodes, len(ATTR_NAMES), dtype=torch.long)
    adjacency = torch.zeros(count, max_nodes, max_nodes, dtype=torch.float32)
    edge_bandwidth = torch.zeros(count, max_nodes, max_nodes, dtype=torch.long)
    edge_kind = torch.zeros(count, max_nodes, max_nodes, dtype=torch.long)
    mask = torch.zeros(count, max_nodes, dtype=torch.bool)
    sizes = torch.zeros(count, dtype=torch.long)
    for row, original in enumerate(graphs):
        graph = canonical_order(original)
        size = len(graph.nodes)
        if not 3 <= size <= max_nodes:
            raise ValueError(f"Graph has {size} nodes; model supports 3..{max_nodes}")
        sizes[row] = size
        mask[row, :size] = True
        for node in graph.nodes:
            types[row, node.id] = NODE_TYPES.index(node.kind)
            for column, name in enumerate(ATTR_NAMES):
                attrs[row, node.id, column] = ATTR_VALUES[name].index(node.attrs[name])
        for edge in graph.edges:
            adjacency[row, edge.src, edge.dst] = 1.0
            edge_bandwidth[row, edge.src, edge.dst] = ATTR_VALUES["bandwidth"].index(edge.bandwidth)
            edge_kind[row, edge.src, edge.dst] = ("data", "control").index(edge.kind)
    return dict(types=types, attrs=attrs, adjacency=adjacency,
                edge_bandwidth=edge_bandwidth, edge_kind=edge_kind, mask=mask, size=sizes)


def record_arrays(records: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    conditions, targets = [], []
    for record in records:
        workload = Workload.from_dict(record["workload"])
        budget = ResourceBudget.from_dict(record["budget"])
        condition = record.get("condition", {})
        objective = condition.get("objective", "latency") if isinstance(condition, dict) else str(condition)
        conditions.append(condition_features(workload, budget, objective))
        targets.append([record["evaluation"][key] for key in TARGET_NAMES])
    return np.asarray(conditions, dtype=np.float64), np.asarray(targets, dtype=np.float64)


class RecordDataset(torch.utils.data.Dataset):
    def __init__(self, records: list[dict], max_nodes: int, condition_normalizer: Normalizer,
                 target_normalizer: Normalizer):
        self.graphs = tensorize_graphs([Architecture.from_dict(r["architecture"]) for r in records], max_nodes)
        conditions, targets = record_arrays(records)
        self.conditions = torch.from_numpy(condition_normalizer.transform(conditions))
        self.targets = torch.from_numpy(target_normalizer.transform(targets))

    def __len__(self) -> int:
        return len(self.conditions)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {**{key: value[index] for key, value in self.graphs.items()},
                "condition": self.conditions[index], "target": self.targets[index]}
