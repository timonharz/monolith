"""Architecture-independent workloads and resource constraints."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

WORKLOAD_TYPES = ("matmul", "elementwise", "reduction")


@dataclass(frozen=True)
class Workload:
    kind: str = "matmul"
    m: int = 64
    n: int = 64
    k: int = 64
    size: int = 4096
    precision: int = 32

    def __post_init__(self) -> None:
        aliases = {"vector": "elementwise", "reduce": "reduction"}
        object.__setattr__(self, "kind", aliases.get(self.kind, self.kind))
        if self.kind not in WORKLOAD_TYPES:
            raise ValueError(f"Unknown workload {self.kind!r}; choose from {WORKLOAD_TYPES}")
        for name in ("m", "n", "k", "size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"Workload {name} must be a positive integer")
        if not isinstance(self.precision, int) or isinstance(self.precision, bool) or self.precision not in (8, 16, 32):
            raise ValueError("Workload precision must be 8, 16 or 32 bits")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> Workload:
        return cls(**value)

    def features(self) -> list[float]:
        """Eight fixed features: type one-hot, log dimensions, precision.

        Irrelevant dimensions are zeroed so different unused CLI defaults do not
        change a workload's conditioning. Train-fitted normalization is separate.
        """
        dimensions = (self.m, self.n, self.k, 1) if self.kind == "matmul" else (1, 1, 1, self.size)
        return [float(self.kind == kind) for kind in WORKLOAD_TYPES] + [math.log2(v) / 16.0 for v in dimensions] + [self.precision / 32.0]

    def operation_count(self) -> int:
        if self.kind == "matmul":
            return 2 * self.m * self.n * self.k
        return self.size if self.kind == "elementwise" else max(0, self.size - 1)

    def input_bytes(self) -> int:
        elements = self.m * self.k + self.k * self.n if self.kind == "matmul" else self.size * (2 if self.kind == "elementwise" else 1)
        return elements * (self.precision // 8)

    def output_bytes(self) -> int:
        elements = self.m * self.n if self.kind == "matmul" else self.size if self.kind == "elementwise" else 1
        return elements * (self.precision // 8)


@dataclass(frozen=True)
class ResourceBudget:
    max_area: float = 10000.0
    max_nodes: int = 24
    offchip_bandwidth: float = 32.0

    def __post_init__(self) -> None:
        for name in ("max_area", "offchip_bandwidth"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Budget {name} must be finite and positive")
        if isinstance(self.max_nodes, bool) or not isinstance(self.max_nodes, int) or self.max_nodes < 2:
            raise ValueError("Budget max_nodes must be an integer of at least 2")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> ResourceBudget:
        return cls(**value)
