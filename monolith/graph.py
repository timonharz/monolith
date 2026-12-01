"""Typed, directed hardware graphs and identity independent of node numbering.

Data ports carry ordered numeric tile streams at a workload-selected precision.
An edge's bandwidth is bytes/cycle. All arithmetic components accept numeric
tiles; scalar/vector provide elementwise operations, mac/matrix also multiply
accumulate, and reduction performs associative accumulation. Transport components
forward streams; register/scratchpad retain bytes. Control ports carry readiness
tokens, never numeric operands. A graph describes resources and routes, not the
workload program: structural validation does not establish executability.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Iterable

import networkx as nx


SCHEMA_VERSION = "monolith-graph-v0"
NODE_TYPES = (
    "io_in", "io_out", "scalar", "vector", "mac", "matrix", "reduction",
    "register", "scratchpad", "router", "transfer", "control",
)
ATTR_VALUES = {
    "lanes": (1, 2, 4, 8, 16, 32, 64),
    "precision": (8, 16, 32),
    "capacity": (0, 64, 256, 1024, 4096, 16384, 65536, 262144, 1048576),
    "bandwidth": (1, 2, 4, 8, 16, 32, 64, 128, 256),
}
MEMORY_TYPES = frozenset({"register", "scratchpad"})
COMPUTE_TYPES = frozenset({"scalar", "vector", "mac", "matrix", "reduction"})
TRANSPORT_TYPES = frozenset({"register", "scratchpad", "router", "transfer"})
EDGE_TYPES = ("data", "control")


def default_attrs(kind: str) -> dict[str, int]:
    """Return a fresh attribute dictionary (capacity bytes, bandwidth bytes/cycle)."""
    return {
        "lanes": 8 if kind in {"vector", "mac", "matrix", "reduction"} else 1,
        "precision": 32,
        "capacity": 16384 if kind == "scratchpad" else 256 if kind == "register" else 0,
        "bandwidth": 16,
    }


def edge_allowed(src_kind: str, dst_kind: str, edge_kind: str = "data") -> bool:
    """Port type compatibility; readiness and numeric data are distinct channels."""
    if src_kind not in NODE_TYPES or dst_kind not in NODE_TYPES:
        return False
    if src_kind == "io_out" or dst_kind == "io_in":
        return False
    if edge_kind == "control":
        return True
    return edge_kind == "data" and "control" not in (src_kind, dst_kind)


def port_schema() -> dict[str, dict[str, Any]]:
    """Serializable vocabulary saved alongside model checkpoints."""
    return {
        kind: {
            "data_in": kind not in {"io_in", "control"},
            "data_out": kind not in {"io_out", "control"},
            "control_in": kind != "io_in",
            "control_out": kind != "io_out",
            "data_payload": "numeric_tile",
            "control_payload": "readiness_token",
        }
        for kind in NODE_TYPES
    }


@dataclass
class Node:
    id: int
    kind: str
    attrs: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.attrs = {**default_attrs(self.kind), **self.attrs}

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "kind": self.kind, "attrs": dict(sorted(self.attrs.items()))}


@dataclass
class Edge:
    src: int
    dst: int
    bandwidth: int = 16
    kind: str = "data"

    def to_dict(self) -> dict[str, Any]:
        return {"src": self.src, "dst": self.dst, "bandwidth": self.bandwidth, "kind": self.kind}


@dataclass
class Architecture:
    nodes: list[Node]
    edges: list[Edge]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "nodes": [node.to_dict() for node in sorted(self.nodes, key=lambda n: n.id)],
            "edges": [edge.to_dict() for edge in sorted(self.edges, key=lambda e: (e.src, e.dst, e.kind, e.bandwidth))],
            "metadata": copy.deepcopy(self.metadata),
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> Architecture:
        version = value.get("schema_version", SCHEMA_VERSION)
        if version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported graph schema {version!r}; expected {SCHEMA_VERSION}")
        return cls(
            [Node(**node) for node in value["nodes"]],
            [Edge(**edge) for edge in value["edges"]],
            copy.deepcopy(value.get("metadata", {})),
        )

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, indent=indent, allow_nan=False)

    @classmethod
    def from_json(cls, value: str) -> Architecture:
        return cls.from_dict(json.loads(value))

    def to_networkx(self) -> nx.DiGraph:
        result = nx.DiGraph()
        for node in self.nodes:
            result.add_node(node.id, kind=node.kind, attrs=copy.deepcopy(node.attrs))
        for edge in self.edges:
            result.add_edge(edge.src, edge.dst, kind=edge.kind, bandwidth=edge.bandwidth)
        return result


def validate_graph(graph: Architecture, max_nodes: int = 24) -> list[str]:
    """Check syntax, ports and acyclic dataflow; not workload or area feasibility."""
    errors: list[str] = []
    if not 2 <= len(graph.nodes) <= max_nodes:
        errors.append(f"node count {len(graph.nodes)} outside [2, {max_nodes}]")
    ids = [node.id for node in graph.nodes]
    if any(not isinstance(node_id, int) or isinstance(node_id, bool) for node_id in ids):
        errors.append("node IDs must be integers")
    if len(set(ids)) != len(ids):
        errors.append("node IDs must be unique")
    by_id = {node.id: node for node in graph.nodes}
    for node in graph.nodes:
        if node.kind not in NODE_TYPES:
            errors.append(f"node {node.id}: unknown type {node.kind!r}")
        for name, value in node.attrs.items():
            if name not in ATTR_VALUES:
                errors.append(f"node {node.id}: unknown attribute {name!r}")
            elif isinstance(value, bool) or not isinstance(value, int) or value not in ATTR_VALUES[name]:
                errors.append(f"node {node.id}: {name}={value!r} not in bounded vocabulary")
        capacity = node.attrs.get("capacity", 0)
        if node.kind in MEMORY_TYPES and capacity <= 0:
            errors.append(f"node {node.id}: storage capacity must be positive")
        if node.kind not in MEMORY_TYPES and capacity != 0:
            errors.append(f"node {node.id}: capacity is only defined for storage components")
    inputs = [node.id for node in graph.nodes if node.kind == "io_in"]
    outputs = [node.id for node in graph.nodes if node.kind == "io_out"]
    if len(inputs) != 1 or len(outputs) != 1:
        errors.append("exactly one io_in and one io_out are required")
    seen_edges: set[tuple[int, int]] = set()
    endpoints_ok = True
    for edge in graph.edges:
        if (edge.src, edge.dst) in seen_edges:
            errors.append(f"duplicate edge {edge.src}->{edge.dst}")
        seen_edges.add((edge.src, edge.dst))
        if edge.src not in by_id or edge.dst not in by_id:
            errors.append(f"edge {edge.src}->{edge.dst} references missing node")
            endpoints_ok = False
            continue
        if edge.src == edge.dst:
            errors.append(f"self-loop at node {edge.src}")
        if not edge_allowed(by_id[edge.src].kind, by_id[edge.dst].kind, edge.kind):
            errors.append(f"incompatible {edge.kind} ports on {edge.src}->{edge.dst}")
        if isinstance(edge.bandwidth, bool) or not isinstance(edge.bandwidth, int) or edge.bandwidth not in ATTR_VALUES["bandwidth"]:
            errors.append(f"edge {edge.src}->{edge.dst}: bandwidth outside bounded vocabulary")
    if not endpoints_ok or not graph.nodes or len(set(ids)) != len(ids):
        return errors
    network = graph.to_networkx()
    if not nx.is_directed_acyclic_graph(network):
        errors.append("graph must be acyclic")
    if not nx.is_weakly_connected(network):
        errors.append("graph must be connected")
    if len(inputs) == 1 and len(outputs) == 1:
        data = nx.DiGraph()
        data.add_nodes_from(ids)
        data.add_edges_from((e.src, e.dst) for e in graph.edges if e.kind == "data")
        reachable = nx.descendants(data, inputs[0]) | {inputs[0]}
        productive = nx.ancestors(data, outputs[0]) | {outputs[0]}
        for node in graph.nodes:
            if node.kind != "control" and node.id not in reachable & productive:
                errors.append(f"node {node.id}: no complete data path from input to output")
    return errors


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _initial_labels(graph: Architecture, attributed: bool) -> dict[int, str]:
    return {
        node.id: _digest([node.kind, sorted(node.attrs.items())] if attributed else node.kind)
        for node in graph.nodes
    }


def _refine_labels(graph: Architecture, attributed: bool, rounds: int) -> dict[int, str]:
    labels = _initial_labels(graph, attributed)
    incoming = {n.id: [] for n in graph.nodes}
    outgoing = {n.id: [] for n in graph.nodes}
    for edge in graph.edges:
        if edge.src not in labels or edge.dst not in labels:
            raise ValueError("Cannot fingerprint graph with missing edge endpoints")
        edge_label = (edge.kind, edge.bandwidth) if attributed else (edge.kind,)
        outgoing[edge.src].append((edge.dst, edge_label))
        incoming[edge.dst].append((edge.src, edge_label))
    for _ in range(rounds):
        labels = {
            node.id: _digest([
                labels[node.id],
                sorted((edge_label, labels[neighbor]) for neighbor, edge_label in incoming[node.id]),
                sorted((edge_label, labels[neighbor]) for neighbor, edge_label in outgoing[node.id]),
            ])
            for node in graph.nodes
        }
    return labels


def _fingerprint(graph: Architecture, attributed: bool) -> str:
    # This deliberately uses our own directed WL refinement, whose algorithm is
    # versioned by the schema, rather than version-dependent NetworkX hashes.
    labels = _refine_labels(graph, attributed, rounds=3)
    return _digest([SCHEMA_VERSION, sorted(labels.values()), len(graph.edges)])


def topology_fingerprint(graph: Architecture) -> str:
    """Order-independent *candidate* identity; always resolve matches by isomorphism."""
    return _fingerprint(graph, attributed=False)


def configuration_fingerprint(graph: Architecture) -> str:
    return _fingerprint(graph, attributed=True)


def isomorphic(a: Architecture, b: Architecture, attributed: bool = False) -> bool:
    """Exact typed directed isomorphism, optionally including all resource attributes."""
    def node_match(left: dict[str, Any], right: dict[str, Any]) -> bool:
        return left["kind"] == right["kind"] and (not attributed or left["attrs"] == right["attrs"])

    def edge_match(left: dict[str, Any], right: dict[str, Any]) -> bool:
        return left["kind"] == right["kind"] and (not attributed or left["bandwidth"] == right["bandwidth"])

    return nx.is_isomorphic(a.to_networkx(), b.to_networkx(), node_match=node_match, edge_match=edge_match)


class GraphIndex:
    """Fingerprint buckets with exact graph-isomorphism collision resolution."""

    def __init__(self, attributed: bool = False) -> None:
        self.attributed = attributed
        self._buckets: dict[str, list[Architecture]] = {}
        self._count = 0

    def _key(self, graph: Architecture) -> str:
        return _fingerprint(graph, self.attributed)

    def contains(self, graph: Architecture) -> bool:
        return any(isomorphic(graph, existing, self.attributed) for existing in self._buckets.get(self._key(graph), []))

    def add(self, graph: Architecture) -> bool:
        key = self._key(graph)
        bucket = self._buckets.setdefault(key, [])
        if any(isomorphic(graph, existing, self.attributed) for existing in bucket):
            return False
        bucket.append(copy.deepcopy(graph))
        self._count += 1
        return True

    def __len__(self) -> int:
        return self._count

    def __iter__(self) -> Iterable[Architecture]:
        return (graph for bucket in self._buckets.values() for graph in bucket)


def canonical_node_ids(graph: Architecture) -> list[int]:
    """Return original IDs in the attributed structural reconstruction order.

    Directed neighborhood refinement breaks ties using structure/attributes before
    original IDs. Truly symmetric nodes are interchangeable. Rare non-automorphic
    WL ties use the original ID only as a final tie-break; identity and novelty
    never depend on this reconstruction order (they use exact isomorphism).
    """
    network = graph.to_networkx()
    if not nx.is_directed_acyclic_graph(network):
        raise ValueError("Canonical reconstruction order requires an acyclic graph")
    labels = _refine_labels(graph, attributed=True, rounds=max(3, len(graph.nodes)))
    kinds = {node.id: node.kind for node in graph.nodes}
    # Control-only roots/sinks are structurally legal. Keep I/O at the decoder's
    # boundary slots even then; io_in has no incoming edges and io_out no outgoing
    # edges, so these tie priorities always preserve topological ordering.
    def order_key(node_id: int) -> tuple[int, str, int]:
        priority = -1 if kinds[node_id] == "io_in" else 1 if kinds[node_id] == "io_out" else 0
        return priority, labels[node_id], node_id
    return list(nx.lexicographical_topological_sort(network, key=order_key))


def canonical_order(graph: Architecture) -> Architecture:
    """Return a deterministic attributed topological order with compact IDs.

    See :func:`canonical_node_ids` for the rare final tie-break limitation.
    """
    order = canonical_node_ids(graph)
    remap = {node_id: position for position, node_id in enumerate(order)}
    by_id = {node.id: node for node in graph.nodes}
    return Architecture(
        [Node(remap[node_id], by_id[node_id].kind, copy.deepcopy(by_id[node_id].attrs)) for node_id in order],
        sorted([Edge(remap[e.src], remap[e.dst], e.bandwidth, e.kind) for e in graph.edges], key=lambda e: (e.src, e.dst, e.kind)),
        copy.deepcopy(graph.metadata),
    )
