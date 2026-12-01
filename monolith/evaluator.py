"""Replaceable, deterministic bulk-synchronous analytical hardware evaluator.

This is a deliberately inspectable model, not a cycle-accurate simulator. Every
operation is assigned to a compatible unit and every byte to a legal route.
Resource loads are summed before service time is calculated, including links
shared by branches. See docs/evaluator.md for units and limitations.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
import math
from typing import Any, Protocol

import networkx as nx

from .graph import Architecture, Node, canonical_node_ids, validate_graph
from .workload import ResourceBudget, Workload

EVALUATOR_VERSION = "monolith-analytical-v0.2"
LEGACY_EVALUATOR_VERSION = "monolith-analytical-v0.1"
COMPUTE = {"scalar", "vector", "mac", "matrix", "reduction"}
TRANSPORT = {"register", "scratchpad", "router", "transfer", "io_in", "io_out"}
MEMORY = {"register", "scratchpad"}
COMPATIBLE = {
    "matmul": {"scalar", "vector", "mac", "matrix"},
    "elementwise": {"scalar", "vector", "mac", "matrix"},
    "reduction": {"scalar", "vector", "reduction"},
}


@dataclass
class Evaluation:
    valid: bool
    executable: bool
    feasible: bool
    latency: float | None = None
    energy: float | None = None
    area: float | None = None
    throughput: float | None = None
    utilization: float | None = None
    bottleneck: str | None = None
    reasons: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EvaluatorBackend(Protocol):
    """Future backends preserve the graph/workload/budget and result boundary."""

    def evaluate(self, graph: Architecture, workload: Workload,
                 budget: ResourceBudget | None = None) -> Evaluation: ...


def _attr(node: Node, key: str, default: float) -> float:
    return float(node.attrs.get(key, default))


def _kind(workload: Workload) -> str:
    return "elementwise" if workload.kind == "vector" else workload.kind


def _rate(node: Node, kind: str) -> float:
    lanes = _attr(node, "lanes", 1)
    if node.kind == "scalar":
        return 1.0
    if kind == "matmul" and node.kind == "matrix":
        return 2.0 * lanes * lanes
    if kind == "matmul" and node.kind == "mac":
        return 2.0 * lanes
    return lanes


def estimate_area(graph: Architecture) -> float:
    """Dimensionless area, with explicitly arbitrary but monotone coefficients."""
    area = 0.0
    for node in graph.nodes:
        lanes = _attr(node, "lanes", 1)
        precision = _attr(node, "precision", 32) / 32.0
        bw = _attr(node, "bandwidth", 16)
        if node.kind == "matrix":
            area += 8 + 0.5 * lanes * lanes * precision
        elif node.kind in COMPUTE:
            area += 2 + lanes * precision * {"scalar": 1, "vector": 0.9,
                                             "mac": 1.6, "reduction": 1.1}[node.kind]
        elif node.kind in MEMORY:
            area += 2 + _attr(node, "capacity", 0) / 1024 * 0.25 + bw / 16
        elif node.kind in TRANSPORT:
            area += 1 + bw / 8
        else:
            area += 1
    area += sum(float(edge.bandwidth) / 32 for edge in graph.edges)
    return float(area)


def check_budget(graph: Architecture, budget: ResourceBudget) -> list[str]:
    reasons = []
    if len(graph.nodes) > budget.max_nodes:
        reasons.append(f"node count {len(graph.nodes)} exceeds budget {budget.max_nodes}")
    area = estimate_area(graph)
    if area > budget.max_area:
        reasons.append(f"normalized area {area:.6g} exceeds budget {budget.max_area:.6g}")
    if budget.offchip_bandwidth <= 0:
        reasons.append("off-chip bandwidth must be positive")
    return reasons


@dataclass
class _Route:
    compute: Node
    memory: Node
    input_path: list[int]
    output_path: list[int] | None


def _routing_graph(graph: Architecture, endpoints: set[int], ranks: dict[int, int]) -> nx.DiGraph:
    allowed = {node.id for node in graph.nodes
               if node.kind in TRANSPORT or node.id in endpoints}
    nodes = {node.id: node for node in graph.nodes}
    net = nx.DiGraph()
    net.add_nodes_from(sorted(allowed, key=ranks.__getitem__))
    for edge in sorted(graph.edges, key=lambda edge: (ranks[edge.src], ranks[edge.dst], edge.kind)):
        if edge.kind == "data" and edge.src in allowed and edge.dst in allowed:
            # Deterministic minimum resistance route; no adaptive traffic optimizer.
            net.add_edge(edge.src, edge.dst,
                         weight=1 / float(edge.bandwidth)
                         + 1 / _attr(nodes[edge.dst], "bandwidth", 16))
    return net


def _path(net: nx.DiGraph, source: int, target: int) -> list[int] | None:
    try:
        return nx.shortest_path(net, source, target, weight="weight")
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None


def _path_cost(net: nx.DiGraph, path: list[int]) -> float:
    return sum(net[u][v]["weight"] for u, v in zip(path, path[1:]))


def _routes(graph: Architecture, workload: Workload) -> list[_Route]:
    kind = _kind(workload)
    ranks = {node_id: index for index, node_id in enumerate(canonical_node_ids(graph))}
    inputs = sorted((node.id for node in graph.nodes if node.kind == "io_in"), key=ranks.__getitem__)
    outputs = sorted((node.id for node in graph.nodes if node.kind == "io_out"), key=ranks.__getitem__)
    min_bytes = 3 * workload.precision / 8
    memories = [node for node in graph.nodes
                if node.kind in MEMORY and _attr(node, "capacity", 0) >= min_bytes]
    routes = []
    for node in sorted(graph.nodes, key=lambda item: ranks[item.id]):
        if node.kind not in COMPATIBLE.get(kind, set()):
            continue
        if _attr(node, "precision", 32) < workload.precision:
            continue
        net = _routing_graph(graph, {node.id}, ranks)
        possible = []
        for memory in memories:
            tail = _path(net, memory.id, node.id)
            if tail is None:
                continue
            for source in inputs:
                head = _path(net, source, memory.id)
                if head is not None:
                    route = head[:-1] + tail
                    possible.append((_path_cost(net, route), ranks[memory.id],
                                     tuple(ranks[node_id] for node_id in route), route, memory))
        output_paths = [path for target in outputs if (path := _path(net, node.id, target))]
        output = min(output_paths, key=lambda p: (_path_cost(net, p), tuple(ranks[i] for i in p))) if output_paths else None
        if possible:
            _, _, _, path, memory = min(possible, key=lambda item: item[:3])
            routes.append(_Route(node, memory, path, output))
    return routes


def _reduction_plans(graph: Architecture, workload: Workload,
                     routes: list[_Route]) -> list[tuple[list[_Route], Node, dict[int, list[int]], list[int]]]:
    """Workers reduce disjoint input slices; one real compute unit merges partials."""
    outputs = [node.id for node in graph.nodes if node.kind == "io_out"]
    ranks = {node_id: index for index, node_id in enumerate(canonical_node_ids(graph))}
    plans = []
    for final in sorted(graph.nodes, key=lambda item: ranks[item.id]):
        if final.kind not in COMPATIBLE["reduction"] or _attr(final, "precision", 32) < workload.precision:
            continue
        final_net = _routing_graph(graph, {final.id}, ranks)
        output_paths = [p for out in outputs if (p := _path(final_net, final.id, out))]
        if not output_paths:
            continue
        output = min(output_paths, key=lambda p: (_path_cost(final_net, p), tuple(ranks[i] for i in p)))
        workers, partial_paths = [], {}
        for route in routes:
            if route.compute.id == final.id:
                workers.append(route)
                continue
            path = _path(_routing_graph(graph, {route.compute.id, final.id}, ranks), route.compute.id, final.id)
            if path is not None:
                workers.append(route)
                partial_paths[route.compute.id] = path
        if workers:
            plans.append((workers, final, partial_paths, output))
    return plans


def check_executable(graph: Architecture, workload: Workload) -> list[str]:
    errors = validate_graph(graph, max_nodes=max(24, len(graph.nodes)))
    if errors:
        return ["cannot map a structurally invalid graph: " + "; ".join(errors)]
    kind = _kind(workload)
    if kind not in COMPATIBLE:
        return [f"unsupported workload {workload.kind!r}"]
    routes = _routes(graph, workload)
    if kind == "reduction":
        if _reduction_plans(graph, workload, routes):
            return []
    elif any(route.output_path is not None for route in routes):
        return []
    return _mapping_failure(workload)


def _mapping_failure(workload: Workload) -> list[str]:
    return [f"no {_kind(workload)} mapping with precision >= {workload.precision}, "
            "routed input storage (at least three values), compatible compute, and output route"]


def _partition(total: int, weights: list[float]) -> list[int]:
    """Exact task count with deterministic largest-remainder partitioning."""
    quotas = [total * weight / sum(weights) for weight in weights]
    counts = [math.floor(quota) for quota in quotas]
    for index in sorted(range(len(weights)), key=lambda i: (-(quotas[i] - counts[i]), i))[:total - sum(counts)]:
        counts[index] += 1
    return counts


def _matmul_operand_lower_bound(workload: Workload, outputs: int) -> float:
    """Mandatory unique A/B bytes for one worker's distinct output elements.

    If that worker touches r output rows and c output columns, it needs r*K
    A values and c*K B values, and r*c must cover its assigned output count.
    This is an optimistic per-worker bound, not a concrete global partition:
    independently minimizing rectangles need not partition C without overlap.
    """
    if outputs <= 0:
        return 0.0
    small, large = sorted((workload.m, workload.n))
    minimum = min(rows + math.ceil(outputs / rows)
                  for rows in range(1, min(small, outputs) + 1)
                  if math.ceil(outputs / rows) <= large)
    return float(minimum * workload.k * (workload.precision / 8))


def _phase(graph: Architecture, transfers: list[tuple[list[int], float]],
           offchip_bytes: float, offchip_bandwidth: float) -> dict[str, Any]:
    edge_load: dict[tuple[int, int], float] = defaultdict(float)
    node_load: dict[int, float] = defaultdict(float)
    edges = {(edge.src, edge.dst): edge for edge in graph.edges if edge.kind == "data"}
    nodes = {node.id: node for node in graph.nodes}
    for path, byte_count in transfers:
        if byte_count <= 0:
            continue
        for src, dst in zip(path, path[1:]):
            edge_load[src, dst] += byte_count
            # Ports share a node service engine: an intermediate handles both
            # receipt and forwarding, unlike a source/sink that handles one.
            node_load[src] += byte_count
            node_load[dst] += byte_count
    resources = {f"link:{src}->{dst}": amount / float(edges[src, dst].bandwidth)
                 for (src, dst), amount in edge_load.items()}
    resources.update({f"node:{node_id}": amount / _attr(nodes[node_id], "bandwidth", 16)
                      for node_id, amount in node_load.items()})
    if offchip_bytes:
        resources["offchip"] = offchip_bytes / offchip_bandwidth
    bottleneck = max(resources, key=lambda key: (resources[key], key)) if resources else "none"
    service_cycles = resources.get(bottleneck, 0.0)
    startup = max((len(path) - 1 for path, amount in transfers if amount > 0), default=0)
    return {"cycles": float(service_cycles + startup), "service_cycles": float(service_cycles),
            "startup_cycles": startup, "bottleneck": bottleneck,
            "edge_bytes": {f"{u}->{v}": float(vv) for (u, v), vv in sorted(edge_load.items())},
            "node_bytes": {str(node_id): float(value) for node_id, value in sorted(node_load.items())},
            "resource_cycles": resources, "offchip_bytes": float(offchip_bytes)}


def _score_plan(graph: Architecture, workload: Workload, budget: ResourceBudget,
                routes: list[_Route], final: Node | None = None,
                partial_paths: dict[int, list[int]] | None = None,
                final_output: list[int] | None = None, *,
                enforce_unique_operands: bool = True) -> dict[str, Any]:
    kind = _kind(workload)
    bytes_per_value = workload.precision / 8
    task_count = workload.m * workload.n if kind == "matmul" else workload.size
    rates = [_rate(route.compute, kind) for route in routes]
    counts = _partition(task_count, rates)
    active = [(route, count, rate) for route, count, rate in zip(routes, counts, rates) if count]
    # A memory's resident tile storage is shared between concurrent workers.
    memory_users: dict[int, int] = defaultdict(int)
    for route, _, _ in active:
        memory_users[route.memory.id] += 1
    input_transfers, output_transfers, partial_transfers = [], [], []
    assignments = []
    compute_cycles = 0.0
    operation_energy = 0.0
    input_bytes = output_bytes = 0.0
    mapped_operations = 0
    for route, count, rate in active:
        memory_capacity = _attr(route.memory, "capacity", 0) / memory_users[route.memory.id]
        # If simultaneous partitions do not fit, serialize enough batches to
        # retain at least a 3-value tile for every active worker.
        storage_batches = max(1, math.ceil(3 * bytes_per_value / memory_capacity))
        usable_capacity = memory_capacity * storage_batches
        tile = max(1, int(math.sqrt(usable_capacity / (3 * bytes_per_value))))
        if kind == "matmul":
            tile = min(tile, workload.m, workload.n, workload.k)
            operations = 2 * count * workload.k
            # Independent output-tile partitions; no multicast or cross-unit
            # caches. Each multiply uses two reads, amortized by tile reuse.
            incoming = max(2 * count * workload.k / tile,
                           count / task_count * (workload.m * workload.k + workload.k * workload.n)) * bytes_per_value
            if enforce_unique_operands:
                incoming = max(incoming, _matmul_operand_lower_bound(workload, count))
            outgoing = count * bytes_per_value
        elif kind == "elementwise":
            operations = count
            incoming, outgoing = 2 * count * bytes_per_value, count * bytes_per_value
        else:
            operations = max(0, count - 1)
            incoming, outgoing = count * bytes_per_value, bytes_per_value
        local_cycles = math.ceil(operations / rate) * storage_batches
        if kind == "reduction" and count > 1:
            local_cycles += math.ceil(math.log2(min(count, max(1, _attr(route.compute, "lanes", 1)))))
        compute_cycles = max(compute_cycles, local_cycles)
        mapped_operations += operations
        input_bytes += incoming
        input_transfers.append((route.input_path, incoming))
        if kind == "reduction":
            if final is not None and route.compute.id != final.id:
                partial_transfers.append(((partial_paths or {})[route.compute.id], outgoing))
        else:
            output_transfers.append((route.output_path or [], outgoing))
            output_bytes += outgoing
        operation_energy += operations * {"scalar": 1.0, "vector": 0.7, "mac": 0.55,
                                           "matrix": 0.3, "reduction": 0.6}[route.compute.kind] * (workload.precision / 32) ** 2
        assignments.append({"node_id": route.compute.id, "kind": route.compute.kind,
                            "tasks": count, "operations": operations, "ops_per_cycle": rate,
                            "compute_cycles": float(local_cycles), "memory_id": route.memory.id,
                            "storage_bytes_per_worker": memory_capacity, "storage_batches": storage_batches,
                            "tile_dimension": tile, "input_bytes": incoming,
                            "output_bytes": outgoing, "input_path": route.input_path,
                            "output_path": route.output_path if kind != "reduction" else (partial_paths or {}).get(route.compute.id, [])})
    merge_ops = max(0, len(active) - 1) if kind == "reduction" else 0
    merge_cycles = math.ceil(merge_ops / _rate(final, kind)) if final is not None else 0
    mapped_operations += merge_ops
    operation_energy += merge_ops * 0.7 * (workload.precision / 32) ** 2
    if kind == "reduction":
        output_bytes = bytes_per_value
        output_transfers = [(final_output or [], output_bytes)]
    phases = {
        "input": _phase(graph, input_transfers, input_bytes, budget.offchip_bandwidth),
        "partial": _phase(graph, partial_transfers, 0, budget.offchip_bandwidth),
        "output": _phase(graph, output_transfers, output_bytes, budget.offchip_bandwidth),
    }
    latency = sum(phase["cycles"] for phase in phases.values()) + compute_cycles + merge_cycles
    latency = max(1.0, latency)
    components = {f"{name}/{phase['bottleneck']}": phase["cycles"] for name, phase in phases.items()}
    components["compute"] = float(compute_cycles)
    components["merge_compute"] = float(merge_cycles)
    bottleneck = max(components, key=lambda key: (components[key], key))
    area = estimate_area(graph)
    edge_byte_hops = sum(sum(phase["edge_bytes"].values()) for phase in phases.values())
    memory_node_ids = {str(node.id) for node in graph.nodes if node.kind in MEMORY}
    memory_bytes = sum(amount for phase in phases.values() for node_id, amount in phase["node_bytes"].items() if node_id in memory_node_ids)
    offchip_bytes = input_bytes + output_bytes
    energy_components = {"arithmetic": float(operation_energy), "links": edge_byte_hops * 0.02,
                         "memory": memory_bytes * 0.08, "offchip": offchip_bytes * 2.0,
                         "static": area * latency * 0.0001}
    energy = sum(energy_components.values())
    all_capacity = sum(_rate(node, kind) for node in graph.nodes
                       if node.kind in COMPATIBLE[kind] and _attr(node, "precision", 32) >= workload.precision)
    return {"latency": float(latency), "energy": float(energy), "area": area,
            "throughput": mapped_operations / latency,
            "utilization": min(1.0, mapped_operations / (latency * max(1.0, all_capacity))),
            "bottleneck": bottleneck,
            "details": {"evaluator_version": EVALUATOR_VERSION if enforce_unique_operands else LEGACY_EVALUATOR_VERSION,
                        "schedule": "bulk_synchronous",
                        "assignments": assignments, "phases": phases, "compute_cycles": float(compute_cycles),
                        "merge_node_id": final.id if final is not None else None,
                        "merge_operations": merge_ops, "merge_cycles": float(merge_cycles),
                        "mapped_operations": mapped_operations, "energy_components": energy_components,
                        "offchip_bytes": offchip_bytes,
                        "active_compute_nodes": [route.compute.id for route, _, _ in active],
                        "unused_compute_nodes": [node.id for node in graph.nodes if node.kind in COMPUTE and node.id not in {route.compute.id for route, _, _ in active} and (final is None or node.id != final.id)]}}


def _evaluate(graph: Architecture, workload: Workload,
              budget: ResourceBudget | None = None, *,
              enforce_unique_operands: bool = True) -> Evaluation:
    budget = budget or ResourceBudget()
    version = EVALUATOR_VERSION if enforce_unique_operands else LEGACY_EVALUATOR_VERSION
    # Structural cap is schema-level; a lower per-run node limit is a resource
    # failure, not a malformed graph. Larger configured schemas remain supported.
    structural_errors = validate_graph(graph, max_nodes=max(24, len(graph.nodes)))
    if structural_errors:
        return Evaluation(False, False, False, reasons=structural_errors,
                          details={"evaluator_version": version})
    routes = _routes(graph, workload)
    reduction_plans = _reduction_plans(graph, workload, routes) if _kind(workload) == "reduction" else []
    executable = bool(reduction_plans) if _kind(workload) == "reduction" else any(route.output_path is not None for route in routes)
    mapping_errors = [] if executable else _mapping_failure(workload)
    budget_errors = check_budget(graph, budget)
    if mapping_errors:
        return Evaluation(True, False, False, area=estimate_area(graph),
                          reasons=mapping_errors + budget_errors,
                          details={"evaluator_version": version})
    if budget.offchip_bandwidth <= 0:
        return Evaluation(True, True, False, area=estimate_area(graph), reasons=budget_errors)
    if _kind(workload) == "reduction":
        results = [_score_plan(graph, workload, budget, workers, final, partial_paths, output,
                               enforce_unique_operands=enforce_unique_operands)
                   for workers, final, partial_paths, output in reduction_plans]
        result = min(results, key=lambda score: (score["latency"], score["energy"]))
    else:
        result = _score_plan(graph, workload, budget, [route for route in routes if route.output_path is not None],
                             enforce_unique_operands=enforce_unique_operands)
    return Evaluation(True, True, not budget_errors, reasons=budget_errors, **result)


def evaluate(graph: Architecture, workload: Workload,
             budget: ResourceBudget | None = None) -> Evaluation:
    """Validate, map and score with mandatory per-worker matmul operands."""
    return _evaluate(graph, workload, budget)


def evaluate_legacy_v01(graph: Architecture, workload: Workload,
                        budget: ResourceBudget | None = None) -> Evaluation:
    """Audit-only reproduction of v0's insufficient matmul traffic bound.

    New datasets/searches must use ``evaluate``. This path exists solely to
    preserve an inspectable comparison with saved v0 analytical-v0.1 results.
    """
    return _evaluate(graph, workload, budget, enforce_unique_operands=False)


class AnalyticalEvaluator:
    """Object adapter implementing EvaluatorBackend."""

    version = EVALUATOR_VERSION

    def evaluate(self, graph: Architecture, workload: Workload,
                 budget: ResourceBudget | None = None) -> Evaluation:
        return evaluate(graph, workload, budget)


def wiring_demonstration() -> tuple[Architecture, Architecture, Workload, ResourceBudget]:
    """Same components and edge-bandwidth multiset, useful vs wasted fast route."""
    from .graph import Edge, default_attrs

    def node(identifier: int, kind: str, **attrs: int) -> Node:
        return Node(identifier, kind, {**default_attrs(kind), **attrs})

    nodes = [node(0, "io_in", bandwidth=256), node(1, "scratchpad", capacity=4096, bandwidth=256),
             node(2, "router", bandwidth=256), node(3, "router", bandwidth=256),
             node(4, "vector", lanes=1, bandwidth=256, precision=32),
             node(5, "vector", lanes=1, bandwidth=256, precision=32), node(6, "io_out", bandwidth=256)]
    shared = Architecture(nodes, [Edge(0, 1, 256), Edge(1, 2, 1), Edge(2, 4, 256), Edge(2, 5, 256),
                                  Edge(1, 3, 256), Edge(3, 6, 256), Edge(4, 6, 256), Edge(5, 6, 256)],
                          {"example": "shared narrow ingress"})
    bypass = Architecture(nodes, [Edge(0, 1, 256), Edge(1, 2, 1), Edge(2, 6, 256), Edge(1, 3, 256),
                                  Edge(3, 4, 256), Edge(3, 5, 256), Edge(4, 6, 256), Edge(5, 6, 256)],
                          {"example": "wide ingress feeds compute"})
    return shared, bypass, Workload(kind="elementwise", size=4096), ResourceBudget(offchip_bandwidth=256)
