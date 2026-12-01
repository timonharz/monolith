"""Reproducible local architecture corpus and topology-safe training feedback.

Seeds are starting points, never performance labels. Every generated architecture
is independently validated and evaluated. Dataset ``count`` means distinct fully
attributed configurations; typed-topology counts are reported separately.
"""
from __future__ import annotations

import copy
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

from .evaluator import EVALUATOR_VERSION, estimate_area, evaluate
from .graph import (
    ATTR_VALUES, Architecture, Edge, GraphIndex, Node, canonical_order,
    configuration_fingerprint, default_attrs, isomorphic,
    topology_fingerprint, validate_graph,
)
from .workload import ResourceBudget, Workload

FAMILIES = ("vector_parallel", "matrix_oriented", "systolic", "reduction", "heterogeneous")
TRAIN_MATRIX_SIZES = (16, 24, 32, 48, 64)
TRAIN_VECTOR_SIZES = (256, 512, 1024, 2048, 4096)
COMPUTE_TYPES = ("scalar", "vector", "mac", "matrix", "reduction")
TRANSPORT_TYPES = ("register", "scratchpad", "router", "transfer")
MUTATIONS = ("split_stage", "replicate_branch", "rewire_path", "relocate_storage",
             "compose", "attributes", "add_transport", "change_component", "add_control")


def _node(node_id: int, kind: str, rng: random.Random) -> Node:
    attrs = dict(default_attrs(kind))
    attrs["bandwidth"] = rng.choice(ATTR_VALUES["bandwidth"])
    if kind in COMPUTE_TYPES:
        attrs["lanes"] = rng.choice(ATTR_VALUES["lanes"])
        attrs["precision"] = 32  # Seed designs can execute the float32 corpus.
    if kind in ("register", "scratchpad"):
        attrs["capacity"] = rng.choice([value for value in ATTR_VALUES["capacity"] if value > 0])
    return Node(node_id, kind, attrs)


def _edge(src: int, dst: int, rng: random.Random, bandwidth: int | None = None) -> Edge:
    return Edge(src, dst, bandwidth if bandwidth is not None else rng.choice(ATTR_VALUES["bandwidth"]))


def _seed_graph(rng: random.Random, max_nodes: int, family: str) -> Architecture:
    if max_nodes < 4:
        raise ValueError("Architecture generation needs max_nodes >= 4 (input, storage, compute, output)")
    if family not in FAMILIES:
        raise ValueError(f"Unknown family {family!r}; choose one of {FAMILIES}")
    nodes = [_node(0, "io_in", rng), _node(1, "scratchpad", rng)]
    edges = [_edge(0, 1, rng)]
    available = min(max_nodes - 3, rng.randint(2, 7))
    count = max(1, available)
    if family == "vector_parallel":
        kinds = ["vector"] * count
    elif family == "matrix_oriented":
        kinds = ["matrix"] * count
    elif family == "systolic":
        kinds = ["mac"] * count
    elif family == "reduction":
        kinds = ["reduction"] * count
    else:
        kinds = [rng.choice(COMPUTE_TYPES) for _ in range(count)]
    for kind in kinds:
        nodes.append(_node(len(nodes), kind, rng))
    output = len(nodes)
    nodes.append(_node(output, "io_out", rng))
    for node in nodes[2:-1]:
        edges.extend((_edge(1, node.id, rng), _edge(node.id, output, rng)))
    # These are explicitly "style" seed graphs, not cycle-accurate systolic
    # hardware. Bypass streams remain available to the v0 independent-shard mapper.
    if family in ("systolic", "reduction"):
        for i in range(2, output - 1):
            edges.append(_edge(i, i + 1, rng))
    return Architecture(nodes, edges, {"family": family, "families": [family],
                                       "lineage": [{"operation": "seed", "family": family}]})


def _deduplicate_edges(edges: list[Edge]) -> list[Edge]:
    unique = {}
    for edge in edges:
        unique[(edge.src, edge.dst, edge.kind)] = edge
    return list(unique.values())


def _unstructured_graph(rng: random.Random, max_nodes: int) -> Architecture:
    """Direct bounded-DAG proposal, independent of seed-template connectivity.

    Every intermediate noncontrol type is sampled; parent and optional edges
    have support over all forward pairs. Structural reachability is constrained
    during sampling, but no workload execution or area feasibility is assumed.
    """
    count = rng.randint(3, max_nodes)
    kinds = COMPUTE_TYPES + TRANSPORT_TYPES + ("control",)
    nodes = [_node(0, "io_in", rng)]
    nodes.extend(_node(i, rng.choice(kinds), rng) for i in range(1, count - 1))
    nodes.append(_node(count - 1, "io_out", rng))
    for node in nodes:
        # Include even electrically redundant parameter choices so the direct
        # proposal support matches the decoder's schema vocabulary.
        node.attrs["precision"] = rng.choice(ATTR_VALUES["precision"])
        node.attrs["lanes"] = rng.choice(ATTR_VALUES["lanes"])
    edges = []
    numeric = [n.id for n in nodes if n.kind != "control"]
    for node_id in numeric[1:]:
        parent = rng.choice([i for i in numeric if i < node_id])
        edges.append(_edge(parent, node_id, rng))
    for node_id in numeric[:-1]:
        if not any(e.src == node_id for e in edges):
            child = rng.choice([i for i in numeric if i > node_id])
            edges.append(_edge(node_id, child, rng))
    existing = {(e.src, e.dst) for e in edges}
    for node in nodes:
        if node.kind == "control":
            predecessor = rng.randrange(node.id)
            successor = rng.randrange(node.id + 1, count)
            for src, dst in ((predecessor, node.id), (node.id, successor)):
                if (src, dst) not in existing:
                    edges.append(Edge(src, dst, rng.choice(ATTR_VALUES["bandwidth"]), "control"))
                    existing.add((src, dst))
    for src in range(count):
        for dst in range(src + 1, count):
            if (src, dst) not in existing and rng.random() < .15:
                kind = ("control" if "control" in (nodes[src].kind, nodes[dst].kind)
                        else rng.choice(("data", "control")))
                edges.append(Edge(src, dst, rng.choice(ATTR_VALUES["bandwidth"]), kind))
    return canonical_order(Architecture(nodes, edges, {"family": "unstructured", "families": [],
                           "lineage": [{"operation": "direct_dag_sampling"}]}))


def mutate(graph: Architecture, rng: random.Random, max_nodes: int = 24,
           operation: str | None = None) -> Architecture:
    """Propose a mutation without repair or an evaluator call.

    Invalid and non-executable proposals are possible and must be counted by the
    caller. The DAG order is preserved; deleting/rewiring edges can disconnect a
    proposal. Returning an unchanged graph when an operation cannot fit is a
    duplicate proposal, not a successful mutation hidden from accounting.
    """
    if operation is not None and operation not in MUTATIONS:
        raise ValueError(f"Unknown mutation {operation!r}")
    original = graph
    graph = canonical_order(copy.deepcopy(graph))
    operation = operation or rng.choice(MUTATIONS)
    nodes, edges = list(graph.nodes), list(graph.edges)
    source = next(n.id for n in nodes if n.kind == "io_in")
    sink = next(n.id for n in nodes if n.kind == "io_out")
    compute = [n for n in nodes if n.kind in COMPUTE_TYPES]
    transport = [n for n in nodes if n.kind in TRANSPORT_TYPES]
    data_edges = [e for e in edges if e.kind == "data"]
    families = list(graph.metadata.get("families", [graph.metadata.get("family", "unknown")]))
    new_id = max(n.id for n in nodes) + 1
    changed = False

    if operation == "attributes":
        node = rng.choice(nodes)
        attr = rng.choice(("lanes", "precision", "bandwidth") if node.kind in COMPUTE_TYPES
                          else ("capacity", "bandwidth") if node.kind in ("scratchpad", "register")
                          else ("bandwidth",))
        choices = list(ATTR_VALUES[attr])
        if attr == "capacity":
            choices = [v for v in choices if v > 0]
        choices = [v for v in choices if v != node.attrs[attr]]
        if choices:
            attrs = dict(node.attrs)
            attrs[attr] = rng.choice(choices)
            nodes[nodes.index(node)] = Node(node.id, node.kind, attrs)
            changed = True
        if edges and rng.random() < .5:
            edge = rng.choice(edges)
            edges[edges.index(edge)] = Edge(edge.src, edge.dst,
                                            rng.choice(ATTR_VALUES["bandwidth"]), edge.kind)

    elif operation in ("split_stage", "add_transport") and len(nodes) < max_nodes and data_edges:
        if operation == "split_stage":
            parent = rng.choice(compute) if compute else None
            candidates = [e for e in data_edges if parent is not None and e.src == parent.id]
            edge = rng.choice(candidates or data_edges)
            kind = rng.choice(COMPUTE_TYPES)
        else:
            edge = rng.choice(data_edges)
            kind = rng.choice(TRANSPORT_TYPES)
        nodes.append(_node(new_id, kind, rng))
        edges.remove(edge)
        edges.extend((_edge(edge.src, new_id, rng, edge.bandwidth),
                      _edge(new_id, edge.dst, rng, edge.bandwidth)))
        # Retain bypass routes for some split-stage proposals. This is part of
        # the sampled mutation, not post-hoc repair after observing validity.
        if operation == "split_stage" and rng.random() < .7:
            edges.append(edge)
            storage = [n.id for n in nodes if n.kind in ("register", "scratchpad")]
            # An upstream memory supplies the new shard without executing an
            # unrelated operator on its operands. Only attach if acyclic.
            import networkx as nx
            candidate_nx = Architecture(nodes, edges).to_networkx()
            upstream = [i for i in storage if nx.has_path(candidate_nx, i, edge.src)]
            if upstream:
                edges.append(_edge(rng.choice(upstream), new_id, rng))
        changed = True

    elif operation == "replicate_branch" and compute and len(nodes) < max_nodes:
        parent = rng.choice(compute)
        nodes.append(_node(new_id, parent.kind, rng))
        for edge in list(edges):
            if edge.dst == parent.id:
                edges.append(Edge(edge.src, new_id, edge.bandwidth, edge.kind))
            elif edge.src == parent.id:
                edges.append(Edge(new_id, edge.dst, edge.bandwidth, edge.kind))
        changed = True

    elif operation == "rewire_path" and data_edges:
        edge = rng.choice(data_edges)
        possible = [(a.id, b.id) for a in nodes for b in nodes
                    if a.id < b.id and a.kind not in ("io_out", "control")
                    and b.kind not in ("io_in", "control")
                    and not any(e.src == a.id and e.dst == b.id and e.kind == "data" for e in edges)]
        if possible:
            src, dst = rng.choice(possible)
            if rng.random() < .5:
                edges.remove(edge)
            edges.append(_edge(src, dst, rng))
            changed = True

    elif operation == "relocate_storage":
        memories = [n for n in nodes if n.kind in ("register", "scratchpad")]
        movers = [n for n in transport if n.kind in ("router", "transfer")]
        if memories and movers:
            memory, other = rng.choice(memories), rng.choice(movers)
            nodes[nodes.index(memory)] = Node(memory.id, other.kind, dict(other.attrs))
            nodes[nodes.index(other)] = Node(other.id, memory.kind, dict(memory.attrs))
            changed = True
        elif memories and len(nodes) < max_nodes:
            memory = rng.choice(memories)
            outgoing = [e for e in data_edges if e.src == memory.id]
            if outgoing:
                edge = rng.choice(outgoing)
                nodes[nodes.index(memory)] = _node(memory.id, "router", rng)
                nodes.append(Node(new_id, memory.kind, dict(memory.attrs)))
                edges.remove(edge)
                edges.extend((_edge(edge.src, new_id, rng), _edge(new_id, edge.dst, rng)))
                changed = True

    elif operation == "compose" and len(nodes) + 2 <= max_nodes:
        family = rng.choice(FAMILIES)
        donor = _seed_graph(rng, min(7, max_nodes - len(nodes) + 2), family)
        mapping = {n.id: new_id + i for i, n in enumerate(donor.nodes)
                   if n.kind not in ("io_in", "io_out")}
        donor_source = next(n.id for n in donor.nodes if n.kind == "io_in")
        donor_sink = next(n.id for n in donor.nodes if n.kind == "io_out")
        mapping[donor_source], mapping[donor_sink] = source, sink
        nodes.extend(Node(mapping[n.id], n.kind, dict(n.attrs)) for n in donor.nodes
                     if n.kind not in ("io_in", "io_out"))
        edges.extend(Edge(mapping[e.src], mapping[e.dst], e.bandwidth, e.kind) for e in donor.edges)
        families = sorted(set(families + [family]))
        changed = True

    elif operation == "change_component":
        mutable = [n for n in nodes if n.kind not in ("io_in", "io_out", "control")]
        if mutable:
            node = rng.choice(mutable)
            kinds = [kind for kind in COMPUTE_TYPES + TRANSPORT_TYPES if kind != node.kind]
            nodes[nodes.index(node)] = _node(node.id, rng.choice(kinds), rng)
            changed = True

    elif operation == "add_control" and len(nodes) < max_nodes:
        nodes.append(_node(new_id, "control", rng))
        edges.extend((Edge(source, new_id, rng.choice(ATTR_VALUES["bandwidth"]), "control"),
                      Edge(new_id, sink, rng.choice(ATTR_VALUES["bandwidth"]), "control")))
        changed = True

    metadata = copy.deepcopy(graph.metadata)
    metadata["families"] = families
    # Bound lineage size so long evolutionary searches do not grow records
    # quadratically; the immediate parent fingerprint remains reproducible.
    metadata["lineage"] = list(metadata.get("lineage", []))[-31:] + [{
        "operation": operation, "changed": changed,
        "parent_configuration": configuration_fingerprint(original),
        "parent_topology": topology_fingerprint(original),
    }]
    result = Architecture(nodes, _deduplicate_edges(edges), metadata)
    # Canonical ordering can reject cyclic or disconnected user input. Leave
    # those proposals for the caller's validity counter rather than repair.
    try:
        return canonical_order(result)
    except (ValueError, KeyError):
        return result


def random_architecture(rng: random.Random, max_nodes: int = 24,
                        family: str | None = None) -> Architecture:
    """Draw a direct DAG (20%) or mutated seed (80%); never repair proposals."""
    if max_nodes < 3:
        raise ValueError("Architecture proposals need max_nodes >= 3")
    if family is not None and family not in FAMILIES:
        raise ValueError(f"Unknown family {family!r}; choose one of {FAMILIES}")
    if max_nodes == 3 or rng.random() < .2:
        return _unstructured_graph(rng, max_nodes)
    family = family or rng.choice(FAMILIES)
    graph = _seed_graph(rng, max_nodes, family)
    for _ in range(rng.randint(0, 5)):
        proposal = mutate(graph, rng, max_nodes=max_nodes)
        # This generator makes raw proposals, including invalid ones. Do not
        # run the next mutation on disconnected input requiring a canonical DAG.
        graph = proposal
        if validate_graph(graph, max_nodes=max_nodes):
            break
    return graph


def sample_workload(rng: random.Random, index: int | None = None) -> Workload:
    kinds = ("matmul", "elementwise", "reduction")
    kind = kinds[index % len(kinds)] if index is not None else rng.choice(kinds)
    return Workload(kind=kind, m=rng.choice(TRAIN_MATRIX_SIZES),
                    n=rng.choice(TRAIN_MATRIX_SIZES), k=rng.choice(TRAIN_MATRIX_SIZES),
                    size=rng.choice(TRAIN_VECTOR_SIZES), precision=32)


class _TopologyGroups:
    """Fingerprint bucketing followed by typed graph isomorphism."""

    def __init__(self) -> None:
        self.buckets: dict[str, list[tuple[str, Architecture]]] = defaultdict(list)

    def group(self, graph: Architecture) -> str:
        fingerprint = topology_fingerprint(graph)
        for group_id, representative in self.buckets[fingerprint]:
            if isomorphic(graph, representative):
                return group_id
        group_id = f"{fingerprint}:{len(self.buckets[fingerprint])}"
        self.buckets[fingerprint].append((group_id, graph))
        return group_id

    def __len__(self) -> int:
        return sum(len(bucket) for bucket in self.buckets.values())


def _assign_splits(records: list[dict], seed: int, holdout_family: str | None) -> None:
    by_group: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        by_group[record["topology_group"]].append(record)
    heldout = {group_id for group_id, group in by_group.items() if holdout_family and any(
        holdout_family in r["architecture"].get("metadata", {}).get("families", []) for r in group)}
    remaining = sorted(set(by_group) - heldout, key=lambda key: hashlib.sha256(
        f"{seed}:{key}".encode()).hexdigest())
    n = len(remaining)
    # Exact group counts give small smoke corpora a nonempty validation/test
    # split when there are at least three eligible topology classes.
    validation_count = max(1, round(n * .1)) if n >= 3 else 0
    test_count = max(1, round(n * .1)) if n >= 3 and not heldout else 0
    validation = set(remaining[:validation_count])
    test = heldout | set(remaining[validation_count:validation_count + test_count])
    for group_id, group in by_group.items():
        split = "test" if group_id in test else "validation" if group_id in validation else "train"
        for record in group:
            record["split"] = split


def _write_jsonl(path: Path, records: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
    temporary.replace(path)


def generate_dataset(count: int, seed: int, run_dir: str | Path, max_nodes: int = 24,
                     smoke: bool = False, holdout_family: str | None = None,
                     max_attempts: int | None = None,
                     resource_budget: ResourceBudget | None = None,
                     workloads: Iterable[Workload] | None = None) -> dict:
    """Generate evaluated configurations, then split whole topology classes.

    Conditions are workload features, the chosen objective, and a sampled area
    ceiling of 1.05/1.25/1.5/2 times the architecture's estimated area. Thus a
    training example states a feasible resource condition, not an optimality
    label. Performance targets always come from the analytical evaluator.
    """
    if count < 1:
        raise ValueError("count must be positive")
    if max_nodes < 4:
        raise ValueError("max_nodes must be >= 4")
    if holdout_family is not None and holdout_family not in FAMILIES:
        raise ValueError(f"holdout_family must be one of {FAMILIES}")
    workload_choices = list(workloads) if workloads is not None else None
    if workload_choices is not None and not workload_choices:
        raise ValueError("workloads must contain at least one workload")
    if resource_budget is not None:
        max_nodes = min(max_nodes, resource_budget.max_nodes)
        if max_nodes < 4:
            raise ValueError("resource_budget.max_nodes must be >= 4 for dataset generation")
    rng = random.Random(seed)
    config_index, topology_groups = GraphIndex(attributed=True), _TopologyGroups()
    records, counters = [], Counter()
    limit = max_attempts if max_attempts is not None else max(100, count * 50)
    while len(records) < count and counters["raw_proposals"] < limit:
        graph_seed = rng.randrange(2**63)
        graph_rng = random.Random(graph_seed)
        counters["raw_proposals"] += 1
        # Cycle seed families before mutation for broad coverage in small runs.
        graph = random_architecture(graph_rng, max_nodes=max_nodes,
                                    family=FAMILIES[(counters["raw_proposals"] - 1) % len(FAMILIES)])
        if validate_graph(graph, max_nodes=max_nodes):
            counters["invalid_proposals"] += 1
            continue
        if config_index.contains(graph):
            counters["duplicate_proposals"] += 1
            continue
        workload = (workload_choices[len(records) % len(workload_choices)]
                    if workload_choices is not None else sample_workload(graph_rng, len(records)))
        # Family-specific compatible kernels reduce rejection without changing
        # performance labels: every record is still independently mapped.
        if workload_choices is None and graph.metadata.get("family") == "reduction" and not any(
                n.kind in ("scalar", "vector", "mac", "matrix") for n in graph.nodes):
            workload = Workload(kind="reduction", size=graph_rng.choice(TRAIN_VECTOR_SIZES))
        sampled_ceiling = max(1.0, estimate_area(graph) * graph_rng.choice((1.05, 1.25, 1.5, 2.)))
        budget = ResourceBudget(max_area=min(resource_budget.max_area, sampled_ceiling) if resource_budget else sampled_ceiling,
                                max_nodes=max_nodes,
                                offchip_bandwidth=resource_budget.offchip_bandwidth if resource_budget else graph_rng.choice((16., 32., 64.)))
        result = evaluate(graph, workload, budget)
        counters["evaluator_calls"] += 1
        if not result.executable:
            counters["unexecutable_proposals"] += 1
            continue
        if not result.feasible:
            counters["infeasible_proposals"] += 1
            continue
        config_index.add(graph)
        objective = graph_rng.choice(("latency", "energy"))
        records.append({
            "architecture": graph.to_dict(), "workload": workload.to_dict(), "budget": budget.to_dict(),
            "evaluation": result.to_dict(), "split": "pending", "seed": graph_seed,
            "dataset_seed": seed, "lineage": graph.metadata.get("lineage", []),
            "evaluator_version": EVALUATOR_VERSION,
            "topology_group": topology_groups.group(graph),
            "topology_fingerprint": topology_fingerprint(graph),
            "configuration_fingerprint": configuration_fingerprint(graph),
            "condition": {"objective": objective, "area_budget": budget.max_area},
        })
    _assign_splits(records, seed, holdout_family)
    out = Path(run_dir) / "data"
    _write_jsonl(out / "dataset.jsonl", records)
    summary = {
        "requested_configurations": count, "distinct_configurations": len(records),
        "distinct_topologies": len(topology_groups), "shortfall": count - len(records),
        "complete": len(records) == count, "seed": seed, "max_nodes": max_nodes,
        "smoke": smoke, "holdout_family": holdout_family,
        "split_records": dict(Counter(r["split"] for r in records)),
        "split_topologies": dict(Counter({r["topology_group"]: r["split"] for r in records}.values())),
        "workload_counts": dict(Counter(r["workload"]["kind"] for r in records)),
        "family_counts": dict(Counter(r["architecture"].get("metadata", {}).get("family") for r in records)),
        "evaluator_version": EVALUATOR_VERSION, "retry_cap": limit, "repair": False,
        "raw_proposals": 0, "invalid_proposals": 0, "duplicate_proposals": 0,
        "evaluator_calls": 0, "unexecutable_proposals": 0, "infeasible_proposals": 0,
        **dict(counters), "dataset_path": str(out / "dataset.jsonl"),
        "condition_assignment": ("random latency/energy objective; area ceiling = min(user cap, estimated area times sampled 1.05/1.25/1.5/2 factor)"
                                 if resource_budget is not None else
                                 "random latency/energy objective; area ceiling = estimated area times a sampled 1.05/1.25/1.5/2 factor"),
        "training_matrix_sizes": (sorted({v for w in workload_choices if w.kind == "matmul" for v in (w.m, w.n, w.k)})
                                  if workload_choices is not None else list(TRAIN_MATRIX_SIZES)),
        "training_vector_sizes": (sorted({w.size for w in workload_choices if w.kind != "matmul"})
                                  if workload_choices is not None else list(TRAIN_VECTOR_SIZES)),
        "novelty_scope": "A distinct configuration need not be a distinct typed topology. Neither implies a new computational principle.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return summary


def load_records(path: str | Path, split: str | None = None) -> list[dict]:
    path = Path(path)
    if path.is_dir():
        path = path / "data" / "dataset.jsonl" if (path / "data").is_dir() else path / "dataset.jsonl"
    with path.open(encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    if split == "val":
        split = "validation"
    return [record for record in records if split is None or record["split"] == split]


def append_training_records(run_dir: str | Path, candidates: Iterable[dict], seed: int = 42) -> dict:
    """Append feasible feedback to training without touching held-out classes.

    The frozen validation/test topology classes and workload-size domain are
    excluded, including isomorphic renumberings and parameter variants. This
    intentionally excludes the reserved unseen-size benchmark from adaptation.
    """
    out = Path(run_dir) / "data"
    records = load_records(out / "dataset.jsonl")
    dataset_summary = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else {}
    holdout_family = dataset_summary.get("holdout_family")
    matrix_domain = dataset_summary.get("training_matrix_sizes", TRAIN_MATRIX_SIZES)
    vector_domain = dataset_summary.get("training_vector_sizes", TRAIN_VECTOR_SIZES)
    heldout, configurations, groups = GraphIndex(), GraphIndex(attributed=True), _TopologyGroups()
    for record in records:
        graph = Architecture.from_dict(record["architecture"])
        configurations.add(graph)
        groups.group(graph)
        if record["split"] != "train":
            heldout.add(graph)
    counters = Counter()
    appended = []
    for candidate in candidates:
        counters["candidates"] += 1
        raw_graph = candidate["architecture"]
        graph = raw_graph if isinstance(raw_graph, Architecture) else Architecture.from_dict(raw_graph)
        workload_raw = candidate["workload"]
        workload = workload_raw if isinstance(workload_raw, Workload) else Workload.from_dict(workload_raw)
        if holdout_family and holdout_family in graph.metadata.get("families", []):
            counters["heldout_family_rejected"] += 1
            continue
        if heldout.contains(graph):
            counters["heldout_topology_rejected"] += 1
            continue
        if ((workload.kind == "matmul" and any(v not in matrix_domain for v in (workload.m, workload.n, workload.k)))
                or (workload.kind != "matmul" and workload.size not in vector_domain)):
            counters["heldout_workload_rejected"] += 1
            continue
        if configurations.contains(graph):
            counters["duplicate_rejected"] += 1
            continue
        evaluation = candidate.get("evaluation", {})
        evaluation = evaluation.to_dict() if hasattr(evaluation, "to_dict") else evaluation
        if not evaluation.get("feasible") or candidate.get("evaluator_version", EVALUATOR_VERSION) != EVALUATOR_VERSION:
            counters["unevaluated_or_incompatible_rejected"] += 1
            continue
        if validate_graph(graph, max_nodes=int(dataset_summary.get("max_nodes", 24))):
            counters["invalid_rejected"] += 1
            continue
        record = copy.deepcopy(candidate)
        record.update({"architecture": graph.to_dict(), "workload": workload.to_dict(),
                       "evaluation": evaluation, "split": "train", "seed": candidate.get("seed", seed),
                       "dataset_seed": seed, "evaluator_version": EVALUATOR_VERSION,
                       "lineage": graph.metadata.get("lineage", []) + [{"operation": "discovery_feedback"}],
                       "topology_group": groups.group(graph), "topology_fingerprint": topology_fingerprint(graph),
                       "configuration_fingerprint": configuration_fingerprint(graph)})
        if hasattr(record.get("budget"), "to_dict"):
            record["budget"] = record["budget"].to_dict()
        record.setdefault("condition", {"objective": candidate.get("objective", "latency"),
                                        "area_budget": record.get("budget", {}).get("max_area", 10000.)})
        configurations.add(graph)
        appended.append(record)
    _write_jsonl(out / "dataset.jsonl", records + appended)
    result = {"appended": len(appended), "existing_records": len(records), "total_records": len(records) + len(appended),
              "heldout_records_unchanged": True, "new_evaluator_calls": 0,
              "accepted_feedback_evaluations_already_charged_online": len(appended), **dict(counters)}
    dataset_summary.update({"distinct_configurations": len(records) + len(appended),
                            "distinct_topologies": len(groups),
                            "split_records": dict(Counter(r["split"] for r in records + appended)),
                            "split_topologies": dict(Counter({r["topology_group"]: r["split"] for r in records + appended}.values())),
                            "feedback_records": dataset_summary.get("feedback_records", 0) + len(appended),
                            "feedback_evaluations_already_charged_online": dataset_summary.get("feedback_evaluations_already_charged_online", 0) + len(appended)})
    (out / "summary.json").write_text(json.dumps(dataset_summary, indent=2, sort_keys=True) + "\n")
    (out / "feedback-summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result
