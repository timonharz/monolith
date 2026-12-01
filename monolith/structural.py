"""Bounded structural comparisons with explicit, replayable edit scripts.

The reported edit count is an upper bound under a documented unit-cost model,
not an optimal graph-edit distance. Exact typed isomorphism is checked separately.
No model predictions or evaluator values enter matching or nearest-neighbor search.
"""
from __future__ import annotations

from collections import Counter
import copy
import math
from typing import Any, Iterable

import networkx as nx
import numpy as np

from .graph import (Architecture, COMPUTE_TYPES, Edge, MEMORY_TYPES, Node,
                    TRANSPORT_TYPES, configuration_fingerprint,
                    topology_fingerprint)

STRUCTURAL_VERSION = "monolith-structural-v0.1"


def structural_features(graph: Architecture) -> dict[str, Any]:
    """Permutation-invariant counts; path motifs are syntactic, not execution proof."""
    nodes = {node.id: node for node in graph.nodes}
    types = Counter(node.kind for node in graph.nodes)
    typed_edges = Counter(f"{nodes[e.src].kind}|{e.kind}|{nodes[e.dst].kind}" for e in graph.edges)
    incoming, outgoing = Counter(e.dst for e in graph.edges), Counter(e.src for e in graph.edges)
    degrees = Counter(f"{n.kind}|in={incoming[n.id]}|out={outgoing[n.id]}" for n in graph.nodes)
    data_in: dict[int, list[int]] = {n.id: [] for n in graph.nodes}
    data_out: dict[int, list[int]] = {n.id: [] for n in graph.nodes}
    for edge in graph.edges:
        if edge.kind == "data":
            data_in[edge.dst].append(edge.src)
            data_out[edge.src].append(edge.dst)
    motifs, functional = Counter(), Counter()
    for middle in nodes:
        for source in data_in[middle]:
            for target in data_out[middle]:
                kinds = (nodes[source].kind, nodes[middle].kind, nodes[target].kind)
                key = ">".join(kinds)
                motifs[key] += 1
                if any(k in COMPUTE_TYPES for k in kinds) and any(k in TRANSPORT_TYPES for k in kinds):
                    functional[key] += 1
    count = len(graph.nodes)
    entropy = -sum((value / count) * math.log2(value / count) for value in types.values()) if count else 0.
    return {
        "node_count": count, "edge_count": len(graph.edges),
        "type_counts": dict(sorted(types.items())),
        "typed_edge_counts": dict(sorted(typed_edges.items())),
        "degree_pattern_counts": dict(sorted(degrees.items())),
        "data_path_motifs": dict(sorted(motifs.items())),
        "functional_subgraph_motifs": dict(sorted(functional.items())),
        "component_type_count": len(types), "component_type_entropy_bits": entropy,
        "connectivity_pattern_count": len(degrees),
        "data_path_motif_count": len(motifs),
        "functional_motif_count": len(functional),
        "motif_definition": "Directed two-edge/three-node numeric-data paths; functional requires compute plus transport/storage. These are syntactic motifs, not verified reusable programs.",
    }


def feature_distance(left: dict, right: dict) -> float:
    """Sum of per-feature-family normalized L1 count distances (range 0..4)."""
    distance = 0.
    for name in ("type_counts", "typed_edge_counts", "degree_pattern_counts", "data_path_motifs"):
        a, b = left.get(name, {}), right.get(name, {})
        denominator = max(1, sum(a.values()) + sum(b.values()))
        distance += sum(abs(a.get(k, 0) - b.get(k, 0)) for k in a.keys() | b.keys()) / denominator
    return distance


def _graph_match(reference: Architecture, candidate: Architecture, attributed: bool) -> dict[int, int] | None:
    node_match = lambda a, b: a["kind"] == b["kind"] and (not attributed or a["attrs"] == b["attrs"])
    edge_match = lambda a, b: a["kind"] == b["kind"] and (not attributed or a["bandwidth"] == b["bandwidth"])
    matcher = nx.algorithms.isomorphism.DiGraphMatcher(reference.to_networkx(), candidate.to_networkx(),
                                                       node_match=node_match, edge_match=edge_match)
    return dict(matcher.mapping) if matcher.is_isomorphic() else None


def _mapping_cost(reference: Architecture, candidate: Architecture, mapping: dict[int, int]) -> tuple[int, int]:
    left, right = {n.id: n for n in reference.nodes}, {n.id: n for n in candidate.nodes}
    target_edges = {(e.src, e.dst): e for e in candidate.edges}
    source_edges = {(mapping[e.src], mapping[e.dst]): e for e in reference.edges
                    if e.src in mapping and e.dst in mapping}
    node_edits = len(left) + len(right) - 2 * len(mapping)
    node_edits += sum(left[src].kind != right[dst].kind for src, dst in mapping.items())
    removed_incident_edges = sum(e.src not in mapping or e.dst not in mapping for e in reference.edges)
    edge_edits = removed_incident_edges + len(source_edges.keys() ^ target_edges.keys())
    edge_edits += sum(source_edges[key].kind != target_edges[key].kind for key in source_edges.keys() & target_edges.keys())
    attributes = sum(sum(a.attrs.get(k) != b.attrs.get(k) for k in a.attrs.keys() | b.attrs.keys())
                     for src, dst in mapping.items() for a, b in [(left[src], right[dst])])
    attributes += sum(source_edges[key].bandwidth != target_edges[key].bandwidth
                      for key in source_edges.keys() & target_edges.keys())
    return node_edits + edge_edits, attributes


def _neighborhoods(graph: Architecture) -> dict[int, Counter]:
    kinds = {n.id: n.kind for n in graph.nodes}
    features = {n.id: Counter() for n in graph.nodes}
    for e in graph.edges:
        features[e.src][("out", e.kind, kinds[e.dst])] += 1
        features[e.dst][("in", e.kind, kinds[e.src])] += 1
    return features


def _approximate_mapping(reference: Architecture, candidate: Architecture) -> dict[int, int]:
    """Greedy role/neighborhood correspondence with at most four swap passes."""
    left, right = {n.id: n for n in reference.nodes}, {n.id: n for n in candidate.nodes}
    ls, rs = _neighborhoods(reference), _neighborhoods(candidate)
    choices = []
    for src, a in left.items():
        for dst, b in right.items():
            mismatch = sum(abs(ls[src][k] - rs[dst][k]) for k in ls[src].keys() | rs[dst].keys())
            # Strongly prefer preserving I/O boundary identity; otherwise a type
            # substitution is permitted and explicitly charged by the edit count.
            boundary = 1000 if a.kind != b.kind and ({a.kind, b.kind} & {"io_in", "io_out"}) else 0
            cost = boundary + 8 * (a.kind != b.kind) + mismatch
            attr = sum(a.attrs.get(k) != b.attrs.get(k) for k in a.attrs.keys() | b.attrs.keys())
            choices.append((cost, attr, a.kind, b.kind, src, dst))
    mapping, used = {}, set()
    for *_, src, dst in sorted(choices):
        if src not in mapping and dst not in used:
            mapping[src] = dst
            used.add(dst)
    cost = _mapping_cost(reference, candidate, mapping)
    for _ in range(4):
        best_mapping, best_cost = None, cost
        mapped = sorted(mapping)
        # Pair swaps and exchanges with unmatched vertices make the initial
        # neighborhood match sensitive to actual connectivity, not just counts.
        for i, src in enumerate(mapped):
            for other in mapped[i + 1:]:
                trial = dict(mapping)
                trial[src], trial[other] = trial[other], trial[src]
                value = _mapping_cost(reference, candidate, trial)
                if value < best_cost:
                    best_mapping, best_cost = trial, value
            for dst in sorted(set(right) - set(mapping.values())):
                trial = {**mapping, src: dst}
                value = _mapping_cost(reference, candidate, trial)
                if value < best_cost:
                    best_mapping, best_cost = trial, value
            for other in sorted(set(left) - set(mapping)):
                trial = dict(mapping)
                trial[other] = trial.pop(src)
                value = _mapping_cost(reference, candidate, trial)
                if value < best_cost:
                    best_mapping, best_cost = trial, value
        if best_mapping is None:
            break
        mapping, cost = best_mapping, best_cost
    return mapping


def structural_comparison(reference: Architecture, candidate: Architecture) -> dict[str, Any]:
    """Show actual edits under a bounded correspondence; node IDs cost nothing.

    Unit operations: add/remove node, substitute node type, add/remove edge,
    substitute edge kind. Incident edge deletion is explicitly charged even when
    deleting its node. Attribute edits are counted separately per named value.
    """
    topology_equal = topology_fingerprint(reference) == topology_fingerprint(candidate)
    config_equal = configuration_fingerprint(reference) == configuration_fingerprint(candidate)
    mapping = _graph_match(reference, candidate, True) if config_equal else None
    exact_config = mapping is not None
    if mapping is None and topology_equal:
        mapping = _graph_match(reference, candidate, False)
    exact_topology = mapping is not None
    mapping_method = "exact_attributed_isomorphism" if exact_config else "exact_typed_isomorphism" if exact_topology else "greedy_neighborhood_plus_bounded_local_swaps"
    if mapping is None:
        mapping = _approximate_mapping(reference, candidate)
    left, right = {n.id: n for n in reference.nodes}, {n.id: n for n in candidate.nodes}
    edits = {name: [] for name in ("nodes_deleted", "nodes_added", "node_type_changes", "node_attribute_changes",
                                   "edges_deleted", "edges_added", "edge_kind_changes", "edge_attribute_changes")}
    for src, node in sorted(left.items()):
        if src not in mapping:
            edits["nodes_deleted"].append(node.to_dict())
            continue
        dst, other = mapping[src], right[mapping[src]]
        if node.kind != other.kind:
            edits["node_type_changes"].append({"reference_id": src, "candidate_id": dst, "before": node.kind, "after": other.kind})
        for name in sorted(node.attrs.keys() | other.attrs.keys()):
            if node.attrs.get(name) != other.attrs.get(name):
                edits["node_attribute_changes"].append({"reference_id": src, "candidate_id": dst, "attribute": name,
                                                        "before": node.attrs.get(name), "after": other.attrs.get(name)})
    edits["nodes_added"] = [node.to_dict() for dst, node in sorted(right.items()) if dst not in mapping.values()]
    target_edges = {(e.src, e.dst): e for e in candidate.edges}
    covered = set()
    for edge in sorted(reference.edges, key=lambda e: (e.src, e.dst)):
        pair = (mapping.get(edge.src), mapping.get(edge.dst))
        if pair not in target_edges:
            edits["edges_deleted"].append(edge.to_dict())
            continue
        covered.add(pair)
        other = target_edges[pair]
        if edge.kind != other.kind:
            edits["edge_kind_changes"].append({"src": pair[0], "dst": pair[1], "before": edge.kind, "after": other.kind})
        if edge.bandwidth != other.bandwidth:
            edits["edge_attribute_changes"].append({"src": pair[0], "dst": pair[1], "attribute": "bandwidth", "before": edge.bandwidth, "after": other.bandwidth})
    edits["edges_added"] = [edge.to_dict() for pair, edge in sorted(target_edges.items()) if pair not in covered]
    structural, attributes = _mapping_cost(reference, candidate, mapping)
    return {
        "version": STRUCTURAL_VERSION,
        "exact_topology_match": exact_topology, "exact_configuration_match": exact_config,
        "node_mapping": {str(k): v for k, v in sorted(mapping.items())},
        "mapping_method": mapping_method,
        "structural_edit_distance": structural, "attribute_edit_distance": attributes,
        "structural_distance_is_upper_bound": not exact_topology,
        "optimal_ged_computed": False,
        "total_edit_upper_bound": structural + attributes,
        "distance_definition": "Unit node/edge insertions, deletions, type/kind substitutions under reported correspondence; attributes counted separately. Incident edges are charged. Exact zero for isomorphism; otherwise an upper bound, not optimal graph-edit distance.",
        "edit_operations": edits,
        "reference_topology_fingerprint": topology_fingerprint(reference),
        "candidate_topology_fingerprint": topology_fingerprint(candidate),
        "reference_features": structural_features(reference),
        "candidate_features": structural_features(candidate),
        "candidate_metadata": copy.deepcopy(candidate.metadata),
    }


def apply_structural_edits(reference: Architecture, comparison: dict) -> Architecture:
    """Replay the saved correspondence and edits, useful for auditing comparisons."""
    mapping = {int(k): v for k, v in comparison["node_mapping"].items()}
    edits = comparison["edit_operations"]
    nodes = {mapping[n.id]: Node(mapping[n.id], n.kind, copy.deepcopy(n.attrs)) for n in reference.nodes if n.id in mapping}
    for change in edits["node_type_changes"]:
        nodes[change["candidate_id"]].kind = change["after"]
    for change in edits["node_attribute_changes"]:
        nodes[change["candidate_id"]].attrs[change["attribute"]] = change["after"]
    for node in edits["nodes_added"]:
        nodes[node["id"]] = Node(**node)
    removed = {(e["src"], e["dst"]) for e in edits["edges_deleted"]}
    edges = {(mapping[e.src], mapping[e.dst]): Edge(mapping[e.src], mapping[e.dst], e.bandwidth, e.kind)
             for e in reference.edges if (e.src, e.dst) not in removed and e.src in mapping and e.dst in mapping}
    for change in edits["edge_kind_changes"]:
        edges[change["src"], change["dst"]].kind = change["after"]
    for change in edits["edge_attribute_changes"]:
        edges[change["src"], change["dst"]].bandwidth = change["after"]
    for edge in edits["edges_added"]:
        edges[edge["src"], edge["dst"]] = Edge(**edge)
    return Architecture(list(nodes.values()), list(edges.values()), copy.deepcopy(comparison.get("candidate_metadata", {})))


def _histogram(raw: dict) -> Counter:
    nodes = {n["id"]: n["kind"] for n in raw["nodes"]}
    result = Counter({f"node:{k}": v for k, v in Counter(nodes.values()).items()})
    result.update(f"edge:{nodes[e['src']]}|{e.get('kind', 'data')}|{nodes[e['dst']]}" for e in raw["edges"])
    return result


class TrainingStructureIndex:
    """Reusable dense type/edge histogram matrix; no evaluator targets in ranking."""
    def __init__(self, records: Iterable[dict]):
        self.records = list(records)
        histograms = [_histogram(record["architecture"]) for record in self.records]
        self.vocabulary = sorted({k for histogram in histograms for k in histogram})
        self.columns = {key: i for i, key in enumerate(self.vocabulary)}
        self.matrix = np.zeros((len(histograms), len(self.vocabulary)), dtype=np.int16)
        self.topology_buckets: dict[str, list[int]] = {}
        for index, (histogram, record) in enumerate(zip(histograms, self.records)):
            for key, value in histogram.items():
                self.matrix[index, self.columns[key]] = value
            fingerprint = record.get("topology_fingerprint")
            if fingerprint is None:
                fingerprint = topology_fingerprint(Architecture.from_dict(record["architecture"]))
            self.topology_buckets.setdefault(fingerprint, []).append(index)

    def histogram_nearest(self, graph: Architecture, limit: int = 12) -> list[dict]:
        histogram = _histogram(graph.to_dict())
        vector = np.array([histogram[k] for k in self.vocabulary], dtype=np.int16)
        extra = sum(v for k, v in histogram.items() if k not in self.columns)
        distances = np.abs(self.matrix - vector).sum(axis=1) + extra
        # Stable ties remain in corpus order; exact topology buckets are added by
        # nearest_training before detailed matching, so renumbering is not missed.
        order = np.argsort(distances, kind="stable")[:max(0, limit)]
        return [{"training_index": int(i), "histogram_distance": int(distances[i])} for i in order]


def nearest_training(graph: Architecture, records: Iterable[dict] | TrainingStructureIndex,
                     limit: int = 3, shortlist: int = 12) -> list[dict]:
    """Approximate nearest corpus graphs with exact matches included explicitly.

    Histograms shortlist candidates, followed by the explicit edit upper bound.
    This is not a claim of globally optimal nearest graph under optimal GED.
    """
    if limit < 1 or shortlist < 1:
        raise ValueError("limit and shortlist must be positive")
    index = records if isinstance(records, TrainingStructureIndex) else TrainingStructureIndex(records)
    initial = index.histogram_nearest(graph, max(limit, shortlist))
    ids = {row["training_index"] for row in initial}
    ids.update(index.topology_buckets.get(topology_fingerprint(graph), []))
    distances = {row["training_index"]: row["histogram_distance"] for row in initial}
    results = []
    for number in sorted(ids):
        raw = index.records[number]["architecture"]
        comparison = structural_comparison(Architecture.from_dict(raw), graph)
        results.append({"training_index": number, "histogram_distance": distances.get(number, 0),
                        "structural_edit_distance": comparison["structural_edit_distance"],
                        "attribute_edit_distance": comparison["attribute_edit_distance"],
                        "comparison": comparison, "training_architecture": copy.deepcopy(raw),
                        "search_scope": "Type/edge histogram shortlist plus all matching topology-fingerprint buckets; bounded correspondence, not optimal GED"})
    results.sort(key=lambda row: (row["structural_edit_distance"], row["attribute_edit_distance"], row["training_index"]))
    return results[:limit]
