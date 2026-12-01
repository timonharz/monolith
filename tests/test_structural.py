import copy
import json

import pytest

from monolith.graph import Architecture, Edge, Node, isomorphic
from monolith.structural import (
    TrainingStructureIndex, apply_structural_edits, feature_distance,
    nearest_training, structural_comparison, structural_features,
)


def chain():
    return Architecture([Node(0, "io_in"), Node(1, "scratchpad"), Node(2, "vector"), Node(3, "io_out")],
                        [Edge(0, 1), Edge(1, 2), Edge(2, 3)], {"source": "test"})


def rename(graph):
    mapping = {node.id: 100 - 7 * index for index, node in enumerate(graph.nodes)}
    return Architecture([Node(mapping[n.id], n.kind, dict(n.attrs)) for n in reversed(graph.nodes)],
                        [Edge(mapping[e.src], mapping[e.dst], e.bandwidth, e.kind) for e in reversed(graph.edges)],
                        copy.deepcopy(graph.metadata))


def test_renumbered_isomorphic_graph_has_zero_distance_and_replay():
    original = chain()
    target = rename(original)
    result = structural_comparison(original, target)
    assert result["exact_topology_match"] and result["exact_configuration_match"]
    assert result["structural_edit_distance"] == result["attribute_edit_distance"] == 0
    assert not any(result["edit_operations"].values())
    # A serialized report still replays to the exact attributed target IDs.
    result = json.loads(json.dumps(result))
    assert apply_structural_edits(original, result).to_dict() == target.to_dict()
    assert structural_features(original) == structural_features(target)


def test_parameter_change_is_separate_from_topology_and_replayable():
    original = chain()
    target = rename(original)
    memory = next(n for n in target.nodes if n.kind == "scratchpad")
    memory.attrs["capacity"] = 65536
    target.edges[0].bandwidth = 64
    result = structural_comparison(original, target)
    assert result["exact_topology_match"] and not result["exact_configuration_match"]
    assert result["structural_edit_distance"] == 0
    assert result["attribute_edit_distance"] == 2
    assert apply_structural_edits(original, result).to_dict() == target.to_dict()


def wiring_pair():
    # Both have identical inventory and edge count;
    # router outdegrees differ, and these directed typed graphs are not isomorphic.
    nodes = [Node(0, "io_in"), Node(1, "scratchpad"), Node(2, "router"), Node(3, "router"),
             Node(4, "vector"), Node(5, "vector"), Node(6, "io_out")]
    common = [Edge(0, 1), Edge(1, 2), Edge(1, 3), Edge(4, 6), Edge(5, 6)]
    return (Architecture(nodes, common + [Edge(2, 4), Edge(2, 5), Edge(3, 4)]),
            Architecture(copy.deepcopy(nodes), common + [Edge(2, 4), Edge(3, 5), Edge(2, 6)]))


def test_wiring_changes_have_explicit_edits_and_exact_reconstruction():
    original, target = wiring_pair()
    assert not isomorphic(original, target)
    assert structural_features(original)["type_counts"] == structural_features(target)["type_counts"]
    result = structural_comparison(original, target)
    assert result["structural_edit_distance"] > 0
    assert not result["exact_topology_match"]
    assert result["edit_operations"]["edges_deleted"] or result["edit_operations"]["edge_kind_changes"]
    assert apply_structural_edits(original, result).to_dict() == target.to_dict()


def test_same_typed_edge_histogram_can_have_positive_structural_distance():
    # Biregular edge-count signatures alone do not determine graph wiring.
    nodes = [Node(0, "io_in"), Node(1, "scratchpad"), *[Node(i, "router") for i in range(2, 5)],
             *[Node(i, "vector") for i in range(5, 8)], Node(8, "io_out")]
    common = [Edge(0, 1), *[Edge(1, i) for i in range(2, 5)], *[Edge(i, 8) for i in range(5, 8)]]
    a = Architecture(nodes, common + [Edge(2, 5), Edge(2, 6), Edge(2, 7), Edge(3, 5), Edge(4, 5)])
    b = Architecture(copy.deepcopy(nodes), common + [Edge(2, 5), Edge(2, 6), Edge(3, 6), Edge(3, 7), Edge(4, 5)])
    assert structural_features(a)["typed_edge_counts"] == structural_features(b)["typed_edge_counts"]
    assert not isomorphic(a, b)
    comparison = structural_comparison(a, b)
    assert comparison["structural_edit_distance"] > 0
    assert apply_structural_edits(a, comparison).to_dict() == b.to_dict()


@pytest.mark.parametrize("change", ["add_node", "delete_node", "type", "edge_kind"])
def test_all_structural_operation_types_replay(change):
    original = chain()
    target = copy.deepcopy(original)
    if change == "add_node":
        target.nodes.append(Node(8, "router"))
        target.edges.remove(target.edges[1])
        target.edges.extend([Edge(1, 8, 32), Edge(8, 2, 64)])
    elif change == "delete_node":
        target.nodes = [n for n in target.nodes if n.id != 1]
        target.edges = [Edge(0, 2), Edge(2, 3)]
    elif change == "type":
        target.nodes[2].kind = "matrix"
    else:
        target.edges[1].kind = "control"
    result = structural_comparison(original, target)
    assert result["structural_edit_distance"] > 0
    structural_names = ["nodes_deleted", "nodes_added", "node_type_changes", "edges_deleted", "edges_added", "edge_kind_changes"]
    assert result["structural_edit_distance"] == sum(len(result["edit_operations"][k]) for k in structural_names)
    assert apply_structural_edits(original, result).to_dict() == target.to_dict()


def test_motifs_and_diversity_are_explicit_and_permutation_invariant():
    graph = chain()
    features = structural_features(graph)
    assert features["type_counts"]["scratchpad"] == 1
    assert features["data_path_motifs"]["io_in>scratchpad>vector"] == 1
    assert features["functional_subgraph_motifs"]["scratchpad>vector>io_out"] == 1
    assert features["component_type_count"] == 4
    assert features["component_type_entropy_bits"] == 2
    assert feature_distance(features, structural_features(rename(graph))) == 0
    changed = copy.deepcopy(graph)
    changed.nodes[2].kind = "matrix"
    assert feature_distance(features, structural_features(changed)) > 0


def test_nearest_shortlist_uses_exact_match_buckets_and_no_performance_labels():
    graph = chain()
    alternatives = []
    for bandwidth in (1, 2, 4, 8, 16):
        other = copy.deepcopy(graph)
        other.edges[0].bandwidth = bandwidth
        alternatives.append({"architecture": other.to_dict(), "evaluation": {"latency": 10**12 - bandwidth}})
    # Exact reference is outside a one-row histogram shortlist.
    alternatives.append({"architecture": rename(graph).to_dict(), "evaluation": {"latency": 1e20}})
    index = TrainingStructureIndex(alternatives)
    result = nearest_training(graph, index, limit=1, shortlist=1)
    assert result[0]["comparison"]["exact_configuration_match"]
    assert result[0]["structural_edit_distance"] == result[0]["attribute_edit_distance"] == 0
    assert result[0]["training_index"] in (4, 5)
    assert nearest_training(graph, [], limit=1) == []


def test_nearest_rejects_invalid_bounds():
    with pytest.raises(ValueError):
        nearest_training(chain(), [], limit=0)
