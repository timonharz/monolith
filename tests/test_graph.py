import copy

import pytest

from monolith.graph import (
    Architecture, Edge, GraphIndex, Node, canonical_order,
    configuration_fingerprint, edge_allowed, isomorphic, topology_fingerprint,
    validate_graph,
)
from monolith.workload import ResourceBudget, Workload


def architecture():
    return Architecture(
        [Node(0, "io_in"), Node(1, "scratchpad"), Node(2, "vector"), Node(3, "io_out")],
        [Edge(0, 1), Edge(1, 2), Edge(2, 3)],
        {"family": "test", "seed": 42},
    )


def renumber(graph):
    mapping = {0: 88, 1: -4, 2: 171, 3: 12}
    return Architecture(
        [Node(mapping[n.id], n.kind, n.attrs) for n in reversed(graph.nodes)],
        [Edge(mapping[e.src], mapping[e.dst], e.bandwidth, e.kind) for e in reversed(graph.edges)],
        copy.deepcopy(graph.metadata),
    )


def test_renumbering_never_creates_discovery():
    original = architecture()
    relabeled = renumber(original)
    for attributed, fingerprint in [(False, topology_fingerprint), (True, configuration_fingerprint)]:
        index = GraphIndex(attributed=attributed)
        assert index.add(original)
        assert not index.add(relabeled)
        assert index.contains(relabeled)
        assert len(index) == 1
        assert fingerprint(original) == fingerprint(relabeled)
        assert isomorphic(original, relabeled, attributed=attributed)
    assert canonical_order(original).to_dict() == canonical_order(relabeled).to_dict()


def test_capacity_is_configuration_not_topology():
    original = architecture()
    larger = copy.deepcopy(original)
    larger.nodes[1].attrs["capacity"] = 65536
    assert topology_fingerprint(original) == topology_fingerprint(larger)
    assert isomorphic(original, larger)
    assert configuration_fingerprint(original) != configuration_fingerprint(larger)
    assert not isomorphic(original, larger, attributed=True)


def test_hash_collision_requires_actual_isomorphism(monkeypatch):
    import monolith.graph as module
    monkeypatch.setattr(module, "_fingerprint", lambda graph, attributed: "forced-collision")
    first = architecture()
    second = copy.deepcopy(first)
    second.nodes[2].kind = "matrix"
    index = GraphIndex()
    assert index.add(first)
    assert index.add(second)
    assert not index.add(renumber(first))
    assert len(index) == 2


def test_stable_json_and_independent_copies():
    original = architecture()
    serialized = original.to_json()
    assert Architecture.from_json(serialized).to_json() == serialized
    shuffled = Architecture(list(reversed(original.nodes)), list(reversed(original.edges)), original.metadata)
    assert shuffled.to_json() == serialized
    value = original.to_dict()
    value["nodes"][0]["attrs"]["lanes"] = 64
    assert original.nodes[0].attrs["lanes"] == 1


def test_structural_validity_does_not_require_compute():
    graph = Architecture([Node(0, "io_in"), Node(1, "io_out")], [Edge(0, 1)])
    assert validate_graph(graph) == []


@pytest.mark.parametrize("fault, phrase", [
    (lambda g: g.edges.append(Edge(2, 1)), "acyclic"),
    (lambda g: g.edges.append(Edge(0, 99)), "missing node"),
    (lambda g: g.edges.append(Edge(0, 1)), "duplicate edge"),
    (lambda g: g.nodes[2].attrs.update(lanes=3), "bounded vocabulary"),
    (lambda g: g.nodes[1].attrs.update(capacity=0), "positive"),
    (lambda g: g.nodes[2].attrs.update(capacity=256), "only defined for storage"),
    (lambda g: g.nodes.append(Node(4, "router")), "connected"),
    (lambda g: g.nodes[2].attrs.update(precision=True), "bounded vocabulary"),
])
def test_invalid_graphs(fault, phrase):
    graph = architecture()
    fault(graph)
    assert any(phrase in error for error in validate_graph(graph))


def test_control_ports_are_not_data_ports():
    graph = architecture()
    graph.nodes.append(Node(4, "control"))
    graph.edges.extend([Edge(0, 4, kind="control"), Edge(4, 2, kind="control")])
    assert validate_graph(graph) == []
    graph.edges[-1].kind = "data"
    assert any("incompatible data ports" in reason for reason in validate_graph(graph))
    assert not edge_allowed("io_out", "scalar")
    assert not edge_allowed("scalar", "io_in")


def test_canonical_io_boundaries_with_control_only_roots_and_sinks():
    graph = architecture()
    graph.nodes.extend([Node(4, "control"), Node(5, "control")])
    graph.edges.extend([Edge(4, 2, kind="control"), Edge(2, 5, kind="control")])
    assert validate_graph(graph) == []
    ordered = canonical_order(graph)
    assert ordered.nodes[0].kind == "io_in"
    assert ordered.nodes[-1].kind == "io_out"
    assert all(edge.src < edge.dst for edge in ordered.edges)
    assert isomorphic(graph, ordered, attributed=True)


def test_index_stores_snapshot():
    graph = architecture()
    original = copy.deepcopy(graph)
    index = GraphIndex()
    index.add(graph)
    graph.nodes[2].kind = "matrix"
    assert index.contains(original)
    assert not index.contains(graph)


def test_workload_and_budget_validation():
    workload = Workload(m=8, n=16, k=4)
    assert workload.operation_count() == 1024
    assert workload.input_bytes() == (8 * 4 + 4 * 16) * 4
    assert workload.output_bytes() == 8 * 16 * 4
    assert len(workload.features()) == 8
    assert Workload.from_dict(workload.to_dict()) == workload
    assert Workload(kind="vector").kind == "elementwise"
    assert Workload(kind="reduction", size=8).operation_count() == 7
    assert Workload(kind="elementwise", m=3).features() == Workload(kind="elementwise", m=7).features()
    with pytest.raises(ValueError):
        Workload(size=0)
    with pytest.raises(ValueError):
        ResourceBudget(max_area=float("inf"))
    with pytest.raises(ValueError):
        ResourceBudget(offchip_bandwidth=0)
    assert ResourceBudget.from_dict(ResourceBudget().to_dict()) == ResourceBudget()
