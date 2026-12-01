import copy
import json

import pytest

from monolith.evaluator import (
    AnalyticalEvaluator,
    check_budget,
    check_executable,
    evaluate,
    wiring_demonstration,
)
from monolith.graph import Architecture, Edge, Node, validate_graph
from monolith.workload import ResourceBudget, Workload


def simple(kind="vector", capacity=4096, lanes=8):
    return Architecture(
        [Node(0, "io_in", {"bandwidth": 256}),
         Node(1, "scratchpad", {"capacity": capacity, "bandwidth": 256}),
         Node(2, kind, {"lanes": lanes, "bandwidth": 256}),
         Node(3, "io_out", {"bandwidth": 256})],
        [Edge(0, 1, 256), Edge(1, 2, 256), Edge(2, 3, 256)],
    )


def test_identical_inventory_wiring_changes_bottleneck():
    shared, wide, workload, budget = wiring_demonstration()
    assert shared.nodes == wide.nodes
    assert sorted(e.bandwidth for e in shared.edges) == sorted(e.bandwidth for e in wide.edges)
    assert validate_graph(shared) == validate_graph(wide) == []
    slow = evaluate(shared, workload, budget)
    fast = evaluate(wide, workload, budget)
    assert slow.feasible and fast.feasible
    assert slow.bottleneck == "input/link:1->2"
    assert fast.bottleneck == "compute"
    assert slow.latency > 10 * fast.latency
    assert slow.area == fast.area


def test_shared_saturated_link_is_charged_for_both_branches():
    shared, _, workload, budget = wiring_demonstration()
    result = evaluate(shared, workload, budget)
    phase = result.details["phases"]["input"]
    branch_bytes = [entry["input_bytes"] for entry in result.details["assignments"]]
    assert len(branch_bytes) == 2
    assert phase["edge_bytes"]["1->2"] == sum(branch_bytes) == 32768
    assert phase["resource_cycles"]["link:1->2"] == 32768  # 1 byte/cycle
    assert phase["service_cycles"] > max(branch_bytes)
    assert sum(branch_bytes) / phase["service_cycles"] <= 1


def test_structure_execution_budget_are_distinct():
    no_memory = Architecture([Node(0, "io_in"), Node(1, "vector"), Node(2, "io_out")],
                             [Edge(0, 1), Edge(1, 2)])
    assert validate_graph(no_memory) == []
    assert check_executable(no_memory, Workload("elementwise"))
    result = evaluate(no_memory, Workload("elementwise"))
    assert result.valid and not result.executable and not result.feasible
    graph = simple()
    tiny = ResourceBudget(max_area=1)
    assert not check_executable(graph, Workload("elementwise"))
    assert check_budget(graph, tiny)
    result = evaluate(graph, Workload("elementwise"), tiny)
    assert result.valid and result.executable and not result.feasible
    assert result.latency is not None


def test_resource_node_cap_does_not_change_structural_validity():
    result = evaluate(simple(), Workload("elementwise"), ResourceBudget(max_nodes=3))
    assert result.valid and result.executable and not result.feasible
    assert any("node count" in reason for reason in result.reasons)


def test_family_metadata_cannot_change_performance():
    graph = simple()
    other = copy.deepcopy(graph)
    other.metadata = {"family": "miraculous", "claimed_performance": 1e99}
    workload = Workload("matmul", m=24, n=40, k=16)
    assert evaluate(graph, workload).to_dict() == evaluate(other, workload).to_dict()


def test_renumbering_does_not_change_tied_route_performance():
    graph = Architecture(
        [Node(0, "io_in", {"bandwidth": 256}), Node(1, "scratchpad"), Node(2, "scratchpad"),
         Node(3, "vector", {"lanes": 64, "bandwidth": 256}),
         Node(4, "vector", {"lanes": 64, "bandwidth": 256}), Node(5, "io_out", {"bandwidth": 256})],
        [Edge(u, v, 256) for u, v in [(0, 1), (0, 2), (1, 3), (2, 3), (1, 4), (3, 5), (4, 5)]])
    renumber = {0: 18, 1: 70, 2: 20, 3: -5, 4: 50, 5: 19}
    changed = Architecture([Node(renumber[n.id], n.kind, n.attrs) for n in reversed(graph.nodes)],
                           [Edge(renumber[e.src], renumber[e.dst], e.bandwidth, e.kind) for e in reversed(graph.edges)])
    workload = Workload("elementwise")
    budget = ResourceBudget(offchip_bandwidth=256)
    a, b = evaluate(graph, workload, budget), evaluate(changed, workload, budget)
    for metric in ("latency", "energy", "area", "throughput", "utilization"):
        assert getattr(a, metric) == getattr(b, metric)


def test_incompatible_precision_and_compute_are_rejected():
    graph = simple("reduction")
    assert evaluate(graph, Workload("matmul")).executable is False
    graph = simple()
    graph.nodes[2].attrs["precision"] = 16
    assert evaluate(graph, Workload("elementwise", precision=32)).executable is False
    assert evaluate(graph, Workload("elementwise", precision=16)).feasible is True


def test_unrelated_compute_cannot_forward_operands():
    graph = Architecture([Node(0, "io_in"), Node(1, "scratchpad"), Node(2, "vector"),
                          Node(3, "matrix"), Node(4, "io_out")],
                         [Edge(0, 1), Edge(1, 2), Edge(2, 3), Edge(3, 4)])
    assert validate_graph(graph) == []
    assert not evaluate(graph, Workload("matmul")).executable


def test_matmul_storage_reuse_changes_traffic_and_latency():
    budget = ResourceBudget(offchip_bandwidth=16)
    small = evaluate(simple("matrix", capacity=64), Workload(), budget)
    large = evaluate(simple("matrix", capacity=65536), Workload(), budget)
    assert small.feasible and large.feasible
    assert small.details["offchip_bytes"] > large.details["offchip_bytes"]
    assert small.latency > large.latency
    assert small.area < large.area


def test_offchip_bandwidth_changes_latency():
    graph = simple()
    workload = Workload("elementwise")
    slow = evaluate(graph, workload, ResourceBudget(offchip_bandwidth=1))
    fast = evaluate(graph, workload, ResourceBudget(offchip_bandwidth=256))
    assert slow.latency > fast.latency
    assert slow.bottleneck == "input/offchip"


def test_reduction_maps_real_partial_merge_and_exact_operations():
    graph = Architecture(
        [Node(0, "io_in", {"bandwidth": 256}),
         Node(1, "scratchpad", {"bandwidth": 256}),
         Node(2, "reduction", {"lanes": 8, "bandwidth": 256}),
         Node(3, "reduction", {"lanes": 8, "bandwidth": 256}),
         Node(4, "reduction", {"lanes": 8, "bandwidth": 256}),
         Node(5, "io_out", {"bandwidth": 256})],
        [Edge(0, 1, 256), Edge(1, 2, 256), Edge(1, 3, 256),
         Edge(2, 4, 256), Edge(3, 4, 256), Edge(4, 5, 256)])
    workload = Workload("reduction", size=1001)
    result = evaluate(graph, workload, ResourceBudget(offchip_bandwidth=256))
    assert result.feasible
    assert result.details["mapped_operations"] == 1000
    assert result.details["merge_node_id"] == 4
    assert result.details["merge_operations"] == 1
    assert result.details["phases"]["partial"]["edge_bytes"] == {"2->4": 4., "3->4": 4.}
    assert result.details["phases"]["output"]["edge_bytes"] == {"4->5": 4.}
    assert sum(a["tasks"] for a in result.details["assignments"]) == 1001


def test_parallel_workers_cannot_delegate_reduction_merge_to_io():
    shared, _, _, budget = wiring_demonstration()
    result = evaluate(shared, Workload("reduction", size=2048), budget)
    assert result.feasible
    assert len(result.details["active_compute_nodes"]) == 1
    assert result.details["mapped_operations"] == 2047


@pytest.mark.parametrize("workload", [Workload(), Workload("elementwise", size=1), Workload("reduction", size=1)])
def test_metrics_finite_json_and_repeatable(workload):
    graph = simple()
    result = AnalyticalEvaluator().evaluate(graph, workload)
    assert result.feasible
    assert result.latency > 0 and result.energy > 0 and result.area > 0
    assert 0 <= result.utilization <= 1
    assert result.to_dict() == evaluate(graph, workload).to_dict()
    json.dumps(result.to_dict(), allow_nan=False)


def test_invalid_graph_returns_structured_failure_not_fake_metrics():
    graph = simple()
    graph.edges.append(Edge(2, 1))
    result = evaluate(graph, Workload())
    assert not result.valid and not result.executable and not result.feasible
    assert result.latency is None and result.energy is None
    assert result.reasons
    json.dumps(result.to_dict(), allow_nan=False)
