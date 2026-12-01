"""Independent necessary-input bounds; not tests derived from the traffic code."""
import copy

import pytest

from monolith.evaluator import (
    EVALUATOR_VERSION, LEGACY_EVALUATOR_VERSION, _matmul_operand_lower_bound,
    evaluate, evaluate_legacy_v01,
)
from monolith.graph import Architecture, Edge, Node
from monolith.workload import ResourceBudget, Workload


def two_workers(second_kind="matrix", first_lanes=64, second_lanes=64):
    return Architecture(
        [Node(0, "io_in", {"bandwidth": 256}),
         Node(1, "scratchpad", {"capacity": 1048576, "bandwidth": 256}),
         Node(2, "matrix", {"lanes": first_lanes, "bandwidth": 256}),
         Node(3, second_kind, {"lanes": second_lanes, "bandwidth": 256}),
         Node(4, "io_out", {"bandwidth": 256})],
        [Edge(u, v, 256) for u, v in [(0, 1), (1, 2), (1, 3), (2, 4), (3, 4)]],
    )


@pytest.mark.parametrize("m,n,k,outputs,expected", [
    (64, 64, 64, 1, 512),  # one C element needs one full A row and B column
    (64, 64, 64, 2, 768),  # two outputs can share one row or column, not both
    (3, 7, 5, 9, 120),    # best support is 3 x 3 => six full K-length vectors
    (3, 7, 5, 21, 200),   # all outputs require all input operands
    (1, 7, 5, 7, 160),
    (3, 1, 5, 3, 80),
])
def test_operand_bound_independent_small_shapes(m, n, k, outputs, expected):
    assert _matmul_operand_lower_bound(Workload(m=m, n=n, k=k), outputs) == expected


def test_two_workers_each_need_real_operands_not_fraction_of_global_inputs():
    graph = two_workers()
    workload = Workload(m=64, n=64, k=64)
    budget = ResourceBudget(offchip_bandwidth=256)
    legacy, corrected = evaluate_legacy_v01(graph, workload, budget), evaluate(graph, workload, budget)
    assert legacy.feasible and corrected.feasible
    # 2048 distinct output positions cannot use fewer than 91 row/column
    # vectors in a 64x64 matrix (45x45 < 2048; 45x46 >= 2048).
    assert [a["tasks"] for a in corrected.details["assignments"]] == [2048, 2048]
    assert all(a["input_bytes"] == 91 * 64 * 4 for a in corrected.details["assignments"])
    assert corrected.details["phases"]["input"]["edge_bytes"]["0->1"] == 2 * 91 * 64 * 4
    assert legacy.details["offchip_bytes"] < corrected.details["offchip_bytes"]
    assert corrected.latency > legacy.latency
    assert corrected.area == legacy.area
    assert corrected.details["mapped_operations"] == legacy.details["mapped_operations"] == 2 * 64**3
    assert corrected.details["evaluator_version"] == EVALUATOR_VERSION
    assert legacy.details["evaluator_version"] == LEGACY_EVALUATOR_VERSION


@pytest.mark.parametrize("m,outputs,minimum_bytes", [(32, 1, 512), (64, 2, 768)])
def test_tiny_worker_shards_cannot_reuse_an_impossibly_large_tile(m, outputs, minimum_bytes):
    graph = two_workers("vector", first_lanes=32, second_lanes=1)
    workload = Workload(m=m, n=64, k=64)
    corrected = evaluate(graph, workload)
    worker = next(a for a in corrected.details["assignments"] if a["kind"] == "vector")
    assert worker["tasks"] == outputs
    assert worker["input_bytes"] >= minimum_bytes
    legacy = evaluate_legacy_v01(graph, workload)
    old_worker = next(a for a in legacy.details["assignments"] if a["kind"] == "vector")
    assert old_worker["input_bytes"] < minimum_bytes


def test_non_matmul_metrics_are_unchanged_by_operand_correction():
    graph = two_workers("vector", first_lanes=32, second_lanes=1)
    for workload in [Workload("elementwise", size=257), Workload("reduction", size=257)]:
        before, after = evaluate_legacy_v01(graph, workload).to_dict(), evaluate(graph, workload).to_dict()
        before["details"]["evaluator_version"] = after["details"]["evaluator_version"]
        assert before == after


def test_corrected_bound_is_invariant_to_node_numbers_and_order():
    graph = two_workers()
    remap = {0: 90, 1: 8, 2: 17, 3: 1, 4: -3}
    changed = Architecture([Node(remap[n.id], n.kind, copy.deepcopy(n.attrs)) for n in reversed(graph.nodes)],
                           [Edge(remap[e.src], remap[e.dst], e.bandwidth, e.kind) for e in reversed(graph.edges)])
    a, b = evaluate(graph, Workload()), evaluate(changed, Workload())
    for metric in ["latency", "energy", "area", "throughput", "utilization"]:
        assert getattr(a, metric) == getattr(b, metric)
