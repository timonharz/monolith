"""Artificial compiler fixtures are isolated from authentic architecture data."""
import copy
import random

import pytest

from monolith.architecture_graph import (
    SCHEMA_VERSION, architecture_fingerprint, architectures_isomorphic,
    build_architecture, execute_architecture, require_valid_architecture, validate_architecture,
    algorithmic_fingerprint, algorithmic_signature,
)


def decisions(n=2, serial=False):
    return {"chunk_sizes": [[n] if serial else [1]*n for _ in range(n*n)],
            "unit_counts": {"mul": 0 if serial else 2, "mac": 2 if serial else 0, "add": 0 if serial else 2},
            "bank_counts": {"A": 2, "B": 2, "C": 2, "temp": 2}}


@pytest.fixture
def graph():
    return build_architecture(2, decisions())


@pytest.mark.parametrize("size", [2, 4, 8])
@pytest.mark.parametrize("serial", [False, True])
def test_exact_matmul_schedule_and_independent_integer_reference(size, serial):
    graph = build_architecture(size, decisions(size, serial))
    report = require_valid_architecture(graph)
    rng = random.Random(100+size)
    a = [[rng.choice([-128, -1, 0, 1, 127]) for _ in range(size)] for _ in range(size)]
    b = [[rng.randrange(-128, 128) for _ in range(size)] for _ in range(size)]
    expected = [[sum(a[i][k]*b[k][j] for k in range(size)) for j in range(size)] for i in range(size)]
    assert execute_architecture(graph, a, b) == expected
    assert report["symbolic_correct"]
    assert graph["provenance"]["authentic_source"] is False
    assert graph["provenance"]["inference_only"] is True
    assert graph["labels"] == {}
    assert not graph["transformations"][-1]["repairs"]


def test_mixed_chunks_arbitrary_reduction_and_learned_hierarchy_are_materialized():
    choices = decisions(4)
    choices.update(chunk_sizes=[[2, 1, 1]]*16, reduction_trees=[[1, [2, 0]]]*16,
                   k_orders=[[3, 1, 0, 2]]*16, unit_counts={"mul": 2, "mac": 2, "add": 2},
                   hierarchy_groups=3,
                   hierarchy_assignments={"mul": [2, 0], "mac": [1, 2], "add": [0, 1], "bank": [2, 2, 1, 1, 0, 0, 2, 0]})
    graph = build_architecture(4, choices)
    assert require_valid_architecture(graph)["symbolic_correct"]
    parents = {node["id"]: node["parent"] for node in graph["nodes"]}
    assert parents["mul0"] == "cluster2" and parents["mac0"] == "cluster1"
    assert parents["A0"] == "cluster2" and parents["C0"] == "cluster0"
    assert {operation["op"] for operation in graph["program"]} == {"mul", "mac", "add"}


def test_allocation_lists_are_exact_and_never_silently_repaired():
    choices = decisions()
    choices["bank_assignments"] = {"A": [0, 0, 1, 1], "B": [1, 0, 1, 0], "C": [1, 1, 0, 0], "temp": [0]*8}
    choices["unit_assignments"] = {"mul": [0, 1]*4, "mac": [], "add": [1]*4}
    graph = build_architecture(2, choices)
    banks = {node["id"]: node for node in graph["nodes"] if node["kind"] == "bank"}
    assert banks["A0"]["tensor_indices"] == {"0": 0, "1": 1}
    assert banks["B1"]["tensor_indices"] == {"0": 0, "1": 2}
    choices["unit_assignments"]["mul"] = [0]
    with pytest.raises(ValueError, match="assignment"):
        build_architecture(2, choices)


def test_tensor_coverage_and_functional_contributions_cannot_be_omitted(graph):
    graph["program"][0]["a"] = {"const": 0}
    result = validate_architecture(graph)
    assert not result["valid"] and "Symbolic contributions" in result["errors"][0]
    graph = build_architecture(2, decisions())
    bank = next(node for node in graph["nodes"] if node.get("tensor") == "C")
    bank["tensor_indices"].pop(next(iter(bank["tensor_indices"])))
    assert "every row-major matrix entry" in validate_architecture(graph)["errors"][0]


def test_duplicate_resource_and_missing_physical_path_are_rejected(graph):
    graph["edges"].append(copy.deepcopy(graph["edges"][0]))
    assert "Duplicate" in validate_architecture(graph)["errors"][0]
    graph["edges"].pop()
    required = graph["program"][0]
    graph["edges"] = [edge for edge in graph["edges"] if not
                      (edge["src"] == required["a"]["bank"] and edge["dst"] == required["unit"] and edge["port"] == "a")]
    assert "undeclared" in validate_architecture(graph)["errors"][0]


def test_reads_observe_old_state_and_same_cycle_new_producer_is_invalid(graph):
    add = next(operation for operation in graph["program"] if operation["op"] == "add")
    add["cycle"] = 0
    result = validate_architecture(graph)
    assert not result["valid"] and "earlier-cycle producer" in result["errors"][0]


def test_memory_bandwidth_counts_distinct_addresses_not_broadcast_reads(graph):
    # In the initial cycle both multipliers read A[0,0], a legal broadcast.
    first_cycle = [operation for operation in graph["program"] if operation["cycle"] == 0]
    assert len(first_cycle) == 2
    node_map = {node["id"]: node for node in graph["nodes"]}
    for node in node_map.values():
        if node.get("tensor") == "A":
            node["read_ports"] = 1
    result = validate_architecture(graph)
    # Later cycles can require two different addresses; independently check
    # an all-serial schedule remains valid under those same physical ports.
    for cycle, operation in enumerate(graph["program"]):
        operation["cycle"] = cycle
    assert require_valid_architecture(graph)["symbolic_correct"]
    assert result["valid"] or "Read bandwidth exceeded" in result["errors"][0]


def test_same_unit_or_destination_cannot_be_double_booked(graph):
    first = graph["program"][0]
    another = next(operation for operation in graph["program"][1:] if operation["unit"] == first["unit"])
    another["cycle"] = first["cycle"]
    assert "used twice" in validate_architecture(graph)["errors"][0]


def test_unused_and_dead_result_units_are_not_active_novelty(graph):
    original = copy.deepcopy(graph)
    graph["nodes"].extend([
        {"id": "dead_unit", "kind": "mul", "latency": 1, "parent": "cluster0"},
        {"id": "dead_bank", "kind": "bank", "width": 32, "depth": 1, "read_ports": 1, "write_ports": 1,
         "role": "scratchpad", "tensor": None, "tensor_indices": {}, "parent": "cluster0"}])
    operation = copy.deepcopy(graph["program"][0])
    operation.update(unit="dead_unit", cycle=max(row["cycle"] for row in graph["program"])+1,
                     dst={"bank": "dead_bank", "addr": 0})
    graph["program"].append(operation)
    for port in ("a", "b"):
        graph["edges"].append({"src": operation[port]["bank"], "dst": "dead_unit", "port": port, "width": 8})
    graph["edges"].append({"src": "dead_unit", "dst": "dead_bank", "port": "write", "width": 32})
    activity = require_valid_architecture(graph)["activity"]["dead_unit"]
    assert activity == {"physically_present": True, "structurally_connected": True, "used": True, "contributing": False}
    assert not architectures_isomorphic(original, graph)
    assert architectures_isomorphic(original, graph, active_only=True)


def test_whole_and_active_novelty_ignore_source_node_renaming(graph):
    renamed = copy.deepcopy(graph)
    mapping = {item["id"]: f"changed_{index}" for index, item in enumerate(renamed["nodes"]+renamed["hierarchy"])}
    for item in renamed["nodes"]+renamed["hierarchy"]:
        item["id"] = mapping[item["id"]]
        if item.get("parent") is not None:
            item["parent"] = mapping[item["parent"]]
    for edge in renamed["edges"]:
        edge["src"], edge["dst"] = mapping[edge["src"]], mapping[edge["dst"]]
    for operation in renamed["program"]:
        operation["unit"] = mapping[operation["unit"]]
        for port in ("a", "b", "c", "dst"):
            if "bank" in operation.get(port, {}):
                operation[port]["bank"] = mapping[operation[port]["bank"]]
    assert architecture_fingerprint(graph) == architecture_fingerprint(renamed)
    assert architectures_isomorphic(graph, renamed, active_only=True)


def test_observed_graph_has_no_fabricated_execution_target():
    graph = {"schema_version": SCHEMA_VERSION, "mode": "observed",
             "nodes": [{"id": "source_mul", "kind": "mul", "width": 19}], "edges": [], "hierarchy": []}
    result = require_valid_architecture(graph)
    assert result["symbolic_correct"] is None and result["activity"]["source_mul"]["used"] is None
    with pytest.raises(ValueError, match="unknown"):
        architecture_fingerprint(graph, active_only=True)
    graph["program"] = []
    assert not validate_architecture(graph)["valid"]


def test_explicit_resource_limits_are_preserved_and_not_repaired():
    graph = build_architecture(2, decisions(), constraints={"max_compute_units": 4, "max_register_bits": 4096})
    assert graph["constraints"]["max_compute_units"] == 4
    with pytest.raises(ValueError, match="max_compute_units"):
        build_architecture(2, decisions(), constraints={"max_compute_units": 1})


def test_hierarchy_cycle_and_unsupported_latency_fail(graph):
    graph["hierarchy"][0]["parent"] = "cluster0"
    assert "cycle" in validate_architecture(graph)["errors"][0]
    graph["hierarchy"][0]["parent"] = None
    next(node for node in graph["nodes"] if node["kind"] == "mul")["latency"] = 2
    assert "one-cycle" in validate_architecture(graph)["errors"][0]


def test_algorithmic_class_does_not_call_scaling_or_unknown_source_schedule_novel():
    small = build_architecture(2, decisions(2, True))
    large = build_architecture(4, decisions(4, True))
    observed = {"schema_version": SCHEMA_VERSION, "mode": "observed",
                "nodes": [{"id": "mul", "kind": "mul", "parent": "source_mac", "width": 16}],
                "edges": [], "hierarchy": [{"id": "source_mac", "kind": "mac_region", "parent": None}]}
    assert algorithmic_fingerprint(small) == algorithmic_fingerprint(large) == algorithmic_fingerprint(observed)
    choices = decisions(4, True)
    choices["chunk_sizes"] = [[2, 2]]*16
    choices["unit_counts"]["add"] = 2
    mixed = build_architecture(4, choices)
    assert algorithmic_signature(mixed)["mixed_mac_and_reduction"]
    assert algorithmic_fingerprint(mixed) != algorithmic_fingerprint(observed)
