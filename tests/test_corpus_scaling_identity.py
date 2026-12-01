"""Identity fixtures only; these generated graphs never enter training."""
import copy

import pytest

from monolith.architecture_graph import matmul_workload, require_valid_architecture
from monolith.corpus_scaling_identity import active_fingerprint, active_isomorphic, active_summary


def serial_graph(*, chain=False, split_units=False):
    n = 4
    banks = [{"id": tensor, "kind": "bank", "width": 8 if tensor in "AB" else 32,
              "depth": n*n, "read_ports": 1, "write_ports": 1,
              "role": "operand" if tensor in "AB" else "result", "tensor": tensor,
              "tensor_indices": {str(i): i for i in range(n*n)}} for tensor in "ABC"]
    banks.append({"id": "temp", "kind": "bank", "width": 32, "depth": n*n*(n-1),
                  "read_ports": 1, "write_ports": 1, "role": "scratchpad", "tensor": None})
    units = [{"id": "mac0", "kind": "mac", "latency": 1}]
    if split_units:
        units.append({"id": "mac1", "kind": "mac", "latency": 1})
    operations, routes = [], {}
    for output in range(n*n):
        row, column = divmod(output, n)
        previous = {"const": 0}
        for k in range(n):
            destination = ({"bank": "temp", "addr": output*(n-1)+k} if chain and k < n-1
                           else {"bank": "C", "addr": output})
            unit = f"mac{output % 2}" if split_units else "mac0"
            operation = {"op": "mac", "cycle": len(operations), "unit": unit,
                         "a": {"bank": "A", "addr": row*n+k},
                         "b": {"bank": "B", "addr": k*n+column},
                         "c": copy.deepcopy(previous), "dst": destination}
            operations.append(operation)
            for port in "abc":
                if "bank" in operation[port]:
                    bank = operation[port]["bank"]
                    routes[bank, unit, port] = {"src": bank, "dst": unit, "port": port,
                                              "width": 32 if port == "c" else 8}
            routes[unit, destination["bank"], "write"] = {"src": unit, "dst": destination["bank"], "port": "write", "width": 32}
            previous = destination
    result = {"schema_version": "monolith-architecture-v03", "mode": "executable",
              "workload": matmul_workload(n), "nodes": banks+units,
              "hierarchy": [], "edges": list(routes.values()), "program": operations,
              "provenance": {"authentic_source": False, "inference_only": True, "unit_test_only": True}}
    require_valid_architecture(result)
    return result


def test_renaming_reordering_hierarchy_roles_and_idle_hardware_do_not_create_diversity():
    original = serial_graph()
    changed = copy.deepcopy(original)
    mapping = {node["id"]: f"renamed_{index}" for index, node in enumerate(reversed(changed["nodes"]))}
    changed["hierarchy"] = [{"id": "cosmetic", "kind": "arbitrary_group"}]
    for node in changed["nodes"]:
        node["id"] = mapping[node["id"]]
        node["parent"] = "cosmetic"
        if node["kind"] == "bank":
            node["role"] = "scratchpad"
            node["depth"] += 10
            node["read_ports"] += 2
    changed["nodes"].reverse()
    changed["nodes"].append({"id": "unused_arithmetic", "kind": "mac", "latency": 1})
    for edge in changed["edges"]:
        edge["src"], edge["dst"] = mapping[edge["src"]], mapping[edge["dst"]]
    for operation in changed["program"]:
        operation["unit"] = mapping[operation["unit"]]
        for port in ("a", "b", "c", "dst"):
            if "bank" in operation[port]:
                operation[port]["bank"] = mapping[operation[port]["bank"]]
    changed["program"].reverse()
    assert active_isomorphic(original, changed)
    assert active_fingerprint(original) == active_fingerprint(changed)


def test_schedule_changes_are_distinct_despite_identical_static_resources_and_routes():
    original = serial_graph()
    changed = copy.deepcopy(original)
    for operation in changed["program"]:
        operation["cycle"] *= 2
    assert original["nodes"] == changed["nodes"] and original["edges"] == changed["edges"]
    assert not active_isomorphic(original, changed)
    assert active_fingerprint(original) != active_fingerprint(changed)


def test_consistent_bank_address_permutation_is_only_a_renaming():
    original = serial_graph(chain=True)
    changed = copy.deepcopy(original)
    depth = {node["id"]: node["depth"] for node in changed["nodes"] if node["kind"] == "bank"}
    for node in changed["nodes"]:
        if node["kind"] == "bank":
            node["tensor_indices"] = {str(node["depth"]-1-int(address)): index
                                      for address, index in node.get("tensor_indices", {}).items()}
    for operation in changed["program"]:
        # References can alias in an in-memory fixture. Rewrite each independently.
        for port in ("a", "b", "c", "dst"):
            reference = operation[port]
            if "bank" in reference:
                operation[port] = {"bank": reference["bank"], "addr": depth[reference["bank"]]-1-reference["addr"]}
    assert active_isomorphic(original, changed)
    assert active_fingerprint(original) == active_fingerprint(changed)


def test_recurrent_accumulator_aliasing_differs_from_moving_partial_sums():
    stationary, moving = serial_graph(), serial_graph(chain=True)
    assert not active_isomorphic(stationary, moving)
    assert active_summary(stationary)["active_storage_slots"] == 48
    assert active_summary(moving)["active_storage_slots"] == 96
    assert active_summary(stationary)["contributing_operations"] == active_summary(moving)["contributing_operations"] == 64


def test_physical_compute_sharing_is_preserved_even_for_identical_operation_cycles():
    shared, split = serial_graph(), serial_graph(split_units=True)
    assert not active_isomorphic(shared, split)
    assert active_summary(shared)["active_units"] == 1
    assert active_summary(split)["active_units"] == 2


def test_noncontributing_operation_and_its_resources_are_ignored():
    original = serial_graph()
    changed = copy.deepcopy(original)
    changed["nodes"].append({"id": "dead_mac", "kind": "mac", "latency": 1})
    changed["edges"] += [{"src": tensor, "dst": "dead_mac", "port": tensor.lower(), "width": 8} for tensor in "AB"]
    changed["edges"].append({"src": "dead_mac", "dst": "temp", "port": "write", "width": 32})
    changed["program"].append({"op": "mac", "unit": "dead_mac", "cycle": 0,
                               "a": {"bank": "A", "addr": 0}, "b": {"bank": "B", "addr": 0},
                               "c": {"const": 0}, "dst": {"bank": "temp", "addr": 0}})
    assert active_isomorphic(original, changed)


def test_observed_or_functionally_invalid_graph_cannot_claim_active_identity():
    observed = serial_graph()
    observed["mode"] = "observed"
    observed.pop("program")
    with pytest.raises(ValueError, match="execution evidence"):
        active_fingerprint(observed)
    wrong = serial_graph()
    wrong["program"][0]["a"]["addr"] = 1
    with pytest.raises(ValueError, match="matrix product"):
        active_fingerprint(wrong)


def scheduled_graph(*, recurrent=False):
    """Authenticity-excluded N=2 functional fixture for the generic backend."""
    banks = [{"id": name, "width": 8, "depth": 4, "read_ports": 4, "write_ports": 1,
              "tensor": name, "tensor_indices": {str(i): i for i in range(4)}} for name in "AB"]
    banks += [{"id": name, "width": 32, "depth": 4, "read_ports": 4, "write_ports": 4}
              for name in ("C", "P")]
    units = [{"id": f"m{o}_{k}", "kind": "mul", "width": 32, "input_widths": {"a": 8, "b": 8}}
             for o in range(4) for k in range(2)]
    units += [{"id": f"add{o}", "kind": "add", "width": 32, "input_widths": {"a": 32, "b": 32}}
              for o in range(4)]
    cycles = [{"bindings": {}, "writes": []} for _ in range(2)]
    for output in range(4):
        row, column = divmod(output, 2)
        for k in range(2):
            cycle = k if recurrent else 0
            cycles[cycle]["bindings"][f"m{output}_{k}"] = {
                "a": {"bank": "A", "addr": row*2+k}, "b": {"bank": "B", "addr": k*2+column}}
        cycle = 1 if recurrent else 0
        cycles[cycle]["bindings"][f"add{output}"] = {
            "a": {"bank": "C", "addr": output} if recurrent else {"unit": f"m{output}_0"},
            "b": {"unit": f"m{output}_1"}}
        if recurrent:
            cycles[0]["writes"].append({"bank": "C", "addr": output, "value": {"unit": f"m{output}_0"}})
            cycles[1]["writes"].append({"bank": "C", "addr": output, "value": {"unit": f"add{output}"}})
        else:
            cycles[0]["writes"].append({"bank": "P", "addr": output, "value": {"unit": f"add{output}"}})
            cycles[1]["writes"].append({"bank": "C", "addr": output, "value": {"bank": "P", "addr": output}})
    return {"schema": "corpus-scaling-scheduled-v1", "size": 2, "banks": banks,
            "units": units, "cycles": cycles, "outputs": [{"bank": "C", "addr": i} for i in range(4)],
            "provenance": {"authentic_source": False, "inference_only": True, "unit_test_only": True}}


def test_generic_same_cycle_dag_and_previous_edge_recurrence_remain_different():
    dot_pipeline, recurrent = scheduled_graph(), scheduled_graph(recurrent=True)
    assert not active_isomorphic(dot_pipeline, recurrent)
    assert active_summary(dot_pipeline)["active_banks"] == 4
    assert active_summary(recurrent)["active_banks"] == 3
    assert active_summary(dot_pipeline)["active_register_writes"] == 8


def test_generic_zero_padding_and_overwritten_values_do_not_inflate_diversity():
    original = scheduled_graph()
    changed = copy.deepcopy(original)
    changed["units"] += [
        {"id": "padded_mul", "kind": "mul", "width": 32, "input_widths": {"a": 8, "b": 8}},
        {"id": "padded_add", "kind": "add", "width": 32, "input_widths": {"a": 32, "b": 32}}]
    changed["cycles"][0]["bindings"]["padded_mul"] = {
        "a": {"bank": "A", "addr": 0}, "b": {"const": 0, "width": 8}}
    changed["cycles"][0]["bindings"]["padded_add"] = {
        "a": {"unit": "add0"}, "b": {"unit": "padded_mul"}}
    changed["cycles"][0]["writes"][0]["value"] = {"unit": "padded_add"}
    # This register value is overwritten at cycle 1 before any read.
    changed["cycles"][0]["writes"].append({"bank": "C", "addr": 0, "value": {"unit": "m0_0"}})
    assert active_isomorphic(original, changed)
    assert active_fingerprint(original) == active_fingerprint(changed)


def test_generic_renamed_resources_and_consistent_addresses_are_cosmetic():
    original = scheduled_graph()
    changed = copy.deepcopy(original)
    mapping = {resource["id"]: f"new{index}" for index, resource in enumerate(changed["banks"]+changed["units"])}
    def ref(reference):
        if "bank" in reference:
            reference["bank"] = mapping[reference["bank"]]
            reference["addr"] = 3-reference["addr"]
        if "unit" in reference:
            reference["unit"] = mapping[reference["unit"]]
    for bank in changed["banks"]:
        bank["id"] = mapping[bank["id"]]
        if "tensor_indices" in bank:
            bank["tensor_indices"] = {str(3-int(address)): index for address, index in bank["tensor_indices"].items()}
    for unit in changed["units"]:
        unit["id"] = mapping[unit["id"]]
    for cycle in changed["cycles"]:
        cycle["bindings"] = {mapping[name]: operands for name, operands in cycle["bindings"].items()}
        for operands in cycle["bindings"].values():
            for reference in operands.values():
                ref(reference)
        for write in cycle["writes"]:
            ref(write)
            ref(write["value"])
    for output in changed["outputs"]:
        ref(output)
    changed["banks"].reverse()
    changed["units"].reverse()
    changed["hierarchy"] = [{"name": "purely_cosmetic"}]
    assert active_isomorphic(original, changed)
    assert active_fingerprint(original) == active_fingerprint(changed)


def test_generic_clocked_delay_cannot_be_replaced_by_same_cycle_dependency():
    original = scheduled_graph()
    changed = copy.deepcopy(original)
    changed["cycles"].insert(1, {"bindings": {}, "writes": []})
    assert not active_isomorphic(original, changed)


def test_generic_invalid_read_before_write_is_rejected():
    invalid = scheduled_graph()
    invalid["cycles"][0]["bindings"]["add0"]["a"] = {"bank": "C", "addr": 0}
    with pytest.raises(ValueError, match="Read before"):
        active_fingerprint(invalid)
