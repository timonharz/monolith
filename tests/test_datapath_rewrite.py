"""Reorganization tests; all fixtures are excluded from authentic training."""
import copy
import json

import pytest

from monolith.corpus_scaling_backend import compile_graph, validate_graph
from monolith.corpus_scaling_identity import active_isomorphic, active_summary
from monolith.datapath_rewrite import (
    add_unused_unit, bypass_partial_sum, multiplication_events, rename_graph, rewrite_split_sums,
)


def running_fixture():
    banks = [{"id": tensor, "width": 8, "depth": 16, "read_ports": 4, "write_ports": 1,
              "tensor": tensor, "tensor_indices": {str(i): i for i in range(16)}} for tensor in "AB"]
    banks += [{"id": f"acc{out}", "width": 32, "depth": 1, "read_ports": 1,
               "write_ports": 1, "init": 0} for out in range(16)]
    units = []
    for out in range(16):
        units += [{"id": f"m{out}", "kind": "mul", "width": 16, "input_widths": {"a": 8, "b": 8}},
                  {"id": f"s{out}", "kind": "add", "width": 32, "input_widths": {"a": 32, "b": 32}}]
    cycles = []
    for k in range(4):
        bindings, writes = {}, []
        for out in range(16):
            i, j = divmod(out, 4)
            bindings[f"m{out}"] = {"a": {"bank": "A", "addr": 4*i+k},
                                    "b": {"bank": "B", "addr": 4*k+j}}
            bindings[f"s{out}"] = {"a": {"bank": f"acc{out}", "addr": 0}, "b": {"unit": f"m{out}"}}
            writes.append({"bank": f"acc{out}", "addr": 0, "value": {"unit": f"s{out}"}})
        cycles.append({"bindings": bindings, "writes": writes})
    return {"schema": "corpus-scaling-scheduled-v1", "size": 4, "banks": banks,
            "units": units, "cycles": cycles,
            "outputs": [{"bank": f"acc{out}", "addr": 0} for out in range(16)],
            "provenance": {"record_class": "verification_fixture", "excluded_training": True}}


def rename(graph):
    renamed = copy.deepcopy(graph)
    names = {item["id"]: f"arbitrary_resource_{index}" for index, item in enumerate(graph["banks"]+graph["units"])}
    def visit(value):
        if isinstance(value, dict):
            return {names.get(key, key) if key not in {"id", "bank", "unit"} else key:
                    names.get(item, item) if key in {"id", "bank", "unit"} and isinstance(item, str) else visit(item)
                    for key, item in value.items()}
        if isinstance(value, list):
            return [visit(item) for item in value]
        return value
    return visit(renamed)


def test_rewrite_reads_architecture_file_and_preserves_all_products(tmp_path):
    original = running_fixture()
    path = tmp_path/"A.json"
    path.write_text(json.dumps(original))
    serialized = path.read_bytes()
    candidate = rewrite_split_sums(path)
    assert path.read_bytes() == serialized
    assert original == json.loads(path.read_text())
    assert multiplication_events(original) == multiplication_events(candidate)
    assert len(multiplication_events(candidate)) == 64
    assert candidate["units"] == original["units"]
    assert len(candidate["banks"]) == len(original["banks"])+32
    assert len(candidate["cycles"]) == 5
    assert validate_graph(candidate)["valid"]
    audit = candidate["rewrite_audit"]
    assert audit["merge_cycle"] == 4 and audit["new_arithmetic_units"] == 0
    assert audit["multiplication_events_preserved"]
    assert candidate["provenance"]["authentic_source"] is False
    assert candidate["provenance"]["training_eligible"] is False
    assert candidate["provenance"]["neural_discovery"] is False


def test_actual_tensor_k_routes_determine_branch_not_cycle_number():
    original = running_fixture()
    original["cycles"] = [original["cycles"][k] for k in (1, 0, 3, 2)]
    candidate = rewrite_split_sums(original)
    recurrence = candidate["rewrite_audit"]["output_recurrences"][0]
    assert [event["k"] for event in recurrence["events"]] == [1, 0, 3, 2]
    assert [event["parity"] for event in recurrence["events"]] == ["odd", "even", "odd", "even"]
    for event in recurrence["events"]:
        step = candidate["cycles"][event["cycle"]]
        assert step["bindings"][event["adder"]][event["feedback_port"]] == event["partial_register"]
        assert step["writes"][event["write_index"]]["bank"] == event["partial_register"]["bank"]
    merge = candidate["cycles"][4]["bindings"][recurrence["adder"]]
    assert merge == {"a": recurrence["partials"]["even"], "b": recurrence["partials"]["odd"]}


def test_rewrite_is_name_independent_and_does_not_mutate_input():
    original = running_fixture()
    before = copy.deepcopy(original)
    candidate = rewrite_split_sums(original)
    renamed = rename(original)
    assert active_isomorphic(original, renamed)
    assert active_isomorphic(candidate, rewrite_split_sums(renamed))
    assert original == before
    assert not active_isomorphic(original, candidate)


def test_idle_units_and_names_are_not_active_reorganization():
    original = running_fixture()
    idle = copy.deepcopy(original)
    idle["units"].append({"id": "unused", "kind": "mul", "width": 16,
                          "input_widths": {"a": 8, "b": 8}})
    assert active_isomorphic(original, idle)
    assert active_isomorphic(original, rename(original))
    assert active_isomorphic(rewrite_split_sums(original), rewrite_split_sums(idle))
    assert not active_isomorphic(original, rewrite_split_sums(original))
    assert active_summary(original)["active_register_writes"] == 64
    assert active_summary(rewrite_split_sums(original))["active_register_writes"] == 80


def test_root_source_design_observations_and_cosmetic_helpers():
    from monolith.datapath_graphs import design_a
    original = design_a()
    candidate = rewrite_split_sums(original)
    assert candidate["observation"]["products"] == original["observation"]["products"]
    assert set(candidate["observation"]["registers"]) == {"even", "odd", "merged"}
    assert candidate["observation"]["registers"]["merged"] == original["outputs"][0]
    renamed = rename_graph(candidate)
    assert validate_graph(renamed)["valid"]
    assert active_isomorphic(candidate, renamed)
    assert active_isomorphic(candidate, add_unused_unit(candidate))
    assert validate_graph(bypass_partial_sum(renamed))["valid"]
    unit_ids = {unit["id"] for unit in renamed["units"]}
    assert set(renamed["observation"]["products"].values()) <= unit_ids
    assert set(renamed["observation"]["combinations"].values()) <= unit_ids


def test_unsupported_or_malformed_recursions_fail_without_fallback():
    malformed = running_fixture()
    malformed["cycles"][1]["bindings"]["s0"]["a"] = {"bank": "acc1", "addr": 0}
    with pytest.raises(ValueError, match="same local accumulator"):
        rewrite_split_sums(malformed)
    duplicate = running_fixture()
    for out in range(16):
        duplicate["cycles"][2]["bindings"][f"m{out}"] = copy.deepcopy(duplicate["cycles"][1]["bindings"][f"m{out}"])
    with pytest.raises(ValueError, match="repeats or omits"):
        rewrite_split_sums(duplicate)
    wrong_product = running_fixture()
    wrong_product["banks"][1]["read_ports"] = 16
    wrong_product["cycles"][0]["bindings"]["m0"]["b"]["addr"] = 4
    with pytest.raises(ValueError, match="Product routes"):
        rewrite_split_sums(wrong_product)
    unknown = running_fixture()
    unknown["banks"][2].pop("init")
    with pytest.raises(ValueError, match="Invalid input architecture"):
        rewrite_split_sums(unknown)
    truncated = running_fixture()
    truncated["units"][0]["width"] = 8
    with pytest.raises(ValueError, match="truncated products"):
        rewrite_split_sums(truncated)


def test_negative_control_preserves_products_and_compiles(tmp_path):
    good = rewrite_split_sums(running_fixture())
    bad = bypass_partial_sum(good)
    assert multiplication_events(good) == multiplication_events(bad)
    assert compile_graph(bad, tmp_path/"faulty")["status"] == "complete"
    assert bad["negative_control"]["expected_witness_C00"] == 26
    assert bad["negative_control"]["correct_witness_C00"] == 70
    assert bad["provenance"]["record_class"] == "verification_only_negative_control"
    for recurrence in bad["rewrite_audit"]["output_recurrences"]:
        merge = bad["cycles"][4]["bindings"][recurrence["adder"]]
        assert merge["a"] == recurrence["partials"]["even"]
        assert merge["b"] == {"const": 0, "width": 32}
    assert good["cycles"][4]["bindings"]["s0"]["b"] != {"const": 0, "width": 32}


def test_native_rewrite_and_negative_control_use_independent_reference(tmp_path):
    from monolith.real_eda import discover_toolchain
    from monolith.architecture_verification import verify_rtl
    tools = discover_toolchain()
    if not tools["available"] or not all(tools["tools"].get(name) for name in ("iverilog", "vvp")):
        pytest.skip("Native simulator unavailable")
    candidate = rewrite_split_sums(running_fixture())
    compiled = compile_graph(candidate, tmp_path/"C")
    observed = verify_rtl(compiled["rtl_files"], compiled["top"], 4, tmp_path/"verify-C", samples=4)
    assert observed["status"] == "pass", observed
    assert set(observed["metrics"]["latency_cycles"]) == {6}
    faulty = compile_graph(bypass_partial_sum(candidate), tmp_path/"bad")
    failed = verify_rtl(faulty["rtl_files"], faulty["top"], 4, tmp_path/"verify-bad", samples=4)
    assert failed["status"] == "fail" and "output differs" in failed["failure"]
