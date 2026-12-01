"""Generated regression fixtures only; these graphs are never training records."""
import copy

import pytest

from monolith import real_eda
from monolith.architecture_graph import SCHEMA_VERSION, build_architecture, validate_architecture
from monolith.architecture_verification import verify_rtl
from monolith.corpus_scaling_backend import compile_graph, validate_graph
from monolith.decoder_backend_bridge import adapt_legacy_graph


def fixture_graph(serial=True, size=2):
    return build_architecture(size, {
        "chunk_sizes": [[size] if serial else [1]*size for _ in range(size*size)],
        "unit_counts": {"mul": 0 if serial else 2, "mac": 2 if serial else 0,
                        "add": 0 if serial else 2},
        "bank_counts": {"A": 2, "B": 2, "C": 2, "temp": 2}})


def test_bridge_preserves_input_storage_operations_cycles_and_never_mutates():
    source = fixture_graph(size=4)
    # Preserve leading and interior idle cycles, and an unsorted program list.
    for operation in source["program"]:
        operation["cycle"] = 2*operation["cycle"] + 1
    source["program"].reverse()
    before = copy.deepcopy(source)
    result = adapt_legacy_graph(source)
    assert source == before
    assert validate_graph(result)["valid"]
    assert result["cycles"][0] == {"bindings": {}, "writes": []}
    audit = result["bridge_audit"]
    assert audit["program_cycles"] == max(op["cycle"] for op in source["program"])+1
    assert audit["repairs"] == [] and audit["rescheduled_operations"] == 0
    assert audit["added_bank_storage_bits"] == 0
    old_banks = {n["id"]: n for n in source["nodes"] if n["kind"] == "bank"}
    for bank in result["banks"]:
        old = old_banks[bank["id"]]
        for field in ("width", "depth", "read_ports", "write_ports"):
            assert bank[field] == old[field]
        if old["tensor"] in ("A", "B"):
            assert bank["tensor_indices"] == old["tensor_indices"]
        else:
            assert bank["init"] == 0
    for old, mapped in zip(source["program"], audit["operations"]):
        assert mapped["source_operation"] == old
        assert mapped["source_cycle"] == mapped["compiled_cycle"] == old["cycle"]
        step = result["cycles"][old["cycle"]]
        assert mapped["write"] in step["writes"]
        assert mapped["write"]["bank"] == old["dst"]["bank"]
        assert mapped["write"]["addr"] == old["dst"]["addr"]
        assert all(step["bindings"][name] == bindings for name, bindings in mapped["bindings"].items())
    # Returned nested data does not alias the source either.
    result["bridge_audit"]["operations"][0]["source_operation"]["cycle"] = -1
    assert source == before


def test_mac_decomposition_routes_are_explicit_and_collisions_are_avoided():
    source = fixture_graph()
    source["nodes"].append({"id": "mac0__mul8", "kind": "add", "latency": 1})
    result = adapt_legacy_graph(source)
    names = [unit["id"] for unit in result["units"]]
    assert len(names) == len(set(names))
    assert "mac0__mul8_1" in names and "mac0__mul8" in names
    first = next(item for item in result["bridge_audit"]["operations"]
                 if item["source_operation"]["unit"] == "mac0")
    product, adder = first["generic_units"]
    assert first["bindings"][adder]["a"] == {"unit": product}
    assert first["bindings"][adder]["b"] == {"const": 0, "width": 32}
    assert first["write"]["value"] == {"unit": adder}
    assert result["bridge_audit"]["added_generic_units_from_mac_decomposition"] == 2
    c_routes = [route for route in result["bridge_audit"]["routes"]
                if route["source_route"]["port"] == "c"]
    assert c_routes and all(route["compiled_route"]["port"] == "b" for route in c_routes)


def test_missing_mac_c_means_explicit_zero_and_direct_mul_add_are_unchanged():
    source = fixture_graph()
    initial = next(op for op in source["program"] if op.get("c") == {"const": 0})
    del initial["c"]
    result = adapt_legacy_graph(source)
    assert any(item["implicit_c_zero"] for item in result["bridge_audit"]["operations"])
    direct = adapt_legacy_graph(fixture_graph(serial=False))
    assert direct["bridge_audit"]["added_generic_units_from_mac_decomposition"] == 0
    assert {u["kind"] for u in direct["units"]} == {"mul", "add"}
    assert all(len(item["generic_units"]) == 1 for item in direct["bridge_audit"]["operations"])


def test_C_tensor_indices_determine_output_order_and_wrong_math_is_not_repaired():
    source = fixture_graph()
    for bank in source["nodes"]:
        if bank.get("tensor") == "C":
            bank["tensor_indices"] = {address: 3-index for address, index in bank["tensor_indices"].items()}
    assert not validate_architecture(source)["valid"]
    result = adapt_legacy_graph(source)
    assert result["bridge_audit"]["mathematical_correctness_checked"] is False
    for bank in source["nodes"]:
        if bank.get("tensor") == "C":
            for address, index in bank["tensor_indices"].items():
                assert result["outputs"][index] == {"bank": bank["id"], "addr": int(address)}


def test_observed_unknown_primitive_partial_input_and_invalid_constraints_reject():
    observed = {"schema_version": SCHEMA_VERSION, "mode": "observed",
                "nodes": [{"id": "source_mul", "kind": "mul"}], "edges": [], "hierarchy": []}
    with pytest.raises(ValueError, match="observed source graphs"):
        adapt_legacy_graph(observed)
    source = fixture_graph()
    source["nodes"][0]["kind"] = "unknown"
    with pytest.raises(ValueError, match="Unsupported executable primitive"):
        adapt_legacy_graph(source)
    source = fixture_graph()
    next(n for n in source["nodes"] if n.get("tensor") == "A")["depth"] += 1
    with pytest.raises(ValueError, match="Partially mapped input"):
        adapt_legacy_graph(source)
    source = fixture_graph()
    source["constraints"] = {"max_compute_units": 1}
    with pytest.raises(ValueError, match="exceeds max_compute_units"):
        adapt_legacy_graph(source)


def test_unused_empty_input_bank_preserves_storage_and_zero_initialization():
    source = fixture_graph()
    extra = copy.deepcopy(next(n for n in source["nodes"] if n.get("tensor") == "A"))
    extra.update(id="unused_A", depth=3, tensor_indices={})
    source["nodes"].append(extra)
    result = adapt_legacy_graph(source)
    bank = next(b for b in result["banks"] if b["id"] == "unused_A")
    assert bank == {"id": "unused_A", "width": 8, "depth": 3,
                    "read_ports": 2, "write_ports": 1, "init": 0}
    assert result["provenance"]["excluded_training"] is True
    assert result["provenance"]["authentic_source"] is False


def test_conflicting_writes_and_undeclared_routes_are_rejected_without_repair():
    source = fixture_graph(serial=False)
    first = source["program"][0]
    second = next(op for op in source["program"][1:] if op["cycle"] == first["cycle"])
    second["dst"] = copy.deepcopy(first["dst"])
    with pytest.raises(ValueError, match="Conflicting writes"):
        adapt_legacy_graph(source)
    source = fixture_graph()
    source["edges"] = [edge for edge in source["edges"] if edge["port"] != "write"]
    with pytest.raises(ValueError, match="undeclared transfer"):
        adapt_legacy_graph(source)


@pytest.fixture
def native():
    tools = real_eda.discover_toolchain()
    if not tools["available"] or not all(tools["tools"].get(name) for name in ("iverilog", "vvp")):
        pytest.skip("Native simulator unavailable")


@pytest.mark.parametrize("serial", [False, True])
def test_native_primitive_lowering_signed_values_and_handshake(tmp_path, native, serial):
    source = fixture_graph(serial=serial)
    graph = adapt_legacy_graph(source)
    compiled = compile_graph(graph, tmp_path / "compile")
    assert compiled["status"] == "complete"
    assert not compiled["repairs"] and not compiled["architecture_fallback_used"]
    verification = verify_rtl(compiled["rtl_files"], compiled["top"], 2,
                              tmp_path / "verify", samples=4)
    assert verification["status"] == "pass", verification
    assert set(verification["metrics"]["latency_cycles"]) == {len(graph["cycles"])+1}


def test_native_corrupt_output_mapping_is_detected_independently(tmp_path, native):
    source = fixture_graph()
    for bank in source["nodes"]:
        if bank.get("tensor") == "C":
            bank["tensor_indices"] = {address: 3-index for address, index in bank["tensor_indices"].items()}
    compiled = compile_graph(adapt_legacy_graph(source), tmp_path / "compile")
    verification = verify_rtl(compiled["rtl_files"], compiled["top"], 2,
                              tmp_path / "verify", samples=2)
    assert verification["status"] == "fail", verification
    assert "output differs" in verification["failure"]


def test_native_recurrent_C_slots_and_parallel_writes_preserve_pre_edge_state(tmp_path, native):
    # Handwritten fixture: two MACs accumulate in C itself, at reversed physical
    # addresses. Each active cycle writes two addresses of the same bank.
    banks = [{"id": tensor, "kind": "bank", "width": 8, "depth": 4,
              "read_ports": 2, "write_ports": 1, "role": "operand", "tensor": tensor,
              "tensor_indices": {str(i): i for i in range(4)}} for tensor in "AB"]
    banks.append({"id": "C", "kind": "bank", "width": 32, "depth": 4,
                  "read_ports": 2, "write_ports": 2, "role": "result", "tensor": "C",
                  "tensor_indices": {str(i): 3-i for i in range(4)}})
    units = [{"id": f"mac{i}", "kind": "mac", "latency": 1} for i in range(2)]
    program, edges = [], []
    for unit in units:
        name = unit["id"]
        edges.extend([{"src": "A", "dst": name, "port": "a", "width": 8},
                      {"src": "B", "dst": name, "port": "b", "width": 8},
                      {"src": "C", "dst": name, "port": "c", "width": 32},
                      {"src": name, "dst": "C", "port": "write", "width": 32}])
    for row in range(2):
        for k in range(2):
            for col in range(2):
                slot = {"bank": "C", "addr": 3-(row*2+col)}
                program.append({"cycle": row*2+k, "unit": f"mac{col}", "op": "mac",
                                "a": {"bank": "A", "addr": row*2+k},
                                "b": {"bank": "B", "addr": k*2+col},
                                "c": copy.deepcopy(slot) if k else {"const": 0},
                                "dst": slot})
    source = {"schema_version": SCHEMA_VERSION, "mode": "executable",
              "workload": {"kind": "matmul", "size": 2, "input_bits": 8,
                           "accumulator_bits": 32, "signed": True, "overflow": "wrap32"},
              "nodes": banks+units, "hierarchy": [], "edges": edges, "program": program}
    assert validate_architecture(source)["valid"]
    graph = adapt_legacy_graph(source)
    assert graph["outputs"] == [{"bank": "C", "addr": 3-i} for i in range(4)]
    assert all(len(cycle["writes"]) == 2 for cycle in graph["cycles"])
    assert graph["cycles"][0]["writes"] == graph["cycles"][1]["writes"]
    compiled = compile_graph(graph, tmp_path / "compile")
    verification = verify_rtl(compiled["rtl_files"], compiled["top"], 2,
                              tmp_path / "verify", samples=4)
    assert verification["status"] == "pass", verification
    assert set(verification["metrics"]["latency_cycles"]) == {5}
