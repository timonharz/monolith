"""Backend regression fixtures only: no generated test graph enters training."""
import copy
from pathlib import Path

import pytest

from monolith import real_eda
from monolith.architecture_verification import verify_rtl
from monolith.corpus_scaling_backend import SCHEMA, compile_graph, validate_graph


def ref(bank, addr=0):
    return {"bank": bank, "addr": addr}


def fixture_graph(pipeline=False):
    banks = [{"id": t, "width": 8, "depth": 4, "tensor": t,
              "tensor_indices": {str(i): i for i in range(4)},
              "read_ports": 2, "write_ports": 1} for t in "AB"]
    banks += [{"id": "C", "width": 32, "depth": 4, "init": 0,
               "read_ports": 1, "write_ports": 1}]
    units = [{"id": "mul", "kind": "mul", "width": 18,
              "input_widths": {"a": 8, "b": 8}},
             {"id": "add", "kind": "add", "width": 32,
              "input_widths": {"a": 32, "b": 32}}]
    cycles = []
    if pipeline:
        units[1]["width"] = 19
        units[1]["input_widths"] = {"a": 19, "b": 19}
        units += [{"id": "mul2", "kind": "mul", "width": 18,
                   "input_widths": {"a": 8, "b": 8}}]
        banks += [{"id": name, "width": 19, "depth": 1,
                   "read_ports": 1, "write_ports": 1} for name in ("pipe1", "pipe2")]
        for cycle in range(6):
            bindings, writes = {}, []
            if cycle < 4:
                row, col = divmod(cycle, 2)
                bindings = {"mul": {"a": ref("A", row*2), "b": ref("B", col)},
                            "mul2": {"a": ref("A", row*2+1), "b": ref("B", col+2)},
                            "add": {"a": {"unit": "mul"}, "b": {"unit": "mul2"}}}
                writes.append({"bank": "pipe1", "addr": 0, "value": {"unit": "add"}})
            if 1 <= cycle <= 4:
                writes.append({"bank": "pipe2", "addr": 0, "value": ref("pipe1")})
            if cycle >= 2:
                writes.append({"bank": "C", "addr": cycle-2, "value": ref("pipe2")})
            cycles.append({"bindings": bindings, "writes": writes})
    else:
        for out in range(4):
            row, col = divmod(out, 2)
            for k in range(2):
                cycles.append({"bindings": {
                    "mul": {"a": ref("A", row*2+k), "b": ref("B", k*2+col)},
                    "add": {"a": {"unit": "mul"}, "b": ref("C", out)}},
                    "writes": [{"bank": "C", "addr": out, "value": {"unit": "add"}}]})
    return {"schema": SCHEMA, "size": 2, "banks": banks, "units": units,
            "cycles": cycles, "outputs": [ref("C", i) for i in range(4)],
            "provenance": {"excluded_training": True, "kind": "verification_fixture"}}


def test_validation_tracks_prior_edge_storage_and_port_budget():
    graph = fixture_graph(pipeline=True)
    assert validate_graph(graph)["valid"]
    broken = copy.deepcopy(graph)
    broken["cycles"][0]["writes"].append({"bank": "pipe2", "addr": 0, "value": ref("pipe1")})
    assert "Read before previous-edge" in validate_graph(broken)["errors"][0]
    broken = copy.deepcopy(graph)
    broken["banks"][0]["read_ports"] = 1
    assert "read ports exceeded" in validate_graph(broken)["errors"][0]


def test_validation_rejects_conflicts_narrowing_and_combinational_loops():
    graph = fixture_graph()
    broken = copy.deepcopy(graph)
    broken["cycles"][0]["writes"] *= 2
    assert "simultaneous writes" in validate_graph(broken)["errors"][0]
    broken = copy.deepcopy(graph)
    broken["units"][1]["input_widths"]["a"] = 8
    assert "Narrowing arithmetic" in validate_graph(broken)["errors"][0]
    broken = copy.deepcopy(graph)
    broken["cycles"][0]["bindings"]["add"]["a"] = {"unit": "add"}
    assert "Combinational dependency cycle" in validate_graph(broken)["errors"][0]


def test_compile_rejected_graph_never_gets_fallback(tmp_path):
    graph = fixture_graph()
    graph["cycles"][0]["bindings"]["mul"]["a"] = ref("missing")
    result = compile_graph(graph, tmp_path)
    assert result["status"] == "rejected"
    assert result["rtl_files"] == [] and not result["architecture_fallback_used"]


def test_comment_ids_nonobjects_and_physical_cycles_rejected(tmp_path):
    graph = fixture_graph()
    graph["banks"][0]["id"] = "unsafe\nendmodule"
    assert not validate_graph(graph)["valid"]
    with pytest.raises(ValueError, match="JSON object"):
        compile_graph([], tmp_path)
    graph = fixture_graph()
    graph["units"] = [{"id": name, "kind": "add", "width": 32,
                       "input_widths": {"a": 32, "b": 32}} for name in ("x", "y")]
    zero = {"const": 0, "width": 32}
    graph["cycles"] = [
        {"bindings": {"x": {"a": ref("C", 0), "b": zero},
                      "y": {"a": {"unit": "x"}, "b": zero}}, "writes": []},
        {"bindings": {"y": {"a": ref("C", 0), "b": zero},
                      "x": {"a": {"unit": "y"}, "b": zero}}, "writes": []}]
    assert "physical combinational cycle" in validate_graph(graph)["errors"][0]


def test_compile_cache_integrity(tmp_path):
    graph = fixture_graph()
    first = compile_graph(graph, tmp_path)
    assert first["status"] == "complete"
    assert compile_graph(graph, tmp_path)["reused"]
    changed = copy.deepcopy(graph)
    changed["cycles"].append({"bindings": {}, "writes": []})
    with pytest.raises(ValueError, match="inputs/code changed"):
        compile_graph(changed, tmp_path)
    Path(first["rtl_path"]).write_text("corrupted")
    with pytest.raises(ValueError, match="artifact missing or changed"):
        compile_graph(graph, tmp_path)


@pytest.fixture
def native():
    tools = real_eda.discover_toolchain()
    if not tools["available"] or not all(tools["tools"].get(name) for name in ("iverilog", "vvp")):
        pytest.skip("Native simulator unavailable")


@pytest.mark.parametrize("pipeline,latency", [(False, 9), (True, 7)])
def test_native_two_organizations_signed_values_and_handshake(tmp_path, native, pipeline, latency):
    compiled = compile_graph(fixture_graph(pipeline), tmp_path / "compiler")
    result = verify_rtl(compiled["rtl_files"], compiled["top"], 2, tmp_path / "verify", samples=8)
    assert result["status"] == "pass", result
    assert set(result["metrics"]["latency_cycles"]) == {latency}
    assert result["metrics"]["reset_during_inflight_checks"] > 0
    assert result["metrics"]["reset_during_blocked_output_checks"] > 0


def test_native_misroute_compiles_but_independent_output_check_fails(tmp_path, native):
    graph = fixture_graph()
    graph["cycles"][0]["bindings"]["mul"]["a"] = ref("B", 0)
    compiled = compile_graph(graph, tmp_path / "compiler")
    assert compiled["status"] == "complete"
    result = verify_rtl(compiled["rtl_files"], compiled["top"], 2, tmp_path / "verify", samples=2)
    assert result["status"] == "fail", result
    assert "output differs" in result["failure"]
    assert result["simulation"]["tool_invocations"] == 2
