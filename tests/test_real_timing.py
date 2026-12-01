"""Tests for real OpenSTA measurements; optional tool tests skip when absent."""
from pathlib import Path

import pytest

from monolith.real_timing import default_liberty, discover_opensta, run_static_timing


@pytest.fixture
def library():
    path = default_liberty()
    if not discover_opensta()["available"] or path is None:
        pytest.skip("Optional local OpenSTA/Nangate45 toolchain is not installed")
    return path


def netlist(directory: Path, source: str) -> Path:
    path = directory / "netlist with [literal brackets] $literal.v"
    path.write_text(source)
    return path


GATES = """module top(input a, input b, output y);
wire t;
AND2_X1 u0(.A1(a), .A2(b), .ZN(t));
INV_X1 u1(.A(t), .ZN(y));
endmodule
"""


def test_actual_library_delay_load_sensitivity_and_safe_path_quoting(tmp_path, library):
    path = netlist(tmp_path, GATES)
    normal = run_static_timing(path, "top", library, tmp_path / "normal")
    loaded = run_static_timing(path, "top", library, tmp_path / "loaded", output_load_ff=20)
    assert normal["status"] == loaded["status"] == "complete"
    assert normal["measurement_status"] == loaded["measurement_status"] == "measured"
    assert 0 < normal["metrics"]["critical_path_ns"] < loaded["metrics"]["critical_path_ns"]
    assert float(normal["timing_data"]["library_time_unit_seconds"]) == pytest.approx(1e-9)
    assert float(normal["timing_data"]["library_capacitance_unit_farads"]) == pytest.approx(1e-15, abs=1e-20)
    assert normal["metrics"]["power_watts"] is None
    assert normal["metrics"]["workload_latency_cycles"] is None
    assert "data arrival time" in Path(normal["log_path"]).read_text()


def test_timing_cache_identity_and_artifact_integrity(tmp_path, library):
    path = netlist(tmp_path, GATES)
    directory = tmp_path / "timing"
    first = run_static_timing(path, "top", library, directory)
    second = run_static_timing(path, "top", library, directory)
    assert first["new_tool_calls"] == 1
    assert second["new_tool_calls"] == 0 and second["reused"]
    assert first["metrics"] == second["metrics"]
    with pytest.raises(ValueError, match="inputs/tool/options changed"):
        run_static_timing(path, "top", library, directory, input_slew_ns=.1)
    (directory / "timing-data.txt").write_text("status measured\ncritical_path_ns 0\n")
    with pytest.raises(ValueError, match="cached artifact changed"):
        run_static_timing(path, "top", library, directory)


def test_sequential_netlist_has_no_combinational_timing_claim(tmp_path, library):
    path = netlist(tmp_path, """module top(input clk, input d, output q);
DFF_X1 reg0(.CK(clk), .D(d), .Q(q));
endmodule
""")
    result = run_static_timing(path, "top", library, tmp_path / "timing")
    assert result["measurement_status"] == "unsupported_sequential"
    assert result["metrics"]["critical_path_ns"] is None


def test_pathless_netlist_is_not_reported_as_zero_delay(tmp_path, library):
    path = netlist(tmp_path, "module top(input a, output y); assign y = 1'b0; endmodule")
    result = run_static_timing(path, "top", library, tmp_path / "timing")
    assert result["measurement_status"] == "no_paths"
    assert result["metrics"]["critical_path_ns"] is None


@pytest.mark.parametrize("source", [
    "module top(input a, output y); UNKNOWN_CELL u(.A(a), .Y(y)); endmodule",
    "module top(input a, output y); NAND2_X1 u(.A1(a), .A2(y), .ZN(y)); endmodule",
])
def test_unresolved_cells_and_combinational_loops_fail_closed(tmp_path, library, source):
    path = netlist(tmp_path, source)
    result = run_static_timing(path, "top", library, tmp_path / "timing")
    assert result["status"] == "failed"
    assert result["measurement_status"] == "failed"
    assert result["metrics"]["critical_path_ns"] is None


@pytest.mark.parametrize("keyword,value", [("input_slew_ns", float("nan")),
                                           ("output_load_ff", 0), ("timeout", float("inf"))])
def test_nonphysical_constraints_rejected_without_launching_tools(tmp_path, keyword, value):
    with pytest.raises(ValueError, match="finite positive"):
        run_static_timing(tmp_path / "missing.v", "top", tmp_path / "missing.lib",
                          tmp_path / "timing", **{keyword: value})
    assert not (tmp_path / "timing").exists()
