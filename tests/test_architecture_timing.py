"""Independent native timing regression fixtures; never architecture training data."""
import json
from pathlib import Path

import pytest

from monolith.architecture_timing import (
    _async_inactive_table, combine_execution_metrics, run_sequential_timing,
)
from monolith.real_timing import default_liberty, discover_opensta


@pytest.fixture
def library():
    path = default_liberty()
    if path is None or not discover_opensta()["available"]:
        pytest.skip("Optional native OpenSTA/Nangate45 is unavailable")
    return path


PIPELINE = """module example(input clk,rst,a,d, output q, output direct);
wire x,y,d_buffered;
BUF_X1 input_buffer(.A(d),.Z(d_buffered));
DFF_X1 r0(.CK(clk), .D(d_buffered), .Q(x));
AND2_X1 gate0(.A1(x), .A2(a), .ZN(y));
DFF_X1 r1(.CK(clk), .D(y), .Q(q));
AND2_X1 gate1(.A1(a), .A2(d), .ZN(direct));
endmodule
"""


def mapped(tmp_path, source=PIPELINE):
    path = tmp_path / "mapped [literal] $literal.v"
    path.write_text(source)
    return path


def test_native_all_path_classes_setup_hold_and_observed_cycles(tmp_path, library):
    result = run_sequential_timing(mapped(tmp_path), "example", library, tmp_path / "timing")
    assert result["measurement_status"] == "measured", Path(result["log_path"]).read_text()
    assert result["new_tool_calls"] == 2
    assert result["reference"]["timing_data"]["register_count"] == 2
    for kind in result["constraints"]["path_classes"]:
        assert result["reference"]["timing_data"][kind + "_path_count"] > 0
    metrics = result["metrics"]
    assert 0 < metrics["estimated_min_period_ns"] <= metrics["operating_period_ns"]
    assert metrics["verified_setup_slack_ns"] >= 0
    assert metrics["verified_hold_slack_ns"] >= 0
    assert metrics["power_watts"] is None
    execution = combine_execution_metrics(result, 11, 7)
    assert execution["estimated_execution_time_ns"] == pytest.approx(11 * metrics["operating_period_ns"])
    assert execution["estimated_matrices_per_second"] == pytest.approx(1e9 / (7 * metrics["operating_period_ns"]))
    assert Path(result["verification"]["run_dir"], "constraints.sdc").is_file()
    saved = json.loads((tmp_path / "timing/result.json").read_text())
    assert saved["metrics"] == metrics


def test_reference_clock_change_is_characterization_not_frequency_shortcut(tmp_path, library):
    netlist = mapped(tmp_path)
    normal = run_sequential_timing(netlist, "example", library, tmp_path / "normal")
    tight = run_sequential_timing(netlist, "example", library, tmp_path / "tight", clock_period_ns=.1)
    assert tight["metrics"]["reference_setup_slack_ns"] < 0
    assert normal["measurement_status"] == tight["measurement_status"] == "measured"
    assert tight["metrics"]["estimated_min_period_ns"] == pytest.approx(normal["metrics"]["estimated_min_period_ns"], abs=2e-5)
    assert tight["metrics"]["operating_period_ns"] == normal["metrics"]["operating_period_ns"]


def test_hold_violation_never_gets_frequency_or_execution_time(tmp_path, library):
    result = run_sequential_timing(mapped(tmp_path), "example", library, tmp_path / "timing", hold_uncertainty_ns=1.0)
    assert result["measurement_status"] == "timing_violations"
    assert result["metrics"]["verified_hold_slack_ns"] < 0
    assert result["metrics"]["operating_period_ns"] is None
    execution = combine_execution_metrics(result, 5, 3)
    assert execution["estimated_execution_time_ns"] is None
    assert execution["estimated_matrices_per_second"] is None


def test_capacitance_or_slew_violation_blocks_operating_frequency(tmp_path, library):
    result = run_sequential_timing(mapped(tmp_path), "example", library, tmp_path / "timing", output_load_ff=200)
    assert result["measurement_status"] == "design_rule_violations"
    assert result["reference"]["timing_data"]["max_capacitance_violation_count"] > 0
    assert result["reference"]["timing_data"]["register_to_register_path_count"] == "not_computed"
    assert result["reference"]["timing_data"]["diagnostics_status"] == "not_computed_electrical_rejection"
    assert result["verification"] is None
    assert result["new_tool_calls"] == 1
    assert result["metrics"]["estimated_min_period_ns"] is None
    assert result["metrics"]["estimated_frequency_hz"] is None


@pytest.mark.parametrize("source,expected", [
    ("module example(input clk,rst,other,d, output q); DFF_X1 r(.CK(other),.D(d),.Q(q)); endmodule", "unsupported_derived_or_missing_clock"),
    ("module example(input clk,rst,d, output q); wire ck; INV_X1 i(.A(clk),.ZN(ck)); DFF_X1 r(.CK(ck),.D(d),.Q(q)); endmodule", "unsupported_derived_or_missing_clock"),
    ("module example(input clk,rst,d, output q); DLH_X1 r(.G(clk),.D(d),.Q(q)); endmodule", "unsupported_latches"),
    ("module example(input clk,rst,d, output q); assign q=d; endmodule", "no_registers"),
    ("module example(input clk,rst,d, output q); UNKNOWN_CELL r(.CK(clk),.D(d),.Q(q)); endmodule", "failed"),
    ("module example(input clk,rst,d, output q); wire y; NAND2_X1 g(.A1(d),.A2(y),.ZN(y)); DFF_X1 r(.CK(clk),.D(y),.Q(q)); endmodule", "unsupported_unconstrained_or_invalid_paths"),
])
def test_invalid_or_unsupported_hardware_is_explicit(tmp_path, library, source, expected):
    result = run_sequential_timing(mapped(tmp_path, source), "example", library, tmp_path / "timing")
    assert result["measurement_status"] == expected, Path(result["log_path"]).read_text()
    assert result["metrics"]["estimated_frequency_hz"] is None


def test_inactive_async_reset_is_verified_not_guessed(tmp_path, library):
    source = """module example(input clk,rst,d, output q);
wire rn,db; INV_X1 inv(.A(rst),.ZN(rn));
BUF_X1 input_buffer(.A(d),.Z(db));
DFFR_X1 r(.CK(clk),.RN(rn),.D(db),.Q(q)); endmodule
"""
    netlist = mapped(tmp_path, source)
    inactive = run_sequential_timing(netlist, "example", library, tmp_path / "inactive")
    assert inactive["measurement_status"] == "measured", Path(inactive["log_path"]).read_text()
    assert inactive["reference"]["timing_data"]["async_control_pin_count"] == 1
    assert "MONOLITH_RESET_INACTIVE r/RN 1" in Path(inactive["log_path"]).read_text()
    active = run_sequential_timing(netlist, "example", library, tmp_path / "active", reset_inactive_value=1)
    unknown = run_sequential_timing(netlist, "example", library, tmp_path / "unknown", reset_port=None)
    assert active["measurement_status"] == unknown["measurement_status"] == "unsupported_active_or_unknown_async_control"
    assert active["metrics"]["operating_period_ns"] is None


def test_async_polarity_parser_rejects_complex_and_conflicting_controls(tmp_path):
    path = tmp_path / "fixture.lib"
    path.write_text('''/* cell (complex) { ff (q, qn) { clear: "!RN"; } } */
cell (simple) { ff (q, qn) { clear: "!RN"; } }
cell (complex) { ff (q, qn) { clear: "!RN | P"; preset: "RN"; } }
cell (conflict) { ff (q, qn) { clear: "!RN"; preset: "RN"; } }
''')
    table = _async_inactive_table(str(path), "unique-fixture-content-v1")
    assert table["simple/RN"] == 1
    assert "complex/RN" not in table
    assert table["conflict/RN"] == -1


def test_native_timing_resume_constraints_and_artifact_integrity(tmp_path, library):
    netlist = mapped(tmp_path)
    first = run_sequential_timing(netlist, "example", library, tmp_path / "timing")
    again = run_sequential_timing(netlist, "example", library, tmp_path / "timing")
    assert again["reused"] and again["new_tool_calls"] == 0
    assert first["metrics"] == again["metrics"]
    with pytest.raises(ValueError, match="inputs/tool/options changed"):
        run_sequential_timing(netlist, "example", library, tmp_path / "timing", setup_uncertainty_ns=.2)
    Path(first["verification"]["run_dir"], "constraints.sdc").write_text("changed")
    with pytest.raises(ValueError, match="cached artifact changed"):
        run_sequential_timing(netlist, "example", library, tmp_path / "timing")


@pytest.mark.parametrize("kwargs", [
    {"clock_period_ns": float("nan")}, {"output_load_ff": 0}, {"input_min_delay_ns": 1},
    {"clock_port": "clk; bad"}, {"reset_port": "clk"}, {"reset_inactive_value": True},
])
def test_invalid_constraints_rejected_before_tool_invocation(tmp_path, kwargs):
    with pytest.raises(ValueError):
        run_sequential_timing(tmp_path / "missing.v", "example", tmp_path / "missing.lib", tmp_path / "timing", **kwargs)
    assert not (tmp_path / "timing").exists()


def test_missing_cycles_do_not_become_measured_execution_time():
    timing = {"measurement_status": "measured", "metrics": {"operating_period_ns": 2}}
    result = combine_execution_metrics(timing, None, None)
    assert result["estimated_execution_time_ns"] is None
    assert result["estimated_matrices_per_second"] is None
    with pytest.raises(ValueError, match="positive observed integer"):
        combine_execution_metrics(timing, 3.5)


def test_harness_buffers_progress_and_computes_minimum_period_once(tmp_path):
    from monolith.architecture_timing import _script
    library = tmp_path / "fixture.lib"
    library.write_text('cell (DFF) { ff (q, qn) { } }')
    script = _script(tmp_path / "mapped.v", "example", library,
                     {"clock_port": "clk", "reset_port": None, "wire_load_model": "test"})
    assert "fconfigure $stream -buffering line" in script
    assert "flush $stream" in script and "flush stdout" in script
    assert "MONOLITH_TIMING_PHASE" in script
    assert script.count("sta::find_clk_min_period") == 1
    assert "report_clock_min_period" not in script
    assert script.count("all_registers -data_pins") == 1
    assert script.index("monolith_status $stream design_rule_violations; return") < script.index("report_checks -path_delay")
    for name in ("slew", "capacitance", "fanout"):
        assert script.count(f"sta::max_{name}_violation_count") == 1


def test_electrical_failure_short_circuits_recheck_with_null_metrics(tmp_path, monkeypatch):
    import monolith.architecture_timing as timing
    netlist, library = tmp_path / "mapped.v", tmp_path / "library.lib"
    netlist.write_text("test fixture only"); library.write_text("test fixture only")
    monkeypatch.setattr(timing, "discover_opensta", lambda *args: {"available": True})
    calls = []
    def characterize(*args):
        calls.append(args)
        return {"status": "complete", "timing_data": {"status": "design_rule_violations",
                    "max_capacitance_violation_count": 1, "opensta_min_period_ns": "not_computed",
                    "diagnostics_status": "not_computed_electrical_rejection"},
                "reused": False, "tool_invocations": 1, "new_tool_invocations": 1,
                "elapsed_seconds": .01, "input_digest": "fixture", "log_path": "fixture"}
    monkeypatch.setattr(timing, "_characterize", characterize)
    result = timing.run_sequential_timing(netlist, "example", library, tmp_path / "result")
    assert len(calls) == 1 and result["verification"] is None
    assert result["measurement_status"] == "design_rule_violations"
    assert all(result["metrics"][key] is None for key in
               ("estimated_min_period_ns", "operating_period_ns", "estimated_frequency_hz"))
    assert timing.combine_execution_metrics(result, 10)["estimated_execution_time_ns"] is None


def test_harness_parser_keeps_uncomputed_fields_and_progress(tmp_path, monkeypatch):
    import monolith.architecture_timing as timing
    netlist, library = tmp_path / "mapped.v", tmp_path / "library.lib"
    netlist.write_text("test fixture only"); library.write_text("test fixture only")
    monkeypatch.setattr(timing, "_script", lambda *args: "not executed")
    def job(directory, *args, **kwargs):
        directory.mkdir(parents=True)
        (directory / "timing-data.txt").write_text(
            "phase_electrical_checks_done_elapsed_seconds 1.25\n"
            "max_capacitance_violation_count 1\n"
            "opensta_min_period_ns not_computed\n"
            "register_to_register_path_count not_computed\n"
            "status design_rule_violations\n")
        return {"status": "complete", "output_sha256": {}, "run_dir": str(directory),
                "input_digest": "fixture", "reused": False, "new_tool_invocations": 1, "tool_invocations": 1}
    monkeypatch.setattr(timing, "_job", job)
    result = timing._characterize(netlist, "example", library, tmp_path / "characterize", {}, {"executable": "fixture"}, 1, True)
    assert result["timing_data"]["opensta_min_period_ns"] == "not_computed"
    assert result["timing_data"]["register_to_register_path_count"] == "not_computed"
    assert result["timing_data"]["phase_electrical_checks_done_elapsed_seconds"] == 1.25
    assert result["timing_data"]["clock_check_violations"] is None
