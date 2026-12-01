"""Independent functional and physical-rule checks for v0.3 common mapping."""
from pathlib import Path
import subprocess

import pytest

from monolith.architecture_eda import _liberty_catalog, synthesize_architecture
from monolith.real_eda import _quote, _sha, discover_toolchain
from monolith.real_timing import default_liberty, discover_opensta


# Verification-only RTL fixture; it is not an authentic corpus/training design.
MAC = """module sequential_mac(input clk, input rst, input valid, input signed [7:0] a,b,
output reg signed [31:0] acc, output reg out_valid);
reg signed [15:0] product;
reg product_valid;
always @(posedge clk) begin
  if(rst) begin product<=0; product_valid<=0; acc<=0; out_valid<=0; end
  else begin
    product <= a*b;
    product_valid <= valid;
    out_valid <= product_valid;
    if(product_valid) acc <= acc + product;
  end
end
endmodule
"""


def test_liberty_counting_ignores_comments_and_quoted_braces(tmp_path):
    library = tmp_path / "fixture.lib"
    library.write_text('''library(test) {
cell(BUF_X1) { /* ff(fake) { } */ pin(Z) { function: "A"; comment: "{ } ff(ignored)"; } }
cell(DFF_X1) { ff("IQ", "IQN") { clocked_on: "CK"; next_state: "D"; } }
cell(LATCH_X1) { latch("IQ", "IQN") { enable: "G"; data_in: "D"; } }
}''')
    assert _liberty_catalog(str(library), _sha(library)) == {
        "BUF_X1": "combinational", "DFF_X1": "flip_flop", "LATCH_X1": "latch"}


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), True])
def test_nonphysical_mapping_load_rejected_without_tool_calls(tmp_path, value):
    with pytest.raises(ValueError, match="finite and positive"):
        synthesize_architecture([], "top", tmp_path / "output", output_load_ff=value)
    assert not (tmp_path / "output").exists()


def test_missing_abc_has_clear_error_before_mapping(tmp_path, monkeypatch):
    library = tmp_path / "fixture.lib"
    library.write_text('library(test) { cell(BUF_X1) { pin(Z) { function: "A"; } } }')
    monkeypatch.setattr("monolith.architecture_eda._require",
                        lambda tool_root: {"available": True, "tools": {"yosys-abc": None}})
    with pytest.raises(RuntimeError, match="executable yosys-abc"):
        synthesize_architecture([], "top", tmp_path / "output", liberty=library,
                                tool_root=tmp_path / "incomplete-tools")
    assert not (tmp_path / "output").exists()


def test_native_partial_mapping_has_no_area_or_flip_flop_score(tmp_path):
    toolchain, library = discover_toolchain(), default_liberty()
    if not toolchain["available"] or library is None or not toolchain["tools"]["yosys-abc"]:
        pytest.skip("Optional native Yosys/ABC/Nangate45 toolchain is not installed")
    rtl = tmp_path / "partial.sv"
    rtl.write_text('''(* blackbox *) module external_macro(input a, output y);
endmodule
module partial(input clk, input d, output reg q, output y);
always @(posedge clk) q <= d;
external_macro unknown_hardware(.a(q), .y(y));
endmodule
''')
    result = synthesize_architecture([rtl], "partial", tmp_path / "synthesis", liberty=library)
    assert result["status"] == "failed"
    assert "external_macro" in result["unmapped_cell_types"]
    assert result["metrics"]["cell_area_library_units"] is None
    assert result["metrics"]["cell_count"] is None
    assert result["metrics"]["flip_flop_cell_count"] is None
    assert result["metrics"]["ff_count"] is None
    assert result["measurement_error"]
    # The actual mapped FF is present; its count must not rescue this partial
    # design's score while the unknown macro's resources remain unaccounted.
    assert "DFF_X1" in Path(result["mapped_verilog"]).read_text()
    cached = synthesize_architecture([rtl], "partial", tmp_path / "synthesis", liberty=library)
    assert cached["status"] == "failed" and cached["reused"] and cached["new_tool_calls"] == 0
    assert cached["metrics"]["cell_area_library_units"] is None
    assert cached["unmapped_cell_types"] == result["unmapped_cell_types"]
    assert cached["measurement_error"] == result["measurement_error"]


def test_native_mac_mapping_preserves_behavior_and_closes_common_sta(tmp_path):
    toolchain, library = discover_toolchain(), default_liberty()
    if (not toolchain["available"] or library is None or not discover_opensta()["available"]
            or not toolchain["tools"]["iverilog"] or not toolchain["tools"]["vvp"]):
        pytest.skip("Optional native Yosys/Icarus/OpenSTA/Nangate45 toolchain is not installed")
    rtl = tmp_path / "mac.sv"
    rtl.write_text(MAC)
    mapped = synthesize_architecture([rtl], "sequential_mac", tmp_path / "synthesis", liberty=library)
    assert mapped["status"] == "complete", Path(mapped["log_path"]).read_text()
    assert mapped["metrics"]["flip_flop_cell_count"] == 50
    assert mapped["metrics"]["cell_area_library_units"] > 0
    assert not mapped["unmapped_cell_types"]
    assert mapped["metrics"]["power_watts"] is None
    reused = synthesize_architecture([rtl], "sequential_mac", tmp_path / "synthesis", liberty=library)
    assert reused["reused"] and reused["new_tool_calls"] == 0
    with pytest.raises(ValueError, match="changed"):
        synthesize_architecture([rtl], "sequential_mac", tmp_path / "synthesis", liberty=library, output_load_ff=10)

    # Use the real Liberty's Boolean/sequential cell definitions and a separate
    # simulator to compare cycle-by-cycle RTL and mapped behavior, including reset.
    models = tmp_path / "cells.v"
    script = tmp_path / "cells.ys"
    # The library's unused clock-gate test cells omit an internal output
    # function. Icarus still fails if any cell used by this netlist lacks a model.
    script.write_text(f"read_liberty -ignore_miss_func {_quote(library)}\nwrite_verilog -noattr {_quote(models)}\n")
    compiled = subprocess.run([toolchain["tools"]["yosys"], "-Q", "-T", "-s", str(script)],
                              capture_output=True, text=True, timeout=60)
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
    golden = tmp_path / "golden.sv"
    golden.write_text(MAC.replace("module sequential_mac(", "module reference_mac("))
    bench = tmp_path / "bench.sv"
    bench.write_text('''module tb;
reg clk=0, rst=1, valid=0;
reg signed [7:0] a=0,b=0;
wire signed [31:0] actual, expected;
wire actual_valid, expected_valid;
integer i;
always #5 clk=~clk;
sequential_mac dut(.clk(clk),.rst(rst),.valid(valid),.a(a),.b(b),.acc(actual),.out_valid(actual_valid));
reference_mac refdut(.clk(clk),.rst(rst),.valid(valid),.a(a),.b(b),.acc(expected),.out_valid(expected_valid));
initial begin
  for(i=0;i<80;i=i+1) begin
    @(negedge clk);
    rst=(i==0 || i==37); valid=(i%4!=0); a=i*37-128; b=i*91+17;
    @(posedge clk); #1;
    if(actual !== expected || actual_valid !== expected_valid)
      $fatal(1,"Mapped behavior differs at cycle %0d",i);
  end
  $display("FUNCTIONAL_COMPARISON_PASSED"); $finish;
end
endmodule
''')
    executable = tmp_path / "simulation.vvp"
    compiled = subprocess.run([toolchain["tools"]["iverilog"], "-g2012", "-s", "tb", "-o", str(executable),
                               str(models), mapped["mapped_verilog"], str(golden), str(bench)],
                              capture_output=True, text=True, timeout=60)
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
    simulated = subprocess.run([toolchain["tools"]["vvp"], str(executable)],
                               capture_output=True, text=True, timeout=30)
    assert simulated.returncode == 0 and "FUNCTIONAL_COMPARISON_PASSED" in simulated.stdout, simulated.stdout + simulated.stderr

    from monolith.architecture_timing import run_sequential_timing
    timing = run_sequential_timing(mapped["mapped_verilog"], "sequential_mac", library, tmp_path / "timing")
    assert timing["measurement_status"] == "measured", timing
    assert timing["metrics"]["power_watts"] is None
