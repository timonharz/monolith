import json
from pathlib import Path
import random
import shutil

import pytest

from monolith.architecture_human_baselines import compile_human_baseline
from monolith.real_eda import discover_toolchain, elaborate_rtl, simulate_iverilog


SOURCE = Path(__file__).resolve().parents[1] / "runs/monolith-v0.3/sources/audit-bgordeev"


@pytest.fixture
def upstream():
    if not (SOURCE / "rtl/sequential_matmul.sv").is_file():
        pytest.skip("Optional pinned external baseline source has not been fetched")
    return SOURCE


@pytest.fixture
def native_tools():
    if not discover_toolchain()["available"]:
        pytest.skip("Optional native OSS CAD Suite is unavailable")


def test_original_source_is_pinned_and_output_resume_is_exact(upstream, tmp_path):
    result = compile_human_baseline(upstream, 2, tmp_path / "baseline", architecture="sequential")
    assert result == compile_human_baseline(upstream, 2, tmp_path / "baseline", architecture="sequential")
    assert result["training_eligible"] is False
    assert result["source_modifications"] is False
    assert result["adapter_generated"] is True
    assert (upstream / "rtl/sequential_matmul.sv").read_bytes() in Path(result["rtl_path"]).read_bytes()
    assert result == json.loads(Path(result["manifest_path"]).read_text())
    with pytest.raises(ValueError, match="Existing baseline inputs/content differ"):
        compile_human_baseline(upstream, 4, tmp_path / "baseline", architecture="sequential")
    copied = tmp_path / "edited_source"
    (copied / "rtl").mkdir(parents=True)
    shutil.copyfile(upstream / "LICENSE", copied / "LICENSE")
    (copied / "rtl/sequential_matmul.sv").write_bytes(
        (upstream / "rtl/sequential_matmul.sv").read_bytes() + b"\n// changed\n")
    with pytest.raises(ValueError, match="source checksum mismatch"):
        compile_human_baseline(copied, 2, tmp_path / "rejected", architecture="sequential")
    assert not (tmp_path / "rejected").exists()


@pytest.mark.parametrize("n", [2, 4, 8])
@pytest.mark.parametrize("architecture", ["sequential", "systolic"])
def test_native_baselines_signed_arithmetic_protocol_and_abort(upstream, native_tools, tmp_path, n, architecture):
    result = compile_human_baseline(upstream, n, tmp_path / "baseline", architecture=architecture)
    testbench = tmp_path / "tb.sv"
    testbench.write_text(reference_testbench(n))
    elaborated = elaborate_rtl(result["files"], result["top"], tmp_path / "elaborate")
    assert elaborated["status"] == "complete", Path(elaborated["log_path"]).read_text()
    simulated = simulate_iverilog([*result["files"], testbench], "tb", tmp_path / "simulation",
                                 expected_marker="MONOLITH_EXTERNAL_BASELINE_PASS")
    assert simulated["simulation_passed"], Path(simulated["log_path"]).read_text()


def reference_testbench(n: int) -> str:
    """Independent Python integer oracle; vectors are tests, never training data."""
    rng = random.Random(3907 + n)
    count = n * n
    ident = [int(i == j) for i in range(n) for j in range(n)]
    varied = [rng.randrange(-128, 128) for _ in range(count)]
    vectors = [([0] * count, varied), (ident, varied), (varied, ident),
               ([-128] * count, [-128] * count), ([127] * count, [-128] * count),
               ([127] * count, [127] * count),
               ([(-128 if k % 2 else 127) for k in range(count)], varied)]
    vectors += [([rng.randrange(-128, 128) for _ in range(count)],
                 [rng.randrange(-128, 128) for _ in range(count)]) for _ in range(9)]

    def packed(values, width):
        return sum((value & ((1 << width) - 1)) << (i * width) for i, value in enumerate(values))

    calls = []
    for index, (a, b) in enumerate(vectors):
        c = [sum(a[i*n+k] * b[k*n+j] for k in range(n)) for i in range(n) for j in range(n)]
        calls.append(f"run_case({count*8}'h{packed(a, 8):x}, {count*8}'h{packed(b, 8):x}, "
                     f"{count*32}'h{packed(c, 32):x}, {index % 4}, {index});")
    return f"""`timescale 1ns/1ps
module tb;
    localparam integer N={n}, IW=N*N*8, OW=N*N*32;
    reg clk=0; always #5 clk=~clk;
    reg rst=1, in_valid=0, out_ready=0;
    reg [IW-1:0] a_flat=0, b_flat=0;
    wire in_ready, out_valid;
    wire [OW-1:0] c_flat;
    integer cycle=0;
    always @(posedge clk) cycle=cycle+1;
    monolith_matmul dut(.*);
    task automatic run_case(input [IW-1:0] a, b, input [OW-1:0] expected,
                            input integer hold_cycles, case_number);
        integer accepted, waited, h;
        begin
            @(negedge clk);
            if (in_ready !== 1'b1) $fatal(1, "not ready before case");
            a_flat=a; b_flat=b; in_valid=1; out_ready=0;
            @(posedge clk); #1; accepted=cycle;
            @(negedge clk);
            // Keep valid asserted and change operands while busy. The original
            // core must use the snapshot from the sole accepted transaction.
            a_flat=~a; b_flat=~b;
            waited=0;
            while (out_valid !== 1'b1) begin
                @(posedge clk); #1; waited=waited+1;
                if (waited > N*N*(N+2)+30) $fatal(1, "timeout");
                if (in_ready !== 1'b0) $fatal(1, "accepted input while busy");
            end
            if (c_flat !== expected) $fatal(1, "signed arithmetic mismatch case %0d", case_number);
            $display("BASELINE_LATENCY case=%0d cycles=%0d", case_number, cycle-accepted);
            for (h=0; h<hold_cycles; h=h+1) begin
                @(posedge clk); #1;
                if (out_valid !== 1'b1 || c_flat !== expected || in_ready !== 1'b0)
                    $fatal(1, "backpressure instability");
            end
            @(negedge clk); in_valid=0; out_ready=1;
            @(posedge clk); #1;
            if (out_valid !== 1'b0) $fatal(1, "output repeated after consumption");
            @(negedge clk); out_ready=0;
        end
    endtask
    task automatic abort_inflight;
        begin
            @(negedge clk); a_flat='1; b_flat='1; in_valid=1;
            @(posedge clk); #1;
            @(negedge clk); in_valid=0;
            repeat(2) @(posedge clk);
            @(negedge clk); rst=1;
            @(posedge clk); #1;
            if (out_valid !== 1'b0 || c_flat !== '0) $fatal(1, "reset did not abort");
            @(negedge clk); rst=0;
            repeat(2) @(posedge clk);
            #1;
            if (out_valid !== 1'b0 || in_ready !== 1'b1) $fatal(1, "stale completion after reset");
        end
    endtask
    initial begin
        repeat(3) @(posedge clk);
        @(negedge clk); rst=0;
        abort_inflight();
        {chr(10).join(calls)}
        abort_inflight();
        {calls[1]}
        $display("MONOLITH_EXTERNAL_BASELINE_PASS");
        $finish;
    end
    initial begin #10000000; $fatal(1, "global timeout"); end
endmodule
"""
