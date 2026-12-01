"""Independent verifier controls; synthetic fixtures are never training examples."""

from pathlib import Path

import pytest

from monolith import real_eda
from monolith.architecture_verification import independent_reference, stimulus_cases, verify_architecture, verify_bounded_matmul, verify_mac_primitive, verify_rtl


@pytest.fixture
def native_simulator():
    toolchain = real_eda.discover_toolchain()
    if not toolchain["available"] or not all(toolchain["tools"].get(name) for name in ("iverilog", "vvp")):
        pytest.skip("Optional native Yosys/Icarus toolchain unavailable")
    return toolchain


def fixture_rtl(path: Path, *, size: int = 2, defect: str | None = None) -> Path:
    """A deliberately simple behavioral test oracle, excluded from all corpora.

    Accept at edge 0, wait edges 1/2, publish after edge 3, consume edge 4,
    and permit the next acceptance at edge 5. These observed cycle expectations
    come from this fixture, independently of production architecture compilation.
    """
    publish = "c_flat <= pending ^ 1;" if defect == "wrong_output" else "c_flat <= pending;"
    stall_defect = "if (out_valid && !out_ready) c_flat <= c_flat + 1;" if defect == "unstable_output" else ""
    valid = "out_valid <= 1'b0;" if defect == "no_completion" else "out_valid <= 1'b1;"
    reset_defect = "" if defect == "reset_not_abort" else "busy <= 1'b0; out_valid <= 1'b0; countdown <= 0;"
    path.write_text(f"""// Verification fixture only: excluded_training=true.
module verification_fixture (
    input wire clk, input wire rst,
    input wire in_valid, output wire in_ready,
    input wire [{size * size * 8 - 1}:0] a_flat, b_flat,
    output reg out_valid, input wire out_ready,
    output reg [{size * size * 32 - 1}:0] c_flat
);
    localparam integer N = {size};
    reg busy;
    integer countdown;
    reg [N*N*32-1:0] pending;
    assign in_ready = !busy && !out_valid;

    function automatic [N*N*32-1:0] product;
        input [N*N*8-1:0] a;
        input [N*N*8-1:0] b;
        integer r, c, k, av, bv;
        reg signed [31:0] accumulator;
        begin
            product = 0;
            for (r=0; r<N; r=r+1) begin
                for (c=0; c<N; c=c+1) begin
                    accumulator = 0;
                    for (k=0; k<N; k=k+1) begin
                        av = $signed(a[(r*N+k)*8 +: 8]);
                        bv = $signed(b[(k*N+c)*8 +: 8]);
                        accumulator = accumulator + av * bv;
                    end
                    product[(r*N+c)*32 +: 32] = accumulator;
                end
            end
        end
    endfunction

    initial begin busy=0; out_valid=0; countdown=0; c_flat=0; pending=0; end
    always @(posedge clk) begin
        if (rst) begin
            {reset_defect}
            c_flat <= 0;
            pending <= 0;
        end else begin
            if (out_valid && out_ready) out_valid <= 1'b0;
            {stall_defect}
            if (in_valid && in_ready) begin
                busy <= 1'b1;
                countdown <= 2;
                pending <= product(a_flat, b_flat);
            end else if (busy) begin
                if (countdown == 0) begin
                    busy <= 1'b0;
                    {valid}
                    {publish}
                end else countdown <= countdown - 1;
            end
        end
    end
endmodule
""")
    return path


def test_reference_signed_extrema_and_row_major_order():
    assert independent_reference([0] * 4, [127, -128, -1, 1], 2) == [0] * 4
    assert independent_reference([1, 0, 0, 1], [-128, 127, -1, 3], 2) == [-128, 127, -1, 3]
    assert independent_reference([-128] * 4, [-128] * 4, 2) == [32768] * 4
    assert independent_reference([1, -2, 3, -4], [-5, 6, -7, 8], 2) == [9, -10, 13, -14]
    assert independent_reference([-128] * 64, [-128] * 64, 8) == [131072] * 64


def test_stimulus_determinism_and_seed_changes():
    assert stimulus_cases(4, 123, 3) == stimulus_cases(4, 123, 3)
    assert stimulus_cases(4, 123, 3)[-3:] != stimulus_cases(4, 124, 3)[-3:]
    with pytest.raises(ValueError):
        independent_reference([128] * 4, [1] * 4, 2)


@pytest.mark.parametrize("size", [2, 4, 8])
def test_correct_protocol_and_measured_cycles(native_simulator, tmp_path, size):
    source = fixture_rtl(tmp_path / "correct.sv", size=size)
    result = verify_rtl([source], "verification_fixture", size, tmp_path / "verification",
                        seed=901, samples=4, max_cycles=2000)
    assert result["status"] == "pass", result
    observed = result["metrics"]
    assert observed["latency_cycles"]
    assert set(observed["latency_cycles"]) == {3}
    assert observed["output_accept_intervals_cycles"]
    assert set(observed["output_accept_intervals_cycles"]) == {5}
    assert observed["completed_transactions"] > 4
    assert observed["accepted_transactions"] == observed["completed_transactions"] + observed["reset_aborted_transactions"]
    assert observed["reset_aborted_transactions"] >= 2


def test_bad_output_is_failed_verification(native_simulator, tmp_path):
    source = fixture_rtl(tmp_path / "wrong.sv", defect="wrong_output")
    result = verify_rtl([source], "verification_fixture", 2, tmp_path / "verification",
                        samples=2, max_cycles=2000)
    assert result["status"] == "fail", result


def test_backpressure_protocol_negative_control(native_simulator, tmp_path):
    source = fixture_rtl(tmp_path / "unstable.sv", defect="unstable_output")
    result = verify_rtl([source], "verification_fixture", 2, tmp_path / "verification",
                        samples=2, max_cycles=2000)
    assert result["status"] == "fail", result


def test_reset_must_abort_an_inflight_or_blocked_transaction(native_simulator, tmp_path):
    source = fixture_rtl(tmp_path / "ignores_reset.sv", defect="reset_not_abort")
    result = verify_rtl([source], "verification_fixture", 2, tmp_path / "verification",
                        samples=2, max_cycles=2000)
    assert result["status"] == "fail", result


def test_watchdog_is_timeout_not_functional_pass(native_simulator, tmp_path):
    source = fixture_rtl(tmp_path / "never_completes.sv", defect="no_completion")
    result = verify_rtl([source], "verification_fixture", 2, tmp_path / "verification",
                        samples=2, max_cycles=100)
    assert result["status"] == "timeout", result


def test_compile_failure_is_error_not_wrong_arithmetic(native_simulator, tmp_path):
    source = tmp_path / "broken.sv"
    source.write_text("module verification_fixture(this is deliberately not valid Verilog;")
    result = verify_rtl([source], "verification_fixture", 2, tmp_path / "verification",
                        samples=2, max_cycles=100)
    assert result["status"] == "error", result


def test_simulation_reuses_frozen_inputs(native_simulator, tmp_path, monkeypatch):
    source = fixture_rtl(tmp_path / "correct.sv")
    first = verify_rtl([source], "verification_fixture", 2, tmp_path / "verification",
                       seed=7, samples=2, max_cycles=2000)
    assert first["status"] == "pass", first
    summary_bytes = (tmp_path / "verification/verification.json").read_bytes()
    def no_replay(*args, **kwargs):
        raise AssertionError("A completed identical simulator job must not run twice")
    monkeypatch.setattr(real_eda.subprocess, "Popen", no_replay)
    second = verify_rtl([source], "verification_fixture", 2, tmp_path / "verification",
                        seed=7, samples=2, max_cycles=2000)
    assert second["status"] == "pass", second
    assert first["metrics"] == second["metrics"]
    assert second["reused"] and second["new_tool_invocations"] == 0
    assert (tmp_path / "verification/verification.json").read_bytes() == summary_bytes


@pytest.mark.parametrize("adapter", [False, True])
@pytest.mark.parametrize("status", ["pass", "fail"])
def test_resume_preserves_summary_checksum_and_returns_transient_receipt(tmp_path, monkeypatch, adapter, status):
    """Persistence regression only: no scientific simulation or external tools."""
    import hashlib
    log = tmp_path / "mock-tool.log"
    if status == "pass":
        output = ("MONOLITH_FIRST cycle=4 latency=3 phase=1 case=0\n"
                  "MONOLITH_OUTPUT cycle=5 accept=1 first=4 phase=1 case=0\n"
                  "MONOLITH_INTERVAL cycles=5\n"
                  "MONOLITH_COUNTS accepted=1 completed=1 aborted=0 first_valid=1 continuous=1 held_input=1 blocked=8 reset_inflight=0 reset_blocked=0 cycles=5\n"
                  "MONOLITH_ARCH_PASS\n")
    else:
        output = "MONOLITH_ARCH_FAIL cycle=4 reason=deliberate mock failure\n"
    log.write_text('COMMAND ["mock-vvp"]\n' + output)
    receipts = []
    def simulation_receipt(*args, **kwargs):
        reused = bool(receipts)
        value = {"status": "complete" if status == "pass" else "failed",
                 "log_path": str(log), "simulation_passed": status == "pass", "timed_out": False,
                 "tool_invocations": 2, "new_tool_invocations": 0 if reused else 2,
                 "new_tool_calls": 0 if reused else 2, "reused": reused}
        receipts.append(value)
        return value
    monkeypatch.setattr(real_eda, "simulate_iverilog", simulation_receipt)
    directory = tmp_path / "verification"
    def run():
        if adapter:
            return verify_architecture({"workload": {"size": 2}},
                {"rtl_files": ["mock-fixture.v"], "top": "fixture"}, directory, samples=0)
        return verify_rtl(["mock-fixture.v"], "fixture", 2, directory, samples=0)
    first = run()
    canonical = directory / "verification.json"
    original_bytes = canonical.read_bytes()
    original_digest = hashlib.sha256(original_bytes).hexdigest()
    second = run()
    assert first["status"] == second["status"] == status
    assert not first["reused"] and first["new_tool_invocations"] == 2
    assert second["reused"] and second["new_tool_invocations"] == 0
    assert second["simulation"]["new_tool_calls"] == 0
    assert canonical.read_bytes() == original_bytes
    assert hashlib.sha256(canonical.read_bytes()).hexdigest() == original_digest


def test_primitive_sat_checks_all_fixed_width_inputs_and_detects_unsigned_bug(native_simulator, tmp_path):
    good = tmp_path / "good_mac.v"
    good.write_text("""// Verification fixture only; excluded_training=true.
module mac(input signed [7:0] a,b,input [31:0] acc,output [31:0] y);
wire signed [15:0] product=a*b;
assign y=acc+{{16{product[15]}},product};
endmodule
""")
    result = verify_mac_primitive([good], "mac", tmp_path / "correct_proof", timeout=30)
    assert result["status"] == "pass", result
    assert result["proof"]["proof_status"] == "proven"
    assert not result["sequential_proof"]
    wrong = tmp_path / "wrong_mac.v"
    wrong.write_text("""// Verification fixture only; excluded_training=true.
module mac(input [7:0] a,b,input [31:0] acc,output [31:0] y);
assign y=a*b+acc;
endmodule
""")
    failed = verify_mac_primitive([wrong], "mac", tmp_path / "negative_proof", timeout=30)
    assert failed["status"] == "fail", failed
    assert failed["proof"]["proof_status"] == "disproven"


def test_bounded_protocol_scope_and_negative_control(native_simulator, tmp_path):
    correct = fixture_rtl(tmp_path / "protocol_correct.sv")
    proof = verify_bounded_matmul([correct], "verification_fixture", 2, tmp_path / "bounded_good",
                                  steps=10, timeout=20, check_arithmetic=False)
    assert proof["status"] == "pass", proof
    assert proof["proof_status"] == "bounded_proven"
    assert not proof["unbounded_proof"] and not proof["check_arithmetic"]
    bad = fixture_rtl(tmp_path / "protocol_bad.sv", defect="unstable_output")
    rejected = verify_bounded_matmul([bad], "verification_fixture", 2, tmp_path / "bounded_bad",
                                     steps=10, timeout=20, check_arithmetic=False)
    assert rejected["status"] == "fail", rejected
    assert rejected["proof_status"] == "bounded_counterexample"


def test_incompatible_rerun_preserves_success_report(native_simulator, tmp_path):
    import json
    source = fixture_rtl(tmp_path / "correct.sv")
    destination = tmp_path / "verification"
    first = verify_rtl([source], "verification_fixture", 2, destination, seed=1, samples=2)
    assert first["status"] == "pass"
    retained = (destination / "verification.json").read_bytes()
    rejected = verify_rtl([source], "verification_fixture", 2, destination, seed=2, samples=2)
    assert rejected["status"] == "error"
    assert (destination / "verification.json").read_bytes() == retained
    assert json.loads((destination / "verification_request_error.json").read_text())["status"] == "error"
