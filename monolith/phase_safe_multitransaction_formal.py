"""Phase-safe bounded reset/handshake proofs for an evaluated RTL candidate.

This protocol uses a dedicated global-step clock and samples the driver,
scoreboard, and DUT on one clock edge. It is intended to catch valid/ready,
reset-flush, latency, output-order, and register-bank address errors without
the half-cycle counter races in the earlier negedge-driven harness.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from monolith.real_eda import discover_toolchain  # noqa: E402
from monolith.architecture_compiler import COMPILER_VERSIONS  # noqa: E402

READY_SCHEDULES = {
    "always_ready": "1'b1",
    "delayed_ready": "(formal_step >= 12)",
    "periodic_stall": "(formal_step >= 5) && (formal_step[1:0] != 2'b00)",
}
ADDRESS_ASSERTIONS = '''`ifdef FORMAL
  genvar formal_read_port;
  generate for (formal_read_port=0; formal_read_port<READ_PORTS; formal_read_port=formal_read_port+1) begin: formal_read_address_checks
    always @* assert (read_address[formal_read_port*ADDR_WIDTH +: ADDR_WIDTH] < DEPTH);
  end endgenerate
  genvar formal_write_port;
  generate for (formal_write_port=0; formal_write_port<WRITE_PORTS; formal_write_port=formal_write_port+1) begin: formal_write_address_checks
    always @* if (write_enable[formal_write_port])
      assert (write_address[formal_write_port*ADDR_WIDTH +: ADDR_WIDTH] < DEPTH);
  end endgenerate
`endif
'''


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def harness_text(ready_expression: str, expected_latency: int) -> str:
    if expected_latency < 1:
        raise ValueError("expected_latency must be a positive cycle count")
    return '''// Flush one in-flight operation, then check two ordered transactions.
module monolith_sby_phase_safe_harness;
(* gclk *) reg formal_timestep = 1'b0;
always @($global_clock) formal_timestep <= !formal_timestep;
reg clk = 1'b0;
always @(posedge formal_timestep) clk <= !clk;
(* anyconst *) reg [31:0] a_transaction_0, b_transaction_0;
(* anyconst *) reg [31:0] a_transaction_1, b_transaction_1;
(* anyconst *) reg [31:0] a_transaction_2, b_transaction_2;
localparam [7:0] EXPECTED_LATENCY = __EXPECTED_LATENCY__;
reg [7:0] formal_step = 0;
reg [1:0] source_index = 0;
reg [1:0] epoch_accepted = 0, epoch_completed = 0;
reg [2:0] total_accepted = 0;
reg [7:0] accepted_at_1 = 0, accepted_at_2 = 0;
reg output_seen = 0, was_output_stalled = 0, was_input_stalled = 0;
reg [127:0] held_output = 0;
reg [63:0] held_input = 0;
wire rst = (formal_step == 0) || (formal_step == 5);
wire out_ready = __READY_EXPRESSION__;
wire in_valid = !rst &&
  ((source_index == 0 && formal_step >= 3) ||
   (source_index == 1 && formal_step >= 6) ||
   (source_index == 2 && epoch_completed == 1));
reg [31:0] a_flat, b_flat;
always @* begin
  case (source_index)
    0: begin a_flat = a_transaction_0; b_flat = b_transaction_0; end
    1: begin a_flat = a_transaction_1; b_flat = b_transaction_1; end
    2: begin a_flat = a_transaction_2; b_flat = b_transaction_2; end
    default: begin a_flat = 0; b_flat = 0; end
  endcase
end
function automatic [127:0] matmul_reference;
  input [31:0] a_value, b_value;
  reg signed [15:0] p00a, p00b, p01a, p01b;
  reg signed [15:0] p10a, p10b, p11a, p11b;
  begin
    p00a = $signed(a_value[0 +:8]) * $signed(b_value[0 +:8]);
    p00b = $signed(a_value[8 +:8]) * $signed(b_value[16 +:8]);
    p01a = $signed(a_value[0 +:8]) * $signed(b_value[8 +:8]);
    p01b = $signed(a_value[8 +:8]) * $signed(b_value[24 +:8]);
    p10a = $signed(a_value[16 +:8]) * $signed(b_value[0 +:8]);
    p10b = $signed(a_value[24 +:8]) * $signed(b_value[16 +:8]);
    p11a = $signed(a_value[16 +:8]) * $signed(b_value[8 +:8]);
    p11b = $signed(a_value[24 +:8]) * $signed(b_value[24 +:8]);
    matmul_reference[0 +:32] = {{16{p00a[15]}},p00a} + {{16{p00b[15]}},p00b};
    matmul_reference[32 +:32] = {{16{p01a[15]}},p01a} + {{16{p01b[15]}},p01b};
    matmul_reference[64 +:32] = {{16{p10a[15]}},p10a} + {{16{p10b[15]}},p10b};
    matmul_reference[96 +:32] = {{16{p11a[15]}},p11a} + {{16{p11b[15]}},p11b};
  end
endfunction
wire [127:0] expected_1 = matmul_reference(a_transaction_1, b_transaction_1);
wire [127:0] expected_2 = matmul_reference(a_transaction_2, b_transaction_2);
wire in_ready, out_valid;
wire [127:0] c_flat;
monolith_accelerator dut(.clk(clk),.rst(rst),.in_valid(in_valid),.in_ready(in_ready),
  .a_flat(a_flat),.b_flat(b_flat),.out_valid(out_valid),.out_ready(out_ready),.c_flat(c_flat));
always @(posedge clk) begin
  if (formal_step < 80) formal_step <= formal_step + 1'b1;
  if (rst) begin
    epoch_accepted <= 0;
    epoch_completed <= 0;
    output_seen <= 0;
    was_output_stalled <= 0;
    was_input_stalled <= 0;
    held_output <= 0;
    held_input <= 0;
    if (formal_step == 0) begin
      source_index <= 0;
      total_accepted <= 0;
      accepted_at_1 <= 0;
      accepted_at_2 <= 0;
    end
  end else begin
    if (in_valid && in_ready) begin
      if (source_index == 1) accepted_at_1 <= formal_step + 1'b1;
      if (source_index == 2) accepted_at_2 <= formal_step + 1'b1;
      source_index <= source_index + 1'b1;
      total_accepted <= total_accepted + 1'b1;
      if (source_index == 1 || source_index == 2)
        epoch_accepted <= epoch_accepted + 1'b1;
    end
    if (out_valid && out_ready) epoch_completed <= epoch_completed + 1'b1;
    output_seen <= out_valid;
    was_output_stalled <= out_valid && !out_ready;
    was_input_stalled <= in_valid && !in_ready;
    if (out_valid && !out_ready) held_output <= c_flat;
    if (in_valid && !in_ready) held_input <= {a_flat,b_flat};
  end
end
always @(posedge clk) begin
  if (formal_step == 5) begin
    assert (source_index == 1 && total_accepted == 1);
    assert (!out_valid);
  end
  if (formal_step == 5) assert (!out_valid);
  if (!rst) begin
    if (was_output_stalled) assert (out_valid && c_flat == held_output);
    if (was_input_stalled) assert (in_valid && {a_flat,b_flat} == held_input);
    if (in_valid && in_ready) assert (source_index < 3);
    if (out_valid) begin
      assert (source_index >= 2 && epoch_accepted > epoch_completed);
      if (epoch_completed == 0) assert (c_flat == expected_1);
      else if (epoch_completed == 1) assert (c_flat == expected_2);
      else assert (1'b0);
      if (!output_seen) begin
        if (epoch_completed == 0) assert (formal_step - accepted_at_1 == EXPECTED_LATENCY);
        else if (epoch_completed == 1) assert (formal_step - accepted_at_2 == EXPECTED_LATENCY);
      end
      if (out_ready) assert (epoch_completed < 2);
    end
    assert (source_index <= 3);
    assert (epoch_completed <= 2);
  end
  if (formal_step == 70) begin
    assert (source_index == 3 && total_accepted == 3);
    assert (epoch_accepted == 2 && epoch_completed == 2);
    assert (!out_valid && !in_valid);
  end
end
endmodule
'''.replace("__READY_EXPRESSION__", ready_expression).replace(
        "__EXPECTED_LATENCY__", str(expected_latency)
    )


def candidate_from_evaluation(evaluation_path: Path, structural_path: Path | None) -> dict:
    payload = json.loads(evaluation_path.read_text())
    evaluation = payload.get("evaluation", {})
    artifacts = evaluation.get("artifact_hashes", {})
    rtl_files = {}
    for raw_path in artifacts:
        path = Path(raw_path)
        if path.name in {"primitives.v", "architecture.v"} and path.parent.name == "compile":
            rtl_files[path.name] = path
    if set(rtl_files) != {"primitives.v", "architecture.v"}:
        raise ValueError("Candidate evaluation receipt must link exact compile/primitives.v and architecture.v")
    compilation = evaluation.get("compilation", {})
    latency = evaluation.get("execution_metrics", {}).get("observed_latency_cycles")
    if not isinstance(latency, int) or latency < 1:
        latency = evaluation.get("metrics", {}).get("observed_latency_cycles")
    if not isinstance(latency, int) or latency < 1:
        raise ValueError("Candidate receipt does not contain a positive observed_latency_cycles value")
    if structural_path is None:
        structural_path = evaluation_path.parent / "formal/strict-structural-check/result.json"
    structural = json.loads(structural_path.read_text())
    if structural.get("status") != "pass":
        raise ValueError(f"Strict structural check is not PASS: {structural.get('status')}")
    return {
        "candidate_fingerprint": payload["candidate_fingerprint"],
        "candidate_id": payload.get("candidate_id"),
        "compiler_variant": payload.get("compiler_variant"),
        "compiler_protocol": COMPILER_VERSIONS.get(
            payload.get("compiler_variant"), compilation.get("compiler_protocol", "unknown")
        ),
        "rtl_files": [str(rtl_files["primitives.v"]), str(rtl_files["architecture.v"])],
        "rtl_sha256": {
            str(rtl_files["primitives.v"]): sha256(rtl_files["primitives.v"]),
            str(rtl_files["architecture.v"]): sha256(rtl_files["architecture.v"]),
        },
        "strict_structural_check": structural,
        "expected_latency_cycles": latency,
        "evaluation_receipt": str(evaluation_path.resolve()),
        "evaluation_receipt_sha256": sha256(evaluation_path),
    }


def run_proof(candidate: dict, schedule: str, ready_expression: str, sby: Path,
              output_root: Path, run_id: str) -> dict:
    fingerprint = candidate["candidate_fingerprint"]
    destination = output_root / fingerprint / schedule
    destination.mkdir(parents=True, exist_ok=False)
    source_primitives, source_architecture = map(Path, candidate["rtl_files"][:2])
    source_text = source_primitives.read_text()
    endmodule = source_text.rfind("endmodule")
    if endmodule < 0:
        raise ValueError("Generated primitive bundle has no register-bank module terminator")
    formal_text = source_text[:endmodule] + ADDRESS_ASSERTIONS + source_text[endmodule:]
    formal_primitives = destination / "primitives.v"
    formal_primitives.write_text(formal_text)
    architecture = destination / "architecture.v"
    shutil.copy2(source_architecture, architecture)
    harness = destination / "phase_safe_harness.sv"
    harness.write_text(harness_text(ready_expression, candidate["expected_latency_cycles"]))
    config = """[options]
mode bmc
depth 200
timeout 900
multiclock on

[engines]
smtbmc boolector

[script]
read_verilog -formal -sv primitives.v architecture.v phase_safe_harness.sv
hierarchy -check -top monolith_sby_phase_safe_harness
proc
flatten
memory_map
clk2fflogic
opt
dffunmap
check
write_smt2 -wires model.smt2

[files]
primitives.v primitives.v
architecture.v architecture.v
phase_safe_harness.sv phase_safe_harness.sv
"""
    config_path = destination / "proof.sby"
    config_path.write_text(config)
    started = time.monotonic()
    try:
        process = subprocess.run([str(sby), "-f", "proof.sby"], cwd=destination,
                                 capture_output=True, text=True, timeout=960)
        stdout, stderr, return_code = process.stdout, process.stderr, process.returncode
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return_code = None
    (destination / "stdout.log").write_text(stdout)
    (destination / "stderr.log").write_text(stderr)
    status_path = destination / "proof/status"
    sby_status = status_path.read_text().strip() if status_path.is_file() else "MISSING"
    logfile = destination / "proof/logfile.txt"
    passed = return_code == 0 and sby_status.startswith("PASS")
    record = {
        "protocol": "monolith-v1-phase-safe-reset-flush-two-transaction-bmc-v2",
        "run_id": run_id,
        "candidate_fingerprint": fingerprint,
        "candidate_id": candidate.get("candidate_id"),
        "compiler_variant": candidate.get("compiler_variant"),
        "compiler_protocol": candidate.get("compiler_protocol"),
        "mode": "bounded model checking",
        "engine": "smtbmc boolector",
        "ready_schedule": schedule,
        "status": "pass" if passed else "timeout" if return_code is None else "fail",
        "sby_status": sby_status,
        "sby_return_code": return_code,
        "transactions": {
            "accepted_total": 3,
            "first_flushed_by_reset": 1,
            "post_reset_ordered_outputs": 2,
            "all_inputs_symbolic": True,
        },
        "expected_latency_cycles": candidate["expected_latency_cycles"],
        "scope": "One initial synchronous reset, one accepted in-flight operation flushed by reset at formal cycle 5, then two ordered N=2 transactions over six unconstrained 32-bit signed-int8 matrix inputs. Checks three input handshakes, no spurious/duplicate outputs, exact observed acceptance-to-first-out_valid latency for both post-reset operations, wrap32 arithmetic, output order, valid/ready backpressure stability, completion by cycle 70, and register-bank address bounds. One fixed output-ready schedule per proof.",
        "claim_limit": "Bounded finite schedule; does not prove arbitrary reset timing, arbitrary ready sequences, or unbounded transaction counts.",
        "rtl_sha256": candidate["rtl_sha256"],
        "source_primitives_sha256": sha256(source_primitives),
        "formal_primitives_sha256": sha256(formal_primitives),
        "formal_only_assertions_removed_restore_source": formal_text.replace(ADDRESS_ASSERTIONS, "", 1) == source_text,
        "architecture_sha256": sha256(architecture),
        "harness_sha256": sha256(harness),
        "config_sha256": sha256(config_path),
        "sby_log_sha256": sha256(logfile) if logfile.is_file() else None,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "strict_structural_check": candidate["strict_structural_check"],
        "evaluation_receipt": candidate.get("evaluation_receipt"),
        "evaluation_receipt_sha256": candidate.get("evaluation_receipt_sha256"),
        "receipt_dir": str(destination.resolve()),
    }
    (destination / "result.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", required=True, type=Path,
                        help="candidate-evaluation.json with exact compile artifact hashes")
    parser.add_argument("--structural-check", type=Path,
                        help="strict structural check result.json (defaults beside the evaluation receipt)")
    parser.add_argument("--output", required=True, type=Path,
                        help="new receipt directory; it must not already contain proof results")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit(f"Refusing to overwrite nonempty output directory: {args.output}")
    candidate = candidate_from_evaluation(args.evaluation, args.structural_check)
    toolchain = discover_toolchain()
    sby = Path(toolchain["root"]) / "bin" / "sby"
    args.output.mkdir(parents=True, exist_ok=True)
    run_id = f"phase-safe-{time.time_ns()}"
    records = []
    for schedule, ready_expression in READY_SCHEDULES.items():
        record = run_proof(candidate, schedule, ready_expression, sby, args.output, run_id)
        records.append(record)
        print(json.dumps({"schedule": schedule, "status": record["status"],
                          "sby_status": record["sby_status"], "receipt_dir": record["receipt_dir"]},
                         sort_keys=True), flush=True)
    result = {
        "protocol": "monolith-v1-phase-safe-reset-flush-two-transaction-bmc-v2",
        "run_id": run_id,
        "candidate_fingerprint": candidate["candidate_fingerprint"],
        "compiler_variant": candidate.get("compiler_variant"),
        "status": "pass" if all(row["status"] == "pass" for row in records) else "incomplete",
        "proof_count": len(records),
        "proofs": records,
        "claim_limit": "A PASS covers one reset-flushed operation followed by two ordered transactions over all symbolic signed-int8 inputs for each listed fixed ready schedule. It remains bounded model checking.",
    }
    summary = args.output / "summary.json"
    summary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": result["status"], "proof_count": len(records),
                      "passed": sum(row["status"] == "pass" for row in records),
                      "summary": str(summary.resolve())}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
