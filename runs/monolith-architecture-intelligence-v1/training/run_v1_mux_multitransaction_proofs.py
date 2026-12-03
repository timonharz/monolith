"""Retired phase-unsafe two-transaction proof attempt.

Historical outputs are retained for diagnosis. Do not use this runner for new
claims; use ``monolith/phase_safe_multitransaction_formal.py`` instead.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from monolith.real_eda import discover_toolchain  # noqa: E402

RUN = ROOT / "runs/monolith-architecture-intelligence-v1/search/typed-edit-decoder-sampling-seed23"
FOLLOWUP = RUN / "v1-range-complete-read-mux"
OUTPUT = FOLLOWUP / "formal/valid-held-two-transaction-v1"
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


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def harness_text(ready_expression: str) -> str:
    return '''// Two symbolic transactions, with each next input presented after its predecessor completes.
module monolith_sby_two_transaction_harness;
(* gclk *) reg clk = 1'b0;
always @($global_clock) clk <= !clk;
(* anyconst *) reg [31:0] a_transaction_0;
(* anyconst *) reg [31:0] b_transaction_0;
(* anyconst *) reg [31:0] a_transaction_1;
(* anyconst *) reg [31:0] b_transaction_1;
reg rst, in_valid, out_ready;
reg [6:0] formal_step = 0;
reg [1:0] completed_count;
reg [1:0] accepted_count;
reg output_handshake;
reg [127:0] held;
reg was_stalled, bad_seen;
reg [31:0] a_flat, b_flat;
function automatic [127:0] matmul_reference;
  input [31:0] a_value;
  input [31:0] b_value;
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
wire [127:0] expected_0 = matmul_reference(a_transaction_0, b_transaction_0);
wire [127:0] expected_1 = matmul_reference(a_transaction_1, b_transaction_1);
always @* begin
  rst = (formal_step == 0);
  out_ready = __READY_EXPRESSION__;
  if (accepted_count == 0) begin
    a_flat = a_transaction_0;
    b_flat = b_transaction_0;
  end else if (accepted_count == 1) begin
    a_flat = a_transaction_1;
    b_flat = b_transaction_1;
  end else begin
    a_flat = 0;
    b_flat = 0;
  end
end
// Drive valid on the falling edge and hold it until the next rising-edge
// ready handshake has been recorded. This avoids changing stimulus on the
// same derived-clock phase used by the DUT.
always @(negedge clk) begin
  if (rst) in_valid <= 0;
  else if ((accepted_count == 0 && formal_step >= 3) ||
           (accepted_count == 1 && completed_count == 1)) in_valid <= 1;
  else in_valid <= 0;
end
always @(negedge clk) begin
  if (rst) completed_count <= 0;
  else if (output_handshake) completed_count <= completed_count + 1'b1;
end
always @(negedge clk) begin
  if (formal_step < 72) formal_step <= formal_step + 1'b1;
end
wire in_ready, out_valid;
wire [127:0] c_flat;
monolith_accelerator dut(.clk(clk),.rst(rst),.in_valid(in_valid),.in_ready(in_ready),
  .a_flat(a_flat),.b_flat(b_flat),.out_valid(out_valid),.out_ready(out_ready),.c_flat(c_flat));
wire selected_result_wrong = (completed_count == 0) ? (c_flat != expected_0) :
                             (completed_count == 1) ? (c_flat != expected_1) : 1'b1;
wire violation = (!rst) &&
  ((out_valid && selected_result_wrong) ||
   (accepted_count > (completed_count + 1'b1)) ||
   (in_valid && in_ready && (accepted_count >= 2)) ||
   (was_stalled && (!out_valid || (c_flat != held))));
wire fail = bad_seen || violation;
wire done = (completed_count == 2) && (accepted_count == 2);
always @(posedge clk) begin
  if (rst) begin
    accepted_count <= 0;
    output_handshake <= 0;
    held <= 0;
    was_stalled <= 0;
    bad_seen <= 0;
  end else begin
    if (violation) bad_seen <= 1;
    was_stalled <= out_valid && !out_ready;
    if (out_valid && !out_ready) held <= c_flat;
    output_handshake <= out_valid && out_ready;
    if (in_valid && in_ready) accepted_count <= accepted_count + 1'b1;
  end
end
always @(posedge clk) begin
  if (formal_step >= 1) assert (!fail);
  if (formal_step == 70) assert (done);
end
endmodule
'''.replace("__READY_EXPRESSION__", ready_expression)


def run_proof(candidate: dict, schedule: str, ready_expression: str, sby: Path) -> dict:
    fingerprint = candidate["candidate_fingerprint"]
    destination = OUTPUT / fingerprint / schedule
    destination.mkdir(parents=True, exist_ok=True)
    source_primitives = Path(candidate["rtl_files"][0])
    source_architecture = Path(candidate["rtl_files"][1])
    source_text = source_primitives.read_text()
    endmodule = source_text.rfind("endmodule")
    if endmodule < 0:
        raise ValueError("Generated primitive bundle has no register-bank module terminator")
    formal_text = source_text[:endmodule] + ADDRESS_ASSERTIONS + source_text[endmodule:]
    formal_primitives = destination / "primitives.v"
    formal_primitives.write_text(formal_text)
    if formal_text.replace(ADDRESS_ASSERTIONS, "", 1) != source_text:
        raise ValueError("Formal-only address assertions changed generated primitive logic")
    architecture = destination / "architecture.v"
    shutil.copy2(source_architecture, architecture)
    harness = destination / "two_transaction_harness.sv"
    harness.write_text(harness_text(ready_expression))
    config = '''[options]
mode bmc
depth 80
timeout 600
multiclock on

[engines]
smtbmc boolector

[script]
read_verilog -formal -sv primitives.v architecture.v two_transaction_harness.sv
hierarchy -check -top monolith_sby_two_transaction_harness
proc
flatten
async2sync
memory_map
opt
dffunmap
check
write_smt2 -wires model.smt2

[files]
primitives.v primitives.v
architecture.v architecture.v
two_transaction_harness.sv two_transaction_harness.sv
'''
    config_path = destination / "proof.sby"
    config_path.write_text(config)
    try:
        process = subprocess.run([str(sby), "-f", "proof.sby"], cwd=destination,
                                 capture_output=True, text=True, timeout=720)
        stdout, stderr, return_code = process.stdout, process.stderr, process.returncode
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return_code = None
    (destination / "stdout.log").write_text(stdout)
    (destination / "stderr.log").write_text(stderr)
    status_file = destination / "proof" / "status"
    sby_status = status_file.read_text().strip() if status_file.is_file() else "MISSING"
    logfile = destination / "proof" / "logfile.txt"
    passed = return_code == 0 and sby_status.startswith("PASS")
    record = {
        "candidate_fingerprint": fingerprint,
        "compiler_variant": candidate["compiler_variant"],
        "compiler_protocol": candidate["compiler_protocol"],
        "mode": "bounded model checking",
        "engine": "smtbmc boolector",
        "ready_schedule": schedule,
        "transactions": 2,
        "depth": 80,
        "tool_timeout_seconds": 600,
        "status": "pass" if passed else "timeout" if return_code is None else "fail",
        "sby_status": sby_status,
        "sby_return_code": return_code,
        "scope": "One synchronous reset followed by two ordered N=2 transactions. All 128 input bits (two signed-int8 matrix pairs) are unconstrained. A negedge-driven source holds valid and the selected input stable until each in_ready handshake; it issues transaction 1 only after transaction 0's output handshake. The proof checks exactly two input handshakes, two ordered wrap32 results, no duplicate acceptance, stable output data under stalls, completion by formal step 70, and explicit register-bank read/write bounds. The named output-ready schedule is fixed per proof.",
        "rtl_sha256": candidate["rtl_sha256"],
        "source_primitives_sha256": sha(source_primitives),
        "formal_primitives_sha256": sha(formal_primitives),
        "formal_only_assertions_removed_restore_source": formal_text.replace(ADDRESS_ASSERTIONS, "", 1) == source_text,
        "architecture_sha256": sha(architecture),
        "harness_sha256": sha(harness),
        "config_sha256": sha(config_path),
        "sby_log_sha256": sha(logfile) if logfile.is_file() else None,
        "strict_structural_check": candidate["strict_structural_check"],
    }
    (destination / "result.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return record


def main() -> None:
    raise SystemExit(
        "Retired: this harness split handshake accounting across clock phases. "
        "Use monolith/phase_safe_multitransaction_formal.py for new proofs."
    )
    summary = json.loads((FOLLOWUP / "summary.json").read_text())
    toolchain = discover_toolchain()
    sby = Path(toolchain["root"]) / "bin" / "sby"
    records = []
    for candidate in summary["candidates"]:
        for schedule, ready_expression in READY_SCHEDULES.items():
            record = run_proof(candidate, schedule, ready_expression, sby)
            records.append(record)
            progress = {
                "protocol": "monolith-v1-negedge-driven-two-transaction-bounded-formal-v2",
                "completed_proofs": len(records),
                "planned_proofs": len(summary["candidates"]) * len(READY_SCHEDULES),
                "latest": {"candidate_fingerprint": record["candidate_fingerprint"],
                           "ready_schedule": schedule, "status": record["status"]},
                "records": records,
            }
            (OUTPUT / "progress.json").write_text(json.dumps(progress, indent=2, sort_keys=True) + "\n")
    result = {
        "protocol": "monolith-v1-negedge-driven-two-transaction-bounded-formal-v2",
        "compiler_variant": summary["compiler_variant"],
        "candidates": records,
        "ready_schedules": list(READY_SCHEDULES),
        "claim_limit": ("Each PASS covers two ordered transactions over all 128 symbolic N=2 input bits for one fixed ready schedule. This remains bounded model checking and does not prove arbitrary transaction counts or arbitrary valid/ready/reset behavior." if all(row["status"] == "pass" for row in records) else f"No multi-transaction correctness claim is made: {sum(row['status'] == 'pass' for row in records)}/{len(records)} fixed-schedule proofs passed. Failed traces are retained as unresolved formal harness/clock-phase diagnostics, not classified as RTL counterexamples. This run does not prove arbitrary transaction counts or arbitrary valid/ready/reset behavior."),
        "status": "complete" if all(row["status"] == "pass" for row in records) else "incomplete",
    }
    (FOLLOWUP / "multitransaction-formal-summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": result["status"], "proofs": len(records),
                      "pass_count": sum(row["status"] == "pass" for row in records),
                      "results": [{"candidate": row["candidate_fingerprint"],
                                   "schedule": row["ready_schedule"], "status": row["status"],
                                   "sby_status": row["sby_status"]} for row in records]},
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
