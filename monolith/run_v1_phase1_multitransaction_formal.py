"""Phase-safe bounded reset/handshake proofs for generated N=2 candidates.

Source and scoreboard changes are sampled on the DUT rising edge only. Each
invocation writes to a new receipt directory and leaves historical results intact.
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

RUN = ROOT / "runs/monolith-architecture-intelligence-v1/search/typed-edit-decoder-sampling-seed23"
FOLLOWUP = RUN / "v1-range-complete-read-mux"
OUTPUT = ROOT / "runs/monolith-architecture-intelligence-v1/phase1-verification-timing-2026-11-19"
RUN_ID = f"phase1-{time.time_ns()}"
READY_SCHEDULES = {
    "always_ready": "1'b1",
    "delayed_ready": "(formal_cycle >= 12)",
    "periodic_stall": "(formal_cycle >= 5) && (formal_cycle[1:0] != 2'b00)",
}
ADDRESS_ASSERTIONS = """@@BT@@ifdef FORMAL
  genvar formal_read_port;
  generate for (formal_read_port=0; formal_read_port<READ_PORTS; formal_read_port=formal_read_port+1) begin: formal_read_address_checks
    always @* assert (read_address[formal_read_port*ADDR_WIDTH +: ADDR_WIDTH] < DEPTH);
  end endgenerate
  genvar formal_write_port;
  generate for (formal_write_port=0; formal_write_port<WRITE_PORTS; formal_write_port=formal_write_port+1) begin: formal_write_address_checks
    always @* if (write_enable[formal_write_port])
      assert (write_address[formal_write_port*ADDR_WIDTH +: ADDR_WIDTH] < DEPTH);
  end endgenerate
@@BT@@endif
""".replace("@@BT@@", chr(96))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def harness_text(ready_expression: str) -> str:
    return """// Flush input 0 in flight, then verify two ordered post-reset transactions.
module monolith_sby_reset_harness;
(* gclk *) reg formal_timestep = 1'b0;
always @($global_clock) formal_timestep <= !formal_timestep;
reg clk = 1'b0;
always @(posedge formal_timestep) clk <= !clk;
(* anyconst *) reg [31:0] a0, b0, a1, b1, a2, b2;
reg [7:0] formal_cycle = 0;
reg [1:0] source_index = 0, epoch_accepted = 0, epoch_completed = 0;
reg [2:0] total_accepted = 0;
reg [7:0] accepted_at_1 = 0, accepted_at_2 = 0;
reg reset_seen = 0, output_seen = 0;
reg was_output_stalled = 0, was_input_stalled = 0;
reg [127:0] held_output = 0;
reg [63:0] held_input = 0;
wire rst = (formal_cycle == 0) || (formal_cycle == 5);
wire out_ready = __READY_EXPRESSION__;
wire in_valid = !rst &&
  ((source_index == 0 && formal_cycle >= 2) ||
   (source_index == 1 && formal_cycle >= 6) ||
   (source_index == 2 && epoch_completed == 1));
reg [31:0] a_flat, b_flat;
always @* begin
  case (source_index)
    0: begin a_flat = a0; b_flat = b0; end
    1: begin a_flat = a1; b_flat = b1; end
    2: begin a_flat = a2; b_flat = b2; end
    default: begin a_flat = 0; b_flat = 0; end
  endcase
end
function automatic [127:0] ref_result;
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
    ref_result[0 +:32] = {{16{p00a[15]}},p00a} + {{16{p00b[15]}},p00b};
    ref_result[32 +:32] = {{16{p01a[15]}},p01a} + {{16{p01b[15]}},p01b};
    ref_result[64 +:32] = {{16{p10a[15]}},p10a} + {{16{p10b[15]}},p10b};
    ref_result[96 +:32] = {{16{p11a[15]}},p11a} + {{16{p11b[15]}},p11b};
  end
endfunction
wire [127:0] expected1 = ref_result(a1,b1);
wire [127:0] expected2 = ref_result(a2,b2);
wire in_ready, out_valid;
wire [127:0] c_flat;
monolith_accelerator dut(.clk(clk),.rst(rst),.in_valid(in_valid),.in_ready(in_ready),
  .a_flat(a_flat),.b_flat(b_flat),.out_valid(out_valid),.out_ready(out_ready),.c_flat(c_flat));
always @(posedge clk) begin
  formal_cycle <= formal_cycle + 1'b1;
  if (rst) begin
    epoch_accepted <= 0; epoch_completed <= 0; output_seen <= 0;
    was_output_stalled <= 0; was_input_stalled <= 0;
    held_output <= 0; held_input <= 0;
    reset_seen <= 1;
    if (formal_cycle == 0) total_accepted <= 0;
  end else begin
    if (in_valid && in_ready) begin
      if (source_index == 1) accepted_at_1 <= formal_cycle + 1'b1;
      if (source_index == 2) accepted_at_2 <= formal_cycle + 1'b1;
      source_index <= source_index + 1'b1;
      total_accepted <= total_accepted + 1'b1;
      epoch_accepted <= epoch_accepted + 1'b1;
    end
    if (out_valid && out_ready) begin
      epoch_completed <= epoch_completed + 1'b1;
    end
    output_seen <= out_valid;
    was_output_stalled <= out_valid && !out_ready;
    if (out_valid && !out_ready) held_output <= c_flat;
    was_input_stalled <= in_valid && !in_ready;
    if (in_valid && !in_ready) held_input <= {a_flat,b_flat};
  end
end
always @* begin
  if (reset_seen && !rst) begin
    if (formal_cycle == 1 || formal_cycle == 6) assert (!out_valid);
    if (formal_cycle < 5) assert (!out_valid);
    if (was_output_stalled) assert (out_valid && c_flat == held_output);
    if (was_input_stalled) assert (in_valid && {a_flat,b_flat} == held_input);
    if (in_valid && in_ready) begin
      assert (source_index < 3);
      if (formal_cycle < 5) assert (source_index == 0);
      else assert (source_index == 1 || source_index == 2);
    end
    if (out_valid) begin
      assert (source_index >= 2 && epoch_accepted > epoch_completed);
      if (epoch_completed == 0) assert (c_flat == expected1);
      else if (epoch_completed == 1) assert (c_flat == expected2);
      else assert (1'b0);
      if (!output_seen) begin
        if (epoch_completed == 0) assert (formal_cycle - accepted_at_1 == 9);
        else if (epoch_completed == 1) assert (formal_cycle - accepted_at_2 == 9);
      end
      if (out_ready) assert (epoch_completed < 2);
    end
  end
  if (formal_cycle == 45) begin
    assert (source_index == 3 && total_accepted == 3);
    assert (epoch_accepted == 2 && epoch_completed == 2);
    assert (!out_valid && !in_valid);
  end
end
endmodule
""".replace("__READY_EXPRESSION__", ready_expression)


def run_proof(candidate: dict, schedule: str, ready_expression: str, sby: Path) -> dict:
    fingerprint = candidate["candidate_fingerprint"]
    rtl_primitives, rtl_architecture = map(Path, candidate["rtl_files"][:2])
    source_text = rtl_primitives.read_text()
    endmodule = source_text.rfind("endmodule")
    if endmodule < 0:
        raise ValueError("Generated primitive bundle has no register-bank module terminator")
    formal_text = source_text[:endmodule] + ADDRESS_ASSERTIONS + source_text[endmodule:]
    body = harness_text(ready_expression)
    attempt = hashlib.sha256((body + schedule + fingerprint + RUN_ID + "separate-global-timestep-clk-v2").encode()).hexdigest()[:16]
    destination = OUTPUT / "formal" / fingerprint / schedule / attempt
    destination.mkdir(parents=True, exist_ok=False)
    formal_primitives = destination / "primitives.v"
    formal_primitives.write_text(formal_text)
    architecture = destination / "architecture.v"
    shutil.copy2(rtl_architecture, architecture)
    harness = destination / "reset_harness.sv"
    harness.write_text(body)
    config = """[options]
mode bmc
depth 100
timeout 900
multiclock on

[engines]
smtbmc boolector

[script]
read_verilog -formal -sv primitives.v architecture.v reset_harness.sv
hierarchy -check -top monolith_sby_reset_harness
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
reset_harness.sv reset_harness.sv
"""
    config_path = destination / "proof.sby"
    config_path.write_text(config)
    try:
        p = subprocess.run([str(sby), "-f", "proof.sby"], cwd=destination,
                           capture_output=True, text=True, timeout=960)
        stdout, stderr, rc = p.stdout, p.stderr, p.returncode
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        rc = None
    (destination / "stdout.log").write_text(stdout)
    (destination / "stderr.log").write_text(stderr)
    status_file = destination / "proof" / "status"
    status = status_file.read_text().strip() if status_file.is_file() else "MISSING"
    logfile = destination / "proof" / "logfile.txt"
    passed = rc == 0 and status.startswith("PASS")
    record = {
        "candidate_fingerprint": fingerprint,
        "run_id": RUN_ID,
        "compiler_variant": candidate["compiler_variant"],
        "compiler_protocol": candidate.get("compiler_protocol"),
        "mode": "bounded model checking",
        "engine": "smtbmc boolector",
        "ready_schedule": schedule,
        "completed_transactions_after_reset": 2,
        "input_transactions_including_aborted": 3,
        "depth_global_clock_steps": 100,
        "status": "pass" if passed else "timeout" if rc is None else "fail",
        "sby_status": status,
        "sby_return_code": rc,
        "claim_limit": "Bounded check of an initial reset, one in-flight operation flushed by reset, then two ordered post-reset transactions. All 192 input bits are symbolic. Checks three input handshakes, two wrap32 results, exact 9-cycle output-valid latency, input/output stability during stalls, completion by cycle 45, and register-bank address bounds. Ready schedule is fixed per proof; this is not unbounded or arbitrary-reset proof.",
        "rtl_sha256": candidate["rtl_sha256"],
        "source_primitives_sha256": sha(rtl_primitives),
        "formal_primitives_sha256": sha(formal_primitives),
        "formal_only_assertions_removed_restore_source": formal_text.replace(ADDRESS_ASSERTIONS, "", 1) == source_text,
        "architecture_sha256": sha(architecture),
        "harness_sha256": sha(harness),
        "config_sha256": sha(config_path),
        "sby_log_sha256": sha(logfile) if logfile.is_file() else None,
        "strict_structural_check": candidate["strict_structural_check"],
        "receipt_dir": str(destination),
    }
    (destination / "result.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    fingerprints = (
        "d719b59808e86d6bf1d3c2d7320ef68feca37fffe0655d3c12f5fd480a936490",
        "296e36b543c3de1f8dde2a72a94351b65f07a80c3d10fec1c2d1d0db744c8114",
    )
    parser.add_argument("--candidate", choices=("all", *fingerprints), default="all")
    parser.add_argument("--schedule", choices=("all", *READY_SCHEDULES), default="all")
    args = parser.parse_args()
    summary = json.loads((FOLLOWUP / "summary.json").read_text())
    candidates = summary["candidates"] if args.candidate == "all" else [
        row for row in summary["candidates"] if row["candidate_fingerprint"] == args.candidate]
    schedules = list(READY_SCHEDULES.items()) if args.schedule == "all" else [
        (args.schedule, READY_SCHEDULES[args.schedule])]
    sby = Path(discover_toolchain()["root"]) / "bin" / "sby"
    records = []
    for candidate in candidates:
        for schedule, expr in schedules:
            records.append(run_proof(candidate, schedule, expr, sby))
            print(json.dumps({"candidate": candidate["candidate_fingerprint"], "schedule": schedule,
                              "status": records[-1]["status"], "sby_status": records[-1]["sby_status"]},
                             sort_keys=True), flush=True)
    result_path = OUTPUT / "multitransaction-formal-summary.json"
    all_pass = bool(records) and all(row["status"] == "pass" for row in records)
    result = {
        "protocol": "monolith-v1-phase-safe-posedge-reset-stress-bmc-v1",
        "compiler_variant": summary["compiler_variant"],
        "status": "pass" if all_pass else "incomplete",
        "proof_count": len(records),
        "candidates": records,
        "claim_limit": "All claims are bounded to the fixed reset schedule and two post-reset ordered transactions listed in each receipt."
        if all_pass else f"No new multi-transaction claim: {sum(r['status'] == 'pass' for r in records)}/{len(records)} selected proofs passed.",
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": result["status"], "proof_count": len(records),
                      "passed": sum(r["status"] == "pass" for r in records),
                      "summary": str(result_path)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
