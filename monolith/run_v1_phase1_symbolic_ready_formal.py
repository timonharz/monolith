"""Bounded multi-transaction proofs with arbitrary, bounded-fair output ready.

This additive harness preserves the fixed-schedule BMC and PDR receipts. It
explores every output-ready pattern with at most three consecutive stall cycles
under the same reset-stress sequence and symbolic matrix operands.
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
sys.path.insert(0, str(ROOT / "monolith"))
import run_v1_phase1_multitransaction_formal as base  # noqa: E402

PHASE1 = ROOT / "runs/monolith-architecture-intelligence-v1/phase1-verification-timing-2026-11-19"
RUN_ID = f"symbolic-ready-{time.time_ns()}"
FINGERPRINTS = (
    "296e36b543c3de1f8dde2a72a94351b65f07a80c3d10fec1c2d1d0db744c8114",
    "d719b59808e86d6bf1d3c2d7320ef68feca37fffe0655d3c12f5fd480a936490",
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def symbolic_ready_harness() -> str:
    body = base.harness_text("1'b1")
    body = body.replace(
        "wire out_ready = 1'b1;",
        """(* anyseq *) reg formal_out_ready;
wire out_ready = formal_out_ready;
reg [1:0] output_stall_age = 0;
always @(posedge clk) begin
  if (rst || !out_valid || out_ready) output_stall_age <= 0;
  else if (output_stall_age < 2'd3) output_stall_age <= output_stall_age + 1'b1;
end""",
        1,
    )
    if "(* anyseq *) reg formal_out_ready;" not in body:
        raise RuntimeError("Failed to replace the fixed ready schedule with symbolic ready")
    body = body.replace(
        "always @* begin\n  if (reset_seen && !rst) begin",
        """always @* begin
  if (reset_seen && !rst && out_valid && output_stall_age == 2'd3)
    assume (out_ready);
  if (reset_seen && !rst) begin""",
        1,
    )
    if "assume (out_ready);" not in body:
        raise RuntimeError("Failed to add the bounded fairness assumption")
    return body


def run_one(candidate: dict, body: str, sby: Path, run_dir: Path) -> dict:
    fingerprint = candidate["candidate_fingerprint"]
    destination = run_dir / fingerprint
    destination.mkdir(parents=True, exist_ok=False)
    rtl_primitives, rtl_architecture = map(Path, candidate["rtl_files"][:2])
    source_text = rtl_primitives.read_text()
    endmodule = source_text.rfind("endmodule")
    if endmodule < 0:
        raise ValueError("Generated primitive bundle has no register-bank module terminator")
    formal_text = source_text[:endmodule] + base.ADDRESS_ASSERTIONS + source_text[endmodule:]
    (destination / "primitives.v").write_text(formal_text)
    shutil.copy2(rtl_architecture, destination / "architecture.v")
    (destination / "reset_harness.sv").write_text(body)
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
    (destination / "proof.sby").write_text(config)
    try:
        completed = subprocess.run(
            [str(sby), "-f", "proof.sby"], cwd=destination,
            capture_output=True, text=True, timeout=960,
        )
        stdout, stderr, return_code = completed.stdout, completed.stderr, completed.returncode
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return_code = None
    (destination / "stdout.log").write_text(stdout)
    (destination / "stderr.log").write_text(stderr)
    status_path = destination / "proof" / "status"
    status = status_path.read_text().strip() if status_path.is_file() else "MISSING"
    logfile = destination / "proof" / "logfile.txt"
    passed = return_code == 0 and status.startswith("PASS")
    receipt = {
        "candidate_fingerprint": fingerprint,
        "run_id": RUN_ID,
        "compiler_variant": candidate["compiler_variant"],
        "mode": "bounded model checking",
        "engine": "smtbmc boolector",
        "depth_global_clock_steps": 100,
        "ready_model": "symbolic anyseq output_ready, constrained only to allow no more than three consecutive stalled cycles while out_valid is high",
        "reset_model": "fixed synchronous reset at formal cycles 0 and 5; second reset flushes the first accepted transaction",
        "input_model": "three symbolic 32-bit A/B operand pairs; first is reset-aborted, next two must complete in order",
        "assertions": [
            "input valid/payload remains stable under input backpressure",
            "output valid/result remains stable under output backpressure",
            "exact 9-cycle output-valid latency after each post-reset acceptance",
            "two ordered signed INT8 N=2 wrap32 results",
            "exactly three accepted transactions including the reset-aborted one and two completed outputs by cycle 45",
            "register-bank read addresses remain in range and writes use in-range addresses",
        ],
        "status": "pass" if passed else "timeout" if status.startswith("TIMEOUT") or return_code is None else "fail",
        "sby_status": status,
        "sby_return_code": return_code,
        "rtl_sha256": candidate["rtl_sha256"],
        "architecture_sha256": sha(destination / "architecture.v"),
        "source_primitives_sha256": sha(rtl_primitives),
        "formal_primitives_sha256": sha(destination / "primitives.v"),
        "formal_only_assertions_removed_restore_source": formal_text.replace(base.ADDRESS_ASSERTIONS, "", 1) == source_text,
        "harness_sha256": sha(destination / "reset_harness.sv"),
        "config_sha256": sha(destination / "proof.sby"),
        "sby_log_sha256": sha(logfile) if logfile.is_file() else None,
        "strict_structural_check": candidate["strict_structural_check"],
        "claim_limit": "Bounded proof through 100 global clock steps for the fixed reset sequence and all ready schedules satisfying the three-cycle stall bound. It does not establish unbounded correctness or arbitrary reset behavior.",
        "receipt_dir": str(destination),
    }
    (destination / "result.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", choices=("all", *FINGERPRINTS), default="all")
    args = parser.parse_args()
    previous = json.loads((base.FOLLOWUP / "summary.json").read_text())
    candidates = previous["candidates"] if args.candidate == "all" else [
        row for row in previous["candidates"] if row["candidate_fingerprint"] == args.candidate
    ]
    run_dir = PHASE1 / "symbolic-ready-formal" / RUN_ID
    run_dir.mkdir(parents=True, exist_ok=False)
    body = symbolic_ready_harness()
    sby = Path(base.discover_toolchain()["root"]) / "bin" / "sby"
    records = []
    for candidate in candidates:
        record = run_one(candidate, body, sby, run_dir)
        records.append(record)
        print(json.dumps({"candidate": record["candidate_fingerprint"],
                          "status": record["status"], "sby_status": record["sby_status"]},
                         sort_keys=True), flush=True)
    passed = bool(records) and all(record["status"] == "pass" for record in records)
    summary = {
        "protocol": "monolith-v1-symbolic-ready-three-transaction-reset-stress-bmc-v1",
        "compiler_variant": previous["compiler_variant"],
        "run_id": RUN_ID,
        "status": "pass" if passed else "incomplete",
        "proof_count": len(records),
        "passed_count": sum(record["status"] == "pass" for record in records),
        "ready_model": "arbitrary per-cycle output_ready, with assumption of at most three consecutive stall cycles whenever out_valid is asserted",
        "reset_model": "fixed synchronous reset at cycles 0 and 5; first operation is flushed, then two transactions complete",
        "claim_limit": "Bounded to 100 global clock steps; covers all output-ready schedules under the stated fairness bound, but not arbitrary reset schedules or unbounded behavior.",
        "candidates": records,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": summary["status"], "proof_count": len(records),
                      "passed_count": summary["passed_count"], "summary": str(run_dir / "summary.json")},
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
