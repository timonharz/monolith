"""Bounded multi-transaction proofs over exhaustive output stall lengths.

For each output, a two-bit symbolic delay selects 0, 1, 2, or 3 consecutive
stall cycles before the handshake. These choices cover every output-ready
pattern with at most three consecutive stalls while avoiding per-cycle ready
variables that made the prior SAT query intractable.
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
import run_v1_phase1_multitransaction_formal as bmc  # noqa: E402

PHASE1 = ROOT / "runs/monolith-architecture-intelligence-v1/phase1-verification-timing-2026-11-19"
FINGERPRINTS = (
    "296e36b543c3de1f8dde2a72a94351b65f07a80c3d10fec1c2d1d0db744c8114",
    "d719b59808e86d6bf1d3c2d7320ef68feca37fffe0655d3c12f5fd480a936490",
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stall_length_harness() -> str:
    body = bmc.harness_text("1'b1")
    body = body.replace(
        "wire out_ready = 1'b1;",
        """(* anyconst *) reg [1:0] formal_stalls_for_output_1;
(* anyconst *) reg [1:0] formal_stalls_for_output_2;
wire [1:0] selected_stall_length =
  (epoch_completed == 0) ? formal_stalls_for_output_1 : formal_stalls_for_output_2;
reg [1:0] output_stall_age = 0;
wire out_ready = !out_valid || (output_stall_age >= selected_stall_length);
always @(posedge clk) begin
  if (rst || !out_valid || out_ready) output_stall_age <= 0;
  else if (output_stall_age < 2'd3) output_stall_age <= output_stall_age + 1'b1;
end""",
        1,
    )
    if "formal_stalls_for_output_1" not in body or "formal_stalls_for_output_2" not in body:
        raise RuntimeError("Failed to add the two symbolic output stall lengths")
    old = """      if (epoch_completed == 0) assert (c_flat == expected1);
      else if (epoch_completed == 1) assert (c_flat == expected2);
      else assert (1'b0);
      if (!output_seen) begin
        if (epoch_completed == 0) assert (formal_cycle - accepted_at_1 == 9);
        else if (epoch_completed == 1) assert (formal_cycle - accepted_at_2 == 9);
      end"""
    new = """      if (!output_seen) begin
        if (epoch_completed == 0) begin
          assert (c_flat == expected1);
          assert (formal_cycle - accepted_at_1 == 9);
        end else if (epoch_completed == 1) begin
          assert (c_flat == expected2);
          assert (formal_cycle - accepted_at_2 == 9);
        end else assert (1'b0);
      end"""
    body = body.replace(old, new, 1)
    if old in body:
        raise RuntimeError("Failed to move result comparison to first output-valid cycle")
    if "assert (c_flat == expected1);" not in body or "assert (c_flat == expected2);" not in body:
        raise RuntimeError("Output correctness checks were lost")
    return body


def run_one(candidate: dict, body: str, sby: Path, run_dir: Path, solver: str, timeout: int) -> dict:
    fingerprint = candidate["candidate_fingerprint"]
    destination = run_dir / fingerprint
    destination.mkdir(parents=True, exist_ok=False)
    rtl_primitives, rtl_architecture = map(Path, candidate["rtl_files"][:2])
    source_text = rtl_primitives.read_text()
    endmodule = source_text.rfind("endmodule")
    if endmodule < 0:
        raise ValueError("Generated primitive bundle has no register-bank module terminator")
    formal_text = source_text[:endmodule] + bmc.ADDRESS_ASSERTIONS + source_text[endmodule:]
    (destination / "primitives.v").write_text(formal_text)
    shutil.copy2(rtl_architecture, destination / "architecture.v")
    (destination / "reset_harness.sv").write_text(body)
    config = f"""[options]
mode bmc
depth 100
timeout {timeout}
multiclock on

[engines]
smtbmc {solver}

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
            capture_output=True, text=True, timeout=timeout + 60,
        )
        stdout, stderr, return_code = completed.stdout, completed.stderr, completed.returncode
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return_code = None
    (destination / "stdout.log").write_text(stdout)
    (destination / "stderr.log").write_text(stderr)
    status_path = destination / "proof" / "status"
    sby_status = status_path.read_text().strip() if status_path.is_file() else "MISSING"
    logfile = destination / "proof" / "logfile.txt"
    if return_code == 0 and sby_status.startswith("PASS"):
        status = "pass"
    elif sby_status.startswith("TIMEOUT") or return_code is None:
        status = "timeout"
    else:
        status = "fail"
    receipt = {
        "candidate_fingerprint": fingerprint,
        "run_id": run_dir.name,
        "compiler_variant": candidate["compiler_variant"],
        "mode": "bounded model checking",
        "engine": f"smtbmc {solver}",
        "depth_global_clock_steps": 100,
        "output_ready_model": "two symbolic two-bit stall lengths, one per completed post-reset output; each ranges from zero through three cycles, covering all meaningful bounded-fair ready patterns",
        "reset_model": "fixed synchronous reset at formal cycles 0 and 5; second reset flushes the first accepted transaction",
        "input_model": "three symbolic 32-bit A/B operand pairs; first is reset-aborted, next two must complete in order",
        "assertions": [
            "input valid/payload remains stable under input backpressure",
            "output valid/result remains stable under output backpressure",
            "exact 9-cycle output-valid latency after each post-reset acceptance",
            "two ordered signed INT8 N=2 wrap32 results, checked when output-valid first rises",
            "exactly three accepted transactions including the reset-aborted one and two completed outputs by cycle 45",
            "register-bank read addresses remain in range and writes use in-range addresses",
        ],
        "status": status,
        "sby_status": sby_status,
        "sby_return_code": return_code,
        "rtl_sha256": candidate["rtl_sha256"],
        "architecture_sha256": sha(destination / "architecture.v"),
        "source_primitives_sha256": sha(rtl_primitives),
        "formal_primitives_sha256": sha(destination / "primitives.v"),
        "formal_only_assertions_removed_restore_source": formal_text.replace(bmc.ADDRESS_ASSERTIONS, "", 1) == source_text,
        "harness_sha256": sha(destination / "reset_harness.sv"),
        "config_sha256": sha(destination / "proof.sby"),
        "sby_log_sha256": sha(logfile) if logfile.is_file() else None,
        "strict_structural_check": candidate["strict_structural_check"],
        "claim_limit": "Bounded proof through 100 global clock steps for the fixed reset sequence and every pair of output stall lengths in [0,3]. It does not establish unbounded correctness or arbitrary reset behavior.",
        "receipt_dir": str(destination),
    }
    (destination / "result.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", choices=("all", *FINGERPRINTS), default="all")
    parser.add_argument("--solver", choices=("boolector", "bitwuzla", "cvc5", "z3"), default="bitwuzla")
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()
    if args.timeout < 1:
        parser.error("--timeout must be positive")
    previous = json.loads((bmc.FOLLOWUP / "summary.json").read_text())
    candidates = previous["candidates"] if args.candidate == "all" else [
        row for row in previous["candidates"] if row["candidate_fingerprint"] == args.candidate
    ]
    run_id = f"stall-length-{time.time_ns()}"
    run_dir = PHASE1 / "stall-length-formal" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    body = stall_length_harness()
    sby = Path(bmc.discover_toolchain()["root"]) / "bin" / "sby"
    records = []
    for candidate in candidates:
        record = run_one(candidate, body, sby, run_dir, args.solver, args.timeout)
        records.append(record)
        print(json.dumps({"candidate": record["candidate_fingerprint"],
                          "status": record["status"], "sby_status": record["sby_status"]},
                         sort_keys=True), flush=True)
    passed = bool(records) and all(record["status"] == "pass" for record in records)
    summary = {
        "protocol": "monolith-v1-exhaustive-output-stall-length-three-transaction-reset-stress-bmc-v1",
        "compiler_variant": previous["compiler_variant"],
        "run_id": run_id,
        "solver": args.solver,
        "status": "pass" if passed else "incomplete",
        "proof_count": len(records),
        "passed_count": sum(record["status"] == "pass" for record in records),
        "output_ready_model": "all two-output stall-length pairs in [0,3] represented by four symbolic bits",
        "reset_model": "fixed synchronous reset at cycles 0 and 5; first operation is flushed, then two transactions complete",
        "claim_limit": "Bounded to 100 global clock steps for the fixed reset sequence and all selected output stall lengths; does not prove arbitrary reset schedules or unbounded behavior.",
        "candidates": records,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": summary["status"], "proof_count": len(records),
                      "passed_count": summary["passed_count"], "summary": str(run_dir / "summary.json")},
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
