"""Exhaustively enumerate bounded output-ready stall lengths for v1 candidates.

Each completed post-reset output can stall for 0, 1, 2, or 3 cycles. The
Cartesian product contains 16 deterministic handshaking traces per candidate.
Each trace receives a separate immutable SymbiYosys receipt.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "monolith"))
import run_v1_phase1_multitransaction_formal as bmc  # noqa: E402
import run_v1_phase1_stall_length_formal as stall  # noqa: E402

PHASE1 = ROOT / "runs/monolith-architecture-intelligence-v1/phase1-verification-timing-2026-11-19"
FINGERPRINTS = stall.FINGERPRINTS


def fixed_stall_harness(first: int, second: int) -> str:
    if first not in range(4) or second not in range(4):
        raise ValueError("stall lengths must be in [0,3]")
    body = stall.stall_length_harness()
    declarations = """(* anyconst *) reg [1:0] formal_stalls_for_output_1;
(* anyconst *) reg [1:0] formal_stalls_for_output_2;"""
    fixed = f"""localparam [1:0] formal_stalls_for_output_1 = 2'd{first};
localparam [1:0] formal_stalls_for_output_2 = 2'd{second};"""
    body = body.replace(declarations, fixed, 1)
    if "(* anyconst *) reg [1:0] formal_stalls_for_output_" in body:
        raise RuntimeError("Stall-length constants were not substituted")
    return body


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", choices=("all", *FINGERPRINTS), default="all")
    parser.add_argument("--case", default="all",
                        help="all or a comma-separated pair such as 2,3")
    parser.add_argument("--solver", choices=("boolector", "bitwuzla", "cvc5", "z3"), default="boolector")
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()
    if args.timeout < 1:
        parser.error("--timeout must be positive")
    if args.case == "all":
        cases = list(itertools.product(range(4), repeat=2))
    else:
        try:
            first, second = (int(x) for x in args.case.split(","))
            if first not in range(4) or second not in range(4):
                raise ValueError
            cases = [(first, second)]
        except ValueError:
            parser.error("--case must be all or two comma-separated integers in [0,3]")

    previous = json.loads((bmc.FOLLOWUP / "summary.json").read_text())
    candidates = previous["candidates"] if args.candidate == "all" else [
        row for row in previous["candidates"] if row["candidate_fingerprint"] == args.candidate
    ]
    run_id = f"stall-sweep-{time.time_ns()}"
    run_dir = PHASE1 / "stall-sweep-formal" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    sby = Path(bmc.discover_toolchain()["root"]) / "bin" / "sby"
    results = []
    for first, second in cases:
        case_dir = run_dir / f"output-stall-lengths-{first}-{second}"
        case_dir.mkdir(parents=True, exist_ok=False)
        body = fixed_stall_harness(first, second)
        for candidate in candidates:
            result = stall.run_one(candidate, body, sby, case_dir, args.solver, args.timeout)
            result["stall_length_output_1"] = first
            result["stall_length_output_2"] = second
            # Re-write this case receipt with the explicit enumerated parameters.
            Path(result["receipt_dir"], "result.json").write_text(
                json.dumps(result, indent=2, sort_keys=True) + "\n"
            )
            results.append(result)
            print(json.dumps({
                "candidate": result["candidate_fingerprint"],
                "stall_lengths": [first, second],
                "status": result["status"],
                "sby_status": result["sby_status"],
            }, sort_keys=True), flush=True)

    passed = bool(results) and all(row["status"] == "pass" for row in results)
    summary = {
        "protocol": "monolith-v1-exhaustive-output-stall-pair-three-transaction-reset-stress-bmc-v1",
        "compiler_variant": previous["compiler_variant"],
        "run_id": run_id,
        "solver": args.solver,
        "enumerated_stall_pairs": [list(case) for case in cases],
        "status": "pass" if passed else "incomplete",
        "proof_count": len(results),
        "passed_count": sum(row["status"] == "pass" for row in results),
        "reset_model": "fixed synchronous reset at cycles 0 and 5; first operation is flushed, then two transactions complete",
        "claim_limit": "Bounded to 100 global clock steps and the fixed reset sequence. Exhaustively covers every pair of contiguous 0-to-3-cycle output stalls for the two completed outputs; does not prove arbitrary reset schedules or unbounded behavior.",
        "candidates": results,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": summary["status"], "proof_count": len(results),
                      "passed_count": summary["passed_count"], "summary": str(run_dir / "summary.json")},
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
