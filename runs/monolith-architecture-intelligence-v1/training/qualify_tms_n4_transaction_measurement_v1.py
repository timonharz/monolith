#!/usr/bin/env python3
"""Measure reset, latency, safe repeated-transaction interval, and arithmetic for TMS N=4."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
TRACK = ROOT / "runs/monolith-architecture-intelligence-v1"
SOURCE = ROOT / "runs/monolith-v0.3/sources/audit-tms"
TB = TRACK / "source-expansion/tms-bgordeev-cross-pair-v1/tb_tms_n4_transactions.sv"
RTL = [SOURCE / p for p in (
    "rtl/topSystolicArray.sv", "rtl/systolicArray.sv", "rtl/pe.sv")]
OUT = TRACK / "source-expansion/tms-bgordeev-cross-pair-v1/qualification-ii-sweep-v1"
sys.path.insert(0, str(ROOT))
from monolith.real_eda import discover_toolchain  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n")


def run_interval(verilator: str, version: str, ii: int) -> dict:
    run_dir = OUT / f"ii-{ii}"
    if run_dir.exists():
        raise FileExistsError(f"Refusing to overwrite prior interval run: {run_dir}")
    obj = run_dir / "obj_dir"
    obj.mkdir(parents=True)
    binary = obj / "Vtb_tms_n4_transactions"
    command = [verilator, "--binary", "--timing", "-Wno-fatal",
               "--top-module", "tb_tms_n4_transactions", "-GN=4", "-GTXNS=8",
               f"-GII_CYCLES={ii}", "--Mdir", str(obj), *map(str, RTL), str(TB)]
    started = time.perf_counter()
    build = subprocess.run(command, cwd=run_dir, text=True, capture_output=True, timeout=300)
    (run_dir / "verilator.stdout").write_text(build.stdout)
    (run_dir / "verilator.stderr").write_text(build.stderr)
    sim = None
    if build.returncode == 0:
        sim = subprocess.run([str(binary)], cwd=run_dir, text=True,
                             capture_output=True, timeout=60)
        (run_dir / "simulation.stdout").write_text(sim.stdout)
        (run_dir / "simulation.stderr").write_text(sim.stderr)
    stdout = sim.stdout if sim else ""
    outputs = [tuple(map(int, x)) for x in re.findall(
        r"OUTPUT tx=(\d+) start=(\d+) cycle=(\d+) latency=(\d+)", stdout)]
    intervals = [int(x) for x in re.findall(r"INTERVAL tx=\d+ cycles=(\d+)", stdout)]
    passed = bool(sim and sim.returncode == 0 and len(outputs) == 8 and "PASS N=4" in stdout)
    result = {
        "schema_version": "tms-n4-transaction-interval-run-v1",
        "interval_cycles": ii,
        "status": "passed" if passed else "failed",
        "transactions_requested": 8,
        "transactions_verified": len(outputs),
        "latency_cycles": [r[3] for r in outputs],
        "input_intervals_cycles": intervals,
        "build_return_code": build.returncode,
        "simulation_return_code": sim.returncode if sim else None,
        "verilator_version": version,
        "command": command,
        "elapsed_seconds": time.perf_counter() - started,
        "testbench": str(TB.relative_to(ROOT)),
        "testbench_sha256": sha(TB),
        "rtl_sources": [{"path": str(p.relative_to(ROOT)), "sha256": sha(p)} for p in RTL],
        "functional_domain": "N=4 matrix multiplication; every 8-bit input element is restricted to 0..127, where the unsigned TMS and signed Bgordeev contracts agree.",
        "reset_protocol": "TMS active-high asynchronous reset asserted for three falling edges, then deasserted before inputs.",
        "interpretation": "Finite simulation only. A passing interval is a verified safe schedule for these vectors. An interval that fails does not establish the mathematical minimum initiation interval for every possible driving phase.",
    }
    write_json(run_dir / "result.json", result)
    return result


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite previous qualification: {OUT}")
    OUT.mkdir(parents=True)
    tools = discover_toolchain()["tools"]
    verilator = tools.get("verilator")
    if not verilator:
        raise RuntimeError("Pinned Verilator is unavailable")
    version = subprocess.run([verilator, "--version"], check=True, text=True,
                             capture_output=True, timeout=15).stdout.strip()
    results = [run_interval(verilator, version, ii) for ii in (11, 12, 13)]
    summary = {
        "schema_version": "tms-bgordeev-n4-cross-source-transaction-qualification-v1",
        "status": "passed" if [r["status"] for r in results] == ["failed", "passed", "passed"] else "review_required",
        "source_pair_candidates": ["tms_systolic_array__topSystolicArray__N4", "bgordeev_int8_matmul__matmul_controller__N4"],
        "contract": "4x4 multiplication of 8-bit values in 0..127 with 32-bit output accumulation; signedness agrees on this restricted input domain.",
        "interval_results": [{"ii_cycles": r["interval_cycles"], "status": r["status"], "verified_transactions": r["transactions_verified"], "latency_cycles": r["latency_cycles"]} for r in results],
        "accepted_safe_interval_cycles": 12 if results[1]["status"] == "passed" else None,
        "minimum_tested_passing_interval_cycles": min((r["interval_cycles"] for r in results if r["status"] == "passed"), default=None),
        "limitations": [
            "The 11-cycle schedule is intentionally retained as a failing interval attempt; one failed schedule does not by itself prove a global minimum II.",
            "TMS has no input-ready signal; the interval is a source-tested valid-input schedule, not a ready/valid handshake guarantee.",
            "This cross-source contract is restricted to nonnegative 7-bit operands so TMS unsigned and Bgordeev signed 8-bit arithmetic coincide.",
            "Finite simulation does not replace unbounded formal specification proof.",
        ],
        "tool": {"verilator": version},
        "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/qualify_tms_n4_transaction_measurement_v1.py",
    }
    write_json(OUT / "summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
