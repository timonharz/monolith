#!/usr/bin/env python3
"""Run and preserve one finite same-contract Ibex/PicoRV32 transaction test."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path


CAMPAIGN = Path(__file__).resolve().parent
ROOT = CAMPAIGN.parents[3]
IBEX = ROOT / "runs/monolith-real-1/sources/ibex"
PICO = ROOT / "runs/monolith-real-1/sources/picorv32/picorv32.v"
PICO_SHELL = ROOT / "runs/monolith-architecture-intelligence-v1/source-expansion/alexdsp-picorv32-mul-pair-v1/candidate/picorv32/mul32_stream.sv"
IBEX_SHELL = CAMPAIGN / "candidate/ibex/mul32_stream.sv"
VERILATOR = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite/bin/verilator"


def artifact(path: Path) -> dict[str, str]:
    return {
        "path": str(path.relative_to(ROOT)),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", default="v1", choices=[f"v{i}" for i in range(1, 10)])
    args = parser.parse_args()
    out = CAMPAIGN / "records" / f"functional-simulation-{args.attempt}"
    testbench = out / "functional_tb.sv"
    result_path = out / "result.json"
    if not testbench.is_file():
        raise SystemExit(f"Missing pinned testbench: {testbench}")
    if result_path.exists():
        raise SystemExit("Refusing to overwrite an existing simulation receipt")
    sources = [
        IBEX / "rtl/ibex_pkg.sv",
        IBEX / "rtl/ibex_cheriot_pkg.sv",
        IBEX / "rtl/ibex_multdiv_slow.sv",
        PICO,
        IBEX_SHELL,
        PICO_SHELL,
        testbench,
    ]
    cmd = [
        str(VERILATOR), "--binary", "--timing", "--top-module", "tb",
        "-DSYNTHESIS=1", "-Wno-fatal", "-Wno-TIMESCALEMOD",
        "-Wno-WIDTH", "-Wno-UNUSEDSIGNAL",
        f"-I{IBEX / 'vendor/lowrisc_ip/ip/prim/rtl'}",
        "--Mdir", str(out / "obj_dir"), "-o", "simulation.bin",
        *(str(path) for path in sources),
    ]
    start = time.monotonic()
    compile_result = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, timeout=180)
    compile_elapsed = round(time.monotonic() - start, 3)
    (out / "compile.stdout.log").write_text(compile_result.stdout)
    (out / "compile.stderr.log").write_text(compile_result.stderr)
    simulation_result = None
    simulation_elapsed = None
    if compile_result.returncode == 0:
        start = time.monotonic()
        simulation_result = subprocess.run(
            [str(out / "obj_dir/simulation.bin")], cwd=ROOT,
            text=True, capture_output=True, timeout=120,
        )
        simulation_elapsed = round(time.monotonic() - start, 3)
        (out / "simulation.stdout.log").write_text(simulation_result.stdout)
        (out / "simulation.stderr.log").write_text(simulation_result.stderr)
    output = simulation_result.stdout if simulation_result else ""
    match = re.search(r"^FUNCTIONAL_RESULT (.+)$", output, re.MULTILINE)
    metrics = None
    if match:
        metrics = {key: int(value) for key, value in re.findall(r"(\w+)=(-?\d+)", match.group(1))}
    status = (
        "passed" if simulation_result and simulation_result.returncode == 0 and metrics
        and metrics.get("ibex_accepted") == 256 and metrics.get("ibex_responses") == 256
        and metrics.get("pico_accepted") == 256 and metrics.get("pico_responses") == 256
        and metrics.get("ibex_errors") == 0 and metrics.get("pico_errors") == 0
        else "failed"
    )
    result = {
        "schema_version": "monolith-finite-transaction-verification-v1",
        "campaign_id": "ibex-picorv32-mul-pair-v1",
        "status": status,
        "scope": "256 ordered U32 multiply-low requests per candidate, independent 64-bit multiplication oracle, reset abort/flush, request/response order, latency and initiation interval; finite simulation only",
        "command": cmd,
        "sources": [artifact(path) for path in sources],
        "verilator": str(VERILATOR),
        "compile_return_code": compile_result.returncode,
        "compile_elapsed_seconds": compile_elapsed,
        "compile_stdout": artifact(out / "compile.stdout.log"),
        "compile_stderr": artifact(out / "compile.stderr.log"),
        "simulation_return_code": simulation_result.returncode if simulation_result else None,
        "simulation_elapsed_seconds": simulation_elapsed,
        "simulation_stdout": artifact(out / "simulation.stdout.log") if simulation_result else None,
        "simulation_stderr": artifact(out / "simulation.stderr.log") if simulation_result else None,
        "metrics": metrics,
    }
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": status, "compile_return_code": compile_result.returncode,
                      "simulation_return_code": result["simulation_return_code"], "metrics": metrics,
                      "compile_stderr_tail": compile_result.stderr[-800:],
                      "simulation_stdout_tail": output[-800:]}))


if __name__ == "__main__":
    main()
