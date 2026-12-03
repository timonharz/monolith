#!/usr/bin/env python3
"""Exercise both original and final mapped FF register files on one workload."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time

from run_hardware import FILES, INCLUDE, ROOT, RUN, TOPS


VERILATOR = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite/bin/verilator"
CELL_MODELS = ROOT / "runs/monolith-architecture-intelligence-v1/source-expansion/ibex-picorv32-mul-pair-v1/records/mapped-functional-simulation-v1/nangate45-cells.v"
OUT = RUN / "mapped-workload-v1"


def ref(path: Path) -> dict[str, str]:
    return {"path": path.relative_to(ROOT).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def run(command: list[str], cwd: Path, timeout: int) -> tuple[int | None, str, float]:
    started = time.monotonic()
    proc = subprocess.Popen(command, cwd=cwd, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, start_new_session=True)
    try:
        output, _ = proc.communicate(timeout=timeout)
        return proc.returncode, output, round(time.monotonic() - started, 3)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            output, _ = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            output, _ = proc.communicate()
        return None, output, round(time.monotonic() - started, 3)


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    for name in TOPS:
        base = RUN / "candidates" / name
        if json.loads((base / "source-map-miter-v1/result.json").read_text())["status"] != "pass":
            raise ValueError(f"Source-to-map proof has not passed: {name}")
        if json.loads((base / "source-map-mutant-v1/result.json").read_text())["status"] != "expected_counterexample":
            raise ValueError(f"Mutation control has not failed as expected: {name}")
    OUT.mkdir(parents=True)
    copied = {}
    for name, top in TOPS.items():
        mapped = RUN / "candidates" / name / "synthesis/mapped.v"
        transformed, count = re.subn(rf"\bmodule\s+{top}\s*\(",
                                     f"module {top}_gate(", mapped.read_text(), count=1)
        if count != 1:
            raise ValueError(f"Expected exactly one mapped top: {mapped}")
        path = OUT / f"{name}_gate.v"
        path.write_text(transformed)
        copied[name] = {"original": ref(mapped), "simulation_rename": ref(path)}
    bench = RUN / "workload_tb.sv"
    command = [str(VERILATOR), "--binary", "--timing", "-j", "4", "-Wno-fatal",
               "-Wno-TIMESCALEMOD", "-Wno-WIDTH", "-Wno-UNUSEDSIGNAL",
               "-DSYNTHESIS=1", *[f"-I{inc}" for inc in INCLUDE],
               "--top-module", "rf_workload_tb", "--Mdir", str(OUT / "obj_dir"),
               "-o", "sim.bin", str(CELL_MODELS),
               *[str(p) for p in FILES],
               *[str(OUT / f"{name}_gate.v") for name in TOPS], str(bench)]
    compile_rc, compile_log, compile_seconds = run(command, OUT, 300)
    (OUT / "compile.log").write_text(compile_log)
    sim_command = [str(OUT / "obj_dir/sim.bin")]
    sim_rc, sim_log, sim_seconds = (None, "", 0.0)
    if compile_rc == 0:
        sim_rc, sim_log, sim_seconds = run(sim_command, OUT, 120)
    (OUT / "simulation.log").write_text(sim_log)
    expected = ("PASS register-file workload: 1024 cycles, 2047 read checks, "
                "1021 writes, 1018 consecutive write pairs, 3 resets")
    passed = compile_rc == 0 and sim_rc == 0 and expected in sim_log
    result = {
        "schema_version": "monolith-cva6-ibex-register-file-mapped-workload-v1",
        "status": "pass" if passed else "fail_or_incomplete",
        "compile_return_code": compile_rc,
        "simulation_return_code": sim_rc,
        "compile_seconds": compile_seconds,
        "simulation_seconds": sim_seconds,
        "workload": "1024 deterministic clock cycles; every active cycle accepts a write; two asynchronous read ports checked before and after each edge; x0 writes, 3 resets, and consecutive writes are covered against an independent 32-word model.",
        "clocked_write_accepts": 1021 if passed else None,
        "consecutive_write_pairs": 1018 if passed else None,
        "read_check_events": 2047 if passed else None,
        "write_acceptance_initiation_interval_cycles": 1 if passed else None,
        "write_to_sampled_read_latency_edges": 1 if passed else None,
        "asynchronous_read_latency_cycles": 0 if passed else None,
        "claim_limit": "Functional transaction workload only; the 1-edge latency labels a write accepted at an edge and checked at that sampling edge. Asynchronous reads themselves require no additional clock edge. This does not measure routed throughput or power.",
        "bench": ref(bench),
        "cell_models": ref(CELL_MODELS),
        "sources": [ref(p) for p in FILES],
        "mapped_nets": copied,
        "compile_command": command,
        "simulation_command": sim_command,
        "compile_log": ref(OUT / "compile.log"),
        "simulation_log": ref(OUT / "simulation.log"),
        "reproduction_command": f"./.venv/bin/python {Path(__file__).relative_to(ROOT)}",
    }
    (OUT / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: result[key] for key in ("status", "compile_return_code", "simulation_return_code", "compile_seconds", "simulation_seconds")}, sort_keys=True))
    if not passed:
        print(sim_log[-1500:] or compile_log[-1500:])


if __name__ == "__main__":
    main()
