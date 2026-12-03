#!/usr/bin/env python3
"""Finite oracle check of the final Nangate45 mapped Ibex multiplier shell."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

from run_hardware import CAMPAIGN, LIBERTY, ROOT, artifact


OUT = CAMPAIGN / "records/mapped-functional-simulation-v1"
MAPPED = CAMPAIGN / "records/ibex/synthesis/mapped.v"
PICO = ROOT / "runs/monolith-real-1/sources/picorv32/picorv32.v"
PICO_SHELL = ROOT / "runs/monolith-architecture-intelligence-v1/source-expansion/alexdsp-picorv32-mul-pair-v1/candidate/picorv32/mul32_stream.sv"
TB_SOURCE = CAMPAIGN / "records/functional-simulation-v1/functional_tb.sv"
SOURCE_RECEIPT = CAMPAIGN / "records/functional-simulation-v1/result.json"
YOSYS = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite/bin/yosys"
VERILATOR = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite/bin/verilator"


def metrics(stdout: str) -> dict[str, int] | None:
    match = re.search(r"^FUNCTIONAL_RESULT (.+)$", stdout, re.MULTILINE)
    return {key: int(value) for key, value in re.findall(r"(\w+)=(-?\d+)", match.group(1))} if match else None


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite an existing mapped simulation: {OUT}")
    OUT.mkdir(parents=True)
    source_result = json.loads(SOURCE_RECEIPT.read_text())
    if source_result.get("status") != "passed":
        raise ValueError("Source RTL functional simulation has not passed")
    cell_models = OUT / "nangate45-cells.v"
    cell_script = OUT / "generate-cells.ys"
    cell_script.write_text(
        f"read_liberty -ignore_miss_func \"{LIBERTY}\"\n"
        f"write_verilog -noattr \"{cell_models}\"\n"
    )
    started = time.monotonic()
    cell_run = subprocess.run([str(YOSYS), "-s", str(cell_script)], cwd=ROOT,
                              text=True, capture_output=True, timeout=120)
    (OUT / "cells.stdout.log").write_text(cell_run.stdout)
    (OUT / "cells.stderr.log").write_text(cell_run.stderr)
    if cell_run.returncode != 0 or not cell_models.is_file():
        raise RuntimeError("Nangate45 simulation cell model generation failed")
    cells_elapsed = round(time.monotonic() - started, 3)
    tb = OUT / "functional_tb.sv"
    tb.write_bytes(TB_SOURCE.read_bytes())
    sources = [cell_models, MAPPED, PICO, PICO_SHELL, tb]
    command = [
        str(VERILATOR), "--binary", "--timing", "--top-module", "tb",
        "-Wno-fatal", "-Wno-TIMESCALEMOD", "-Wno-WIDTH", "-Wno-UNUSEDSIGNAL",
        "--Mdir", str(OUT / "obj_dir"), "-o", "simulation.bin",
        *(str(path) for path in sources),
    ]
    started = time.monotonic()
    compile_run = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, timeout=180)
    (OUT / "compile.stdout.log").write_text(compile_run.stdout)
    (OUT / "compile.stderr.log").write_text(compile_run.stderr)
    compile_elapsed = round(time.monotonic() - started, 3)
    simulation_run = None
    sim_elapsed = None
    if compile_run.returncode == 0:
        started = time.monotonic()
        simulation_run = subprocess.run([str(OUT / "obj_dir/simulation.bin")], cwd=ROOT,
                                        text=True, capture_output=True, timeout=120)
        sim_elapsed = round(time.monotonic() - started, 3)
        (OUT / "simulation.stdout.log").write_text(simulation_run.stdout)
        (OUT / "simulation.stderr.log").write_text(simulation_run.stderr)
    observed = metrics(simulation_run.stdout) if simulation_run else None
    expected = source_result.get("metrics")
    status = (
        "passed" if simulation_run and simulation_run.returncode == 0
        and observed is not None and observed == expected else "failed"
    )
    result = {
        "schema_version": "monolith-mapped-finite-transaction-verification-v1",
        "status": status,
        "scope": "The final Nangate45 mapped Ibex shell and authentic PicoRV32 shell receive 256 ordered U32 multiply-low requests. Their outputs are checked against the 64-bit multiplication oracle; acceptance, response, latency, II and reset-flush metrics must exactly match the source RTL simulation. Finite simulation only.",
        "cell_generation_command": [str(YOSYS), "-s", str(cell_script)],
        "cell_generation_return_code": cell_run.returncode,
        "cell_generation_elapsed_seconds": cells_elapsed,
        "compile_command": command,
        "compile_return_code": compile_run.returncode,
        "compile_elapsed_seconds": compile_elapsed,
        "simulation_return_code": simulation_run.returncode if simulation_run else None,
        "simulation_elapsed_seconds": sim_elapsed,
        "expected_metrics": expected,
        "observed_metrics": observed,
        "source_simulation": artifact(SOURCE_RECEIPT),
        "mapped_verilog": artifact(MAPPED),
        "liberty": artifact(LIBERTY),
        "cell_model_script": artifact(cell_script),
        "cell_models": artifact(cell_models),
        "sources": [artifact(path) for path in sources],
        "compile_stdout": artifact(OUT / "compile.stdout.log"),
        "compile_stderr": artifact(OUT / "compile.stderr.log"),
        "simulation_stdout": artifact(OUT / "simulation.stdout.log") if simulation_run else None,
        "simulation_stderr": artifact(OUT / "simulation.stderr.log") if simulation_run else None,
    }
    (OUT / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": status, "cell_generation_return_code": cell_run.returncode,
                      "compile_return_code": compile_run.returncode,
                      "simulation_return_code": result["simulation_return_code"],
                      "observed_metrics": observed,
                      "compile_stderr_tail": compile_run.stderr[-1000:],
                      "simulation_stdout_tail": simulation_run.stdout[-700:] if simulation_run else ""}))


if __name__ == "__main__":
    main()
