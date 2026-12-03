#!/usr/bin/env python3
"""Run the same independent popcount oracle against final Nangate45 maps."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
RUN = Path(__file__).resolve().parent
TOOL_ROOT = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite"
CELLS = ROOT / "runs/monolith-architecture-intelligence-v1/source-expansion/ibex-picorv32-mul-pair-v1/records/mapped-functional-simulation-v1/nangate45-cells.v"
MAPS = [RUN / "candidates/pulp/repair-v1/mapped-hold-repaired.v",
        RUN / "candidates/ibex/repair-v1/mapped-hold-repaired.v"]


def ref(path: Path) -> dict:
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main() -> None:
    out = RUN / "mapped-sim-v1"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    for path in [CELLS, *MAPS, RUN / "behavior_tb.sv"]:
        if not path.is_file():
            raise FileNotFoundError(path)
    out.mkdir()
    obj = out / "obj_dir"
    files = [CELLS, *MAPS, RUN / "behavior_tb.sv"]
    command = [str(TOOL_ROOT / "bin/verilator"), "--binary", "--timing", "-j", "4", "-Wno-fatal",
               "-Wno-TIMESCALEMOD", "-Wno-WIDTH", "-Wno-UNUSEDSIGNAL",
               "--top-module", "popcount_pair_tb", "--Mdir", str(obj), "-o", "sim.bin"]
    command += [str(path) for path in files]
    env = os.environ.copy()
    env["PATH"] = str(ROOT / ".venv/bin") + os.pathsep + env.get("PATH", "")
    started = time.monotonic()
    compile = subprocess.run(command, cwd=out, env=env, capture_output=True, text=True, timeout=180)
    (out / "compile.log").write_text(compile.stdout + compile.stderr)
    sim = None
    if compile.returncode == 0:
        sim = subprocess.run([str(obj / "sim.bin")], cwd=out, capture_output=True, text=True, timeout=60)
    (out / "simulation.log").write_text((sim.stdout + sim.stderr) if sim else "compile failed\n")
    match = re.search(r"POPCOUNT_RESULT cycles=(\d+) accepted=(\d+) back_to_back=(\d+) resets=(\d+) errors=(\d+) latency_cycles=1 ii_cycles=1",
                      sim.stdout if sim else "")
    passed = sim is not None and sim.returncode == 0 and match is not None and int(match.group(5)) == 0
    result = {"protocol": "monolith-pulp-ibex-cpop-final-map-finite-sim-v1",
              "status": "pass" if passed else "fail", "compile_returncode": compile.returncode,
              "simulation_returncode": sim.returncode if sim else None,
              "metrics": ({"cycles": int(match.group(1)), "accepted": int(match.group(2)),
                           "back_to_back": int(match.group(3)), "resets": int(match.group(4)),
                           "errors": int(match.group(5)), "latency_cycles": 1,
                           "initiation_interval_cycles": 1} if match else None),
              "scope": "Exact same directed, reset and 1024-LFSR stream as the original-source pilot; final repaired Nangate45 maps; finite oracle check.",
              "source_files": [ref(p) for p in files], "compile_log": ref(out / "compile.log"),
              "simulation_log": ref(out / "simulation.log"), "compile_command": command,
              "elapsed_seconds": time.monotonic() - started}
    path = out / "result.json"
    path.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": result["status"], "metrics": result["metrics"]}, sort_keys=True))


if __name__ == "__main__":
    main()
