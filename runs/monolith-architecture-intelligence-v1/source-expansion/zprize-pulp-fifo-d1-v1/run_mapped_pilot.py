#!/usr/bin/env python3
"""Replay the cross-family ordered-stream test on exact mapped netlists."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

from run_hardware import DESIGNS, ROOT, RUN


OUT = RUN / "mapped-pilot-v1"
VERILATOR = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite/bin/verilator"
CELL_MODELS = ROOT / "runs/monolith-architecture-intelligence-v1/source-expansion/ibex-picorv32-mul-pair-v1/records/mapped-functional-simulation-v1/nangate45-cells.v"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ref(path: Path) -> dict:
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)}


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    if json.loads((RUN / "source-pilot-v1/result.json").read_text())["status"] != "pass":
        raise ValueError("Source pilot did not pass")
    OUT.mkdir()
    bench = (RUN / "source_tb.sv").read_text()
    netlists = []
    refs = {}
    for candidate, spec in DESIGNS.items():
        top = spec["top"]
        base = RUN / "candidates" / candidate
        synth_path = base / "synthesis/result.json"
        timing_path = base / "timing/result.json"
        synth = json.loads(synth_path.read_text())
        timing = json.loads(timing_path.read_text())
        assert synth["status"] == "complete" and timing["measurement_status"] == "measured"
        mapped = Path(synth["mapped_verilog"])
        if not mapped.is_absolute():
            mapped = ROOT / mapped
        renamed, count = re.subn(rf"\bmodule\s+{top}\s*\(", f"module {top}_gate(", mapped.read_text(), count=1)
        assert count == 1
        target = OUT / f"{top}_gate.v"
        target.write_text(renamed)
        netlists.append(target)
        instance = "z" if candidate == "zprize" else "p"
        bench, count = re.subn(rf"\b{top}\s+{instance}\s*\(", f"{top}_gate {instance} (", bench, count=1)
        assert count == 1
        refs[candidate] = {"mapped": ref(mapped), "synthesis": ref(synth_path), "timing": ref(timing_path)}
    mapped_bench = OUT / "mapped_tb.sv"
    mapped_bench.write_text(bench)
    cmd = [str(VERILATOR), "--binary", "--timing", "-j", "4", "-Wno-fatal",
           "-Wno-TIMESCALEMOD", "-Wno-WIDTH", "-Wno-UNUSEDSIGNAL",
           "--top-module", "zprize_pulp_fifo_d1_tb", "--Mdir", str(OUT / "obj_dir"),
           "-o", "sim.bin", str(CELL_MODELS), *(str(p) for p in netlists), str(mapped_bench)]
    started = time.monotonic()
    try:
        proc = subprocess.run(cmd, cwd=OUT, capture_output=True, text=True, timeout=180)
        compile_returncode = proc.returncode
        (OUT / "compile.stdout.log").write_text(proc.stdout)
        (OUT / "compile.stderr.log").write_text(proc.stderr)
    except subprocess.TimeoutExpired as exc:
        compile_returncode = None
        (OUT / "compile.stdout.log").write_bytes(exc.stdout or b"")
        (OUT / "compile.stderr.log").write_bytes(exc.stderr or b"")
    sim_returncode = None
    output = ""
    if compile_returncode == 0:
        try:
            sim = subprocess.run([str(OUT / "obj_dir/sim.bin")], cwd=OUT,
                                 capture_output=True, text=True, timeout=60)
            sim_returncode = sim.returncode
            output = sim.stdout + sim.stderr
        except subprocess.TimeoutExpired as exc:
            output = (exc.stdout or b"").decode(errors="replace") + (exc.stderr or b"").decode(errors="replace")
    (OUT / "simulation.log").write_text(output)
    passed = compile_returncode == 0 and sim_returncode == 0 and \
        "PASS cross-family FIFO source:" in output and \
        "accepted_z=256 retired_z=256 accepted_p=256 retired_p=256" in output
    receipt = {"protocol": "monolith-zprize-pulp-fifo-d1-mapped-stream-pilot-v1",
               "status": "pass" if passed else "fail_or_incomplete",
               "compile_returncode": compile_returncode, "simulation_returncode": sim_returncode,
               "elapsed_seconds": round(time.monotonic() - started, 3),
               "scope": "Same ordered 256-item source stream test per candidate, now on exact original Nangate45 mapped netlists; reset and full-pop behavior checked. Finite simulation only.",
               "source_bench": ref(RUN / "source_tb.sv"), "mapped_bench": ref(mapped_bench),
               "netlists": refs, "cell_models": ref(CELL_MODELS), "compile_command": cmd,
               "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/zprize-pulp-fifo-d1-v1/run_mapped_pilot.py"}
    (OUT / "result.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    print(json.dumps({k: receipt[k] for k in ("status", "elapsed_seconds", "compile_returncode", "simulation_returncode")}, sort_keys=True))


if __name__ == "__main__":
    main()
