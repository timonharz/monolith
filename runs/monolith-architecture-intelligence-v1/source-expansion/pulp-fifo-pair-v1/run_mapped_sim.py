#!/usr/bin/env python3
"""Replay the FIFO oracle workload on both legal Nangate45 mappings."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
RUN = Path(__file__).resolve().parent
OUT = RUN / "mapped-sim-v1"
CELL_MODELS = ROOT / "runs/monolith-architecture-intelligence-v1/source-expansion/ibex-picorv32-mul-pair-v1/records/mapped-functional-simulation-v1/nangate45-cells.v"
VERILATOR = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite/bin/verilator"
TOPS = {"generic": "pulp_generic_fifo_32x8", "v3": "pulp_fifo_v3_32x8"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def art(path: Path) -> dict:
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)}


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"Refusing to overwrite {OUT}")
    source_sim = json.loads((RUN / "source-sim-v1/result.json").read_text())
    if source_sim["status"] != "pass":
        raise ValueError("Pinned source oracle run did not pass")
    OUT.mkdir(parents=True)
    netlist_refs = {}
    renamed_paths = []
    bench = (RUN / "behavior_tb.sv").read_text()
    for candidate, top in TOPS.items():
        base = RUN / "candidates" / candidate
        synth_path = base / "synthesis/result.json"
        timing_path = base / "timing-original/result.json"
        synth = json.loads(synth_path.read_text())
        timing = json.loads(timing_path.read_text())
        if synth["status"] != "complete" or timing["measurement_status"] != "measured":
            raise ValueError(f"Candidate {candidate} is not mapped and timing-qualified")
        mapped = Path(synth["mapped_verilog"])
        if not mapped.is_absolute():
            mapped = ROOT / mapped
        content, count = re.subn(rf"\bmodule\s+{top}\s*\(", f"module {top}_gate(", mapped.read_text(), count=1)
        assert count == 1
        renamed = OUT / f"{top}_gate.v"
        renamed.write_text(content)
        renamed_paths.append(renamed)
        bench, count = re.subn(rf"\b{top}\s+{candidate}_dut\b", f"{top}_gate {candidate}_dut", bench, count=1)
        assert count == 1
        netlist_refs[candidate] = {"mapped": art(mapped), "synthesis": art(synth_path),
                                   "timing": art(timing_path), "area_library_units": synth["metrics"]["cell_area_library_units"],
                                   "operating_period_ns": timing["metrics"]["operating_period_ns"]}
    mapped_bench = OUT / "mapped_behavior_tb.sv"
    mapped_bench.write_text(bench)
    cmd = [str(VERILATOR), "--binary", "--timing", "-j", "4", "-Wno-fatal",
           "-Wno-TIMESCALEMOD", "-Wno-WIDTH", "-Wno-UNUSEDSIGNAL",
           "--top-module", "pulp_fifo_pair_tb", "--Mdir", str(OUT / "obj_dir"),
           "-o", "sim.bin", str(CELL_MODELS), *(str(p) for p in renamed_paths), str(mapped_bench)]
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
    receipt = {"protocol": "monolith-pulp-fifo-final-mapped-oracle-v1",
               "status": "pass" if compile_returncode == 0 and sim_returncode == 0 and "PASS FIFO:" in output else "fail_or_incomplete",
               "compile_returncode": compile_returncode, "simulation_returncode": sim_returncode,
               "elapsed_seconds": round(time.monotonic() - started, 3),
               "scope": "Same 2,064-cycle independent queue oracle used for source RTL, now on both original Nangate45 mapped netlists, including three reset events. Finite simulation only.",
               "source_bench": art(RUN / "behavior_tb.sv"), "mapped_bench": art(mapped_bench),
               "cell_models": art(CELL_MODELS), "netlists": netlist_refs,
               "compile_command": cmd,
               "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/pulp-fifo-pair-v1/run_mapped_sim.py"}
    (OUT / "result.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    print(json.dumps({k: receipt[k] for k in ("status", "elapsed_seconds", "compile_returncode", "simulation_returncode")}, sort_keys=True))


if __name__ == "__main__":
    main()
