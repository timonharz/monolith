#!/usr/bin/env python3
"""Measure source and mapped one-entry FIFO latency and steady II."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

from run_hardware import DESIGNS, ROOT, RUN


OUT = RUN / "benchmark-v1"
VERILATOR = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite/bin/verilator"
CELL_MODELS = ROOT / "runs/monolith-architecture-intelligence-v1/source-expansion/ibex-picorv32-mul-pair-v1/records/mapped-functional-simulation-v1/nangate45-cells.v"
PATTERN = re.compile(r"MEASURE isolated_count=(\d+) isolated_latency_z=(\d+) isolated_latency_p=(\d+) stream_count=(\d+) ii_z=(\d+) ii_p=(\d+) accepted_z=(\d+) retired_z=(\d+) accepted_p=(\d+) retired_p=(\d+) cycles=(\d+)")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ref(path: Path) -> dict:
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)}


def run(mode: str) -> dict:
    out = OUT / mode
    out.mkdir()
    bench = RUN / "benchmark_tb.sv"
    if mode == "source":
        sources = list(dict.fromkeys([*(str(p) for p in DESIGNS["zprize"]["sources"]),
                                     *(str(p) for p in DESIGNS["pulp"]["sources"]), str(bench)]))
        source_paths = [Path(p) for p in sources]
        defines = ["-DSYNTHESIS=1"]
    else:
        body = bench.read_text()
        for candidate, instance in (("zprize", "z"), ("pulp", "p")):
            top = DESIGNS[candidate]["top"]
            body, count = re.subn(rf"\b{top}\s+{instance}\s*\(", f"{top}_gate {instance} (", body, count=1)
            assert count == 1
        mapped_bench = out / "mapped_benchmark_tb.sv"
        mapped_bench.write_text(body)
        source_paths = [CELL_MODELS,
                        RUN / "mapped-pilot-v1/zprize_fifo_32x1_gate.v",
                        RUN / "mapped-pilot-v1/pulp_fifo_v3_32x1_gate.v", mapped_bench]
        defines = []
    cmd = [str(VERILATOR), "--binary", "--timing", "-j", "4", "-Wno-fatal",
           "-Wno-TIMESCALEMOD", "-Wno-WIDTH", "-Wno-UNUSEDSIGNAL", *defines,
           "--top-module", "zprize_pulp_fifo_d1_benchmark_tb", "--Mdir", str(out / "obj_dir"),
           "-o", "sim.bin", *(str(p) for p in source_paths)]
    start = time.monotonic()
    try:
        compiled = subprocess.run(cmd, cwd=out, capture_output=True, text=True, timeout=180)
        rc_compile = compiled.returncode
        (out / "compile.stdout.log").write_text(compiled.stdout)
        (out / "compile.stderr.log").write_text(compiled.stderr)
    except subprocess.TimeoutExpired as exc:
        rc_compile = None
        (out / "compile.stdout.log").write_bytes(exc.stdout or b"")
        (out / "compile.stderr.log").write_bytes(exc.stderr or b"")
    rc_sim = None
    log = ""
    if rc_compile == 0:
        try:
            sim = subprocess.run([str(out / "obj_dir/sim.bin")], cwd=out,
                                 capture_output=True, text=True, timeout=60)
            rc_sim = sim.returncode
            log = sim.stdout + sim.stderr
        except subprocess.TimeoutExpired as exc:
            log = (exc.stdout or b"").decode(errors="replace") + (exc.stderr or b"").decode(errors="replace")
    (out / "simulation.log").write_text(log)
    match = PATTERN.search(log)
    vals = tuple(map(int, match.groups())) if match else None
    passed = rc_compile == 0 and rc_sim == 0 and vals is not None and vals[:6] == (64, 1, 1, 256, 1, 2) and vals[6:10] == (256, 256, 256, 256)
    return {"status": "pass" if passed else "fail_or_incomplete", "compile_returncode": rc_compile,
            "simulation_returncode": rc_sim, "elapsed_seconds": round(time.monotonic() - start, 3),
            "measurement_tuple": vals, "source_files": [ref(p) for p in source_paths],
            "compile_command": cmd, "simulation_log": ref(out / "simulation.log")}


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    for prereq in (RUN / "source-pilot-v1/result.json", RUN / "mapped-pilot-v1/result.json"):
        assert json.loads(prereq.read_text())["status"] == "pass"
    OUT.mkdir()
    source = run("source")
    mapped = run("mapped") if source["status"] == "pass" else None
    result = {"protocol": "monolith-zprize-pulp-fifo-d1-latency-throughput-benchmark-v1",
              "status": "pass" if mapped and mapped["status"] == "pass" and
                        source["measurement_tuple"] == mapped["measurement_tuple"] else "fail_or_incomplete",
              "scope": "64 isolated push/pop trials and 256 ordered continuous-stream transfers per candidate, run identically on authentic sources and their exact mapped netlists. Finite workload only.",
              "source": source, "mapped": mapped,
              "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/zprize-pulp-fifo-d1-v1/run_benchmark.py"}
    (OUT / "result.json").write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "source": source["status"],
                      "mapped": mapped["status"] if mapped else None}, sort_keys=True))


if __name__ == "__main__":
    main()
