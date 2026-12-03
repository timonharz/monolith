#!/usr/bin/env python3
"""Measure isolated FIFO visibility and sustained one-per-cycle transfers."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
RUN = Path(__file__).resolve().parent
TREE = ROOT / "runs/monolith-architecture-intelligence-v1/source-expansion/upstream/cva6-v5.3.0"
OUT = RUN / "steady-benchmark-v1"
VERILATOR = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite/bin/verilator"
CELL_MODELS = ROOT / "runs/monolith-architecture-intelligence-v1/source-expansion/ibex-picorv32-mul-pair-v1/records/mapped-functional-simulation-v1/nangate45-cells.v"
TOPS = {"generic": "pulp_generic_fifo_32x8", "v3": "pulp_fifo_v3_32x8"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def art(path: Path) -> dict:
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)}


def run(mode: str, bench: Path) -> dict:
    out = OUT / mode
    out.mkdir()
    if mode == "source":
        source_files = [
            TREE / "vendor/pulp-platform/common_cells/src/deprecated/generic_fifo.sv",
            TREE / "vendor/pulp-platform/common_cells/src/fifo_v3.sv",
            RUN / "generic_wrapper.sv", RUN / "v3_wrapper.sv", bench,
        ]
        defines = ["-DPULP_FPGA_EMUL=1", "-DSYNTHESIS=1"]
    else:
        content = bench.read_text()
        for candidate, top in TOPS.items():
            content, count = re.subn(rf"\b{top}\s+{candidate}_dut\b",
                                     f"{top}_gate {candidate}_dut", content, count=1)
            assert count == 1
        mapped_bench = out / "mapped_bench.sv"
        mapped_bench.write_text(content)
        source_files = [CELL_MODELS,
                        RUN / "mapped-sim-v1/pulp_generic_fifo_32x8_gate.v",
                        RUN / "mapped-sim-v1/pulp_fifo_v3_32x8_gate.v",
                        mapped_bench]
        defines = []
    cmd = [str(VERILATOR), "--binary", "--timing", "-j", "4", "-Wno-fatal",
           "-Wno-TIMESCALEMOD", "-Wno-WIDTH", "-Wno-UNUSEDSIGNAL", *defines,
           "--top-module", "pulp_fifo_pair_tb", "--Mdir", str(out / "obj_dir"),
           "-o", "sim.bin", *(str(p) for p in source_files)]
    start = time.monotonic()
    try:
        compiled = subprocess.run(cmd, cwd=out, capture_output=True, text=True, timeout=180)
        compile_returncode = compiled.returncode
        (out / "compile.stdout.log").write_text(compiled.stdout)
        (out / "compile.stderr.log").write_text(compiled.stderr)
    except subprocess.TimeoutExpired as exc:
        compile_returncode = None
        (out / "compile.stdout.log").write_bytes(exc.stdout or b"")
        (out / "compile.stderr.log").write_bytes(exc.stderr or b"")
    sim_returncode = None
    sim_log = ""
    if compile_returncode == 0:
        try:
            sim = subprocess.run([str(out / "obj_dir/sim.bin")], cwd=out,
                                 capture_output=True, text=True, timeout=60)
            sim_returncode = sim.returncode
            sim_log = sim.stdout + sim.stderr
        except subprocess.TimeoutExpired as exc:
            sim_log = (exc.stdout or b"").decode(errors="replace") + (exc.stderr or b"").decode(errors="replace")
    (out / "simulation.log").write_text(sim_log)
    measure = re.search(r"MEASURE isolated_count=(\d+) mean_isolated_latency_cycles=(\d+) steady_transfers=(\d+) steady_ii_cycles=(\d+)", sim_log)
    passed = compile_returncode == 0 and sim_returncode == 0 and measure is not None and \
        tuple(map(int, measure.groups())) == (64, 1, 128, 1)
    return {"status": "pass" if passed else "fail_or_incomplete",
            "compile_returncode": compile_returncode, "simulation_returncode": sim_returncode,
            "elapsed_seconds": round(time.monotonic() - start, 3),
            "measurements": dict(zip(("isolated_count", "mean_isolated_latency_cycles", "steady_transfers", "steady_ii_cycles"),
                                     map(int, measure.groups()))) if measure else None,
            "source_files": [art(p) for p in source_files], "compile_command": cmd,
            "simulation_log": art(out / "simulation.log")}


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    for prereq in (RUN / "source-sim-v1/result.json", RUN / "mapped-sim-v1/result.json"):
        assert json.loads(prereq.read_text())["status"] == "pass"
    OUT.mkdir()
    original = (RUN / "behavior_tb.sv").read_text()
    anchor = "    if (full_observations == 0 || empty_observations == 0 ||"
    assert original.count(anchor) == 1
    extra = """    // Independent performance workload: isolated empty-queue writes and a
    // steady state with both a push and pop accepted on every clock edge.
    while (count > 0) step(0, 1, 0);
    for (int i = 0; i < 64; i++) begin
      step(1, 0, 32'hf00d_0000 + 32'(i));
      if (count != 1 || data_generic !== queue[head] || data_v3 !== queue[head])
        $fatal(1, "isolated push was not visible after one clock edge");
      step(0, 1, 0);
    end
    for (int i = 0; i < 4; i++) step(1, 0, 32'ha000_0000 + 32'(i));
    for (int i = 0; i < 128; i++) begin
      if (count != 4) $fatal(1, "steady FIFO occupancy drifted");
      step(1, 1, 32'hb000_0000 + 32'(i));
    end
    if (count != 4) $fatal(1, "steady FIFO occupancy changed");
    $display("MEASURE isolated_count=64 mean_isolated_latency_cycles=1 steady_transfers=128 steady_ii_cycles=1");
"""
    bench = OUT / "benchmark_tb.sv"
    bench.write_text(original.replace(anchor, extra + anchor))
    source = run("source", bench)
    mapped = run("mapped", bench) if source["status"] == "pass" else None
    result = {"protocol": "monolith-pulp-fifo-isolated-latency-steady-throughput-v1",
              "status": "pass" if mapped and mapped["status"] == "pass" else "fail_or_incomplete",
              "contract": "Isolated push into empty queue becomes valid after one edge; steady occupancy of four permits one accepted push and one ordered pop per edge. Same benchmark for both authentic RTL implementations and their Nangate45 mappings.",
              "scope": "64 isolated transfers and 128 consecutive simultaneous push/pop transfers, in addition to the prior 2,064-cycle mixed workload. Finite simulation; not proof of every transaction trace.",
              "source_bench": art(RUN / "behavior_tb.sv"), "benchmark_bench": art(bench),
              "source": source, "mapped": mapped,
              "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/pulp-fifo-pair-v1/run_steady_benchmark.py"}
    (OUT / "result.json").write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "source": source["status"],
                      "mapped": mapped["status"] if mapped else None}, sort_keys=True))


if __name__ == "__main__":
    main()
