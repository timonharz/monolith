#!/usr/bin/env python3
"""Provenance-gated FIFO source simulation against an independent queue oracle."""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
RUN = Path(__file__).resolve().parent
TREE = ROOT / "runs/monolith-architecture-intelligence-v1/source-expansion/upstream/cva6-v5.3.0"
MANIFEST = ROOT / "runs/monolith-architecture-intelligence-v1/source-expansion/cva6-v5.3.0-source-manifest.json"
VERILATOR = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite/bin/verilator"
SOURCES = [
    TREE / "vendor/pulp-platform/common_cells/src/deprecated/generic_fifo.sv",
    TREE / "vendor/pulp-platform/common_cells/src/fifo_v3.sv",
]
WRAPPERS = [RUN / "generic_wrapper.sv", RUN / "v3_wrapper.sv"]
BENCH = RUN / "behavior_tb.sv"
OUT = RUN / "source-sim-v1"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def artifact(path: Path) -> dict:
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)}


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"Refusing to overwrite {OUT}")
    manifest = json.loads(MANIFEST.read_text())
    assert manifest["commit"] == "2ef1c1b1fca419354920c5487293bc605294904e"
    entries = {row["path"]: row for row in manifest["tree_entries"]}
    for path in SOURCES:
        row = entries[path.relative_to(TREE).as_posix()]
        assert row["content_status"] == "present" and row["sha256"] == sha(path)
        assert "Solderpad Hardware" in path.read_text()[:250]
    OUT.mkdir(parents=True)
    cmd = [str(VERILATOR), "--binary", "--timing", "-j", "4", "-Wno-fatal",
           "-Wno-TIMESCALEMOD", "-Wno-WIDTH", "-Wno-UNUSEDSIGNAL",
           "-DPULP_FPGA_EMUL=1", "-DSYNTHESIS=1", "--top-module", "pulp_fifo_pair_tb",
           "--Mdir", str(OUT / "obj_dir"), "-o", "sim.bin",
           *(str(p) for p in [*SOURCES, *WRAPPERS, BENCH])]
    started = time.monotonic()
    try:
        compile_result = subprocess.run(cmd, cwd=OUT, capture_output=True, text=True, timeout=180)
        compile_status = compile_result.returncode
        (OUT / "compile.stdout.log").write_text(compile_result.stdout)
        (OUT / "compile.stderr.log").write_text(compile_result.stderr)
    except subprocess.TimeoutExpired as exc:
        compile_status = None
        (OUT / "compile.stdout.log").write_bytes(exc.stdout or b"")
        (OUT / "compile.stderr.log").write_bytes(exc.stderr or b"")
    sim_status = None
    output = ""
    if compile_status == 0:
        try:
            sim = subprocess.run([str(OUT / "obj_dir/sim.bin")], cwd=OUT,
                                 capture_output=True, text=True, timeout=60)
            sim_status = sim.returncode
            output = sim.stdout + sim.stderr
        except subprocess.TimeoutExpired as exc:
            output = (exc.stdout or b"").decode(errors="replace") + (exc.stderr or b"").decode(errors="replace")
    (OUT / "simulation.log").write_text(output)
    passed = compile_status == 0 and sim_status == 0 and "PASS FIFO:" in output
    receipt = {
        "protocol": "monolith-pulp-independent-fifo-source-oracle-v1",
        "status": "pass" if passed else "fail_or_incomplete",
        "compile_returncode": compile_status,
        "simulation_returncode": sim_status,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "contract": "32-bit, eight-entry, non-fall-through single-clock FIFO; push only when ready, pop only when valid; both may occur together; asynchronous active-low reset clears occupancy and storage; flush disabled; test mode disabled.",
        "scope": "Finite 2,064-cycle source simulation against an independent queue model, including full, empty, simultaneous push/pop, and three asynchronous reset events.",
        "upstream_repository": manifest["repository"],
        "upstream_commit": manifest["commit"],
        "source_license_spdx": "SHL-0.51",
        "source_files": [artifact(p) for p in SOURCES],
        "wrappers": [artifact(p) for p in WRAPPERS],
        "bench": artifact(BENCH),
        "source_manifest": artifact(MANIFEST),
        "compile_command": cmd,
        "simulation_command": [str(OUT / "obj_dir/sim.bin")],
        "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/pulp-fifo-pair-v1/run_source_sim.py",
    }
    (OUT / "result.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    print(json.dumps({k: receipt[k] for k in ("status", "elapsed_seconds", "compile_returncode", "simulation_returncode")}, sort_keys=True))


if __name__ == "__main__":
    main()
