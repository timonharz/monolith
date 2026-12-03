#!/usr/bin/env python3
"""Finite independent-oracle simulation using Verilator on final N=2 maps."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time

from run_bgordeev_n2_source_campaign_v1 import ROOT, TRACK, ref, sha
from run_bgordeev_n2_mapped_sim_v1 import BASE, HARDWARE, TB, CELLS, LATENCY, vectors


OUT = BASE / "mapped-sim-v2"
VERILATOR = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite/bin/verilator"
SCHEMA_VERSION = "monolith-bgordeev-n2-final-map-finite-sim-v2"


def main() -> None:
    source = json.loads((BASE / "source-campaign.json").read_text())
    hardware = json.loads(HARDWARE.read_text())
    if source["status"] != "passed" or hardware["status"] != "timing_qualified_pending_proof":
        raise ValueError("Pinned N=2 source/hardware prerequisite is missing")
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite an existing mapped simulation: {OUT}")
    OUT.mkdir()
    cases = vectors()
    results = {}
    env = os.environ.copy()
    env["PATH"] = str(ROOT / ".venv/bin") + os.pathsep + env.get("PATH", "")
    for name in ("sequential", "systolic"):
        spec = hardware["variants"][name]
        final = ROOT / spec["final_mapped_netlist"]["path"]
        if sha(final) != spec["final_mapped_netlist"]["sha256"]:
            raise ValueError("Pinned final mapped netlist changed")
        work = OUT / name
        work.mkdir()
        for field, width in ((0, 8), (1, 8), (2, 32)):
            (work / ("a.hex", "b.hex", "c.hex")[field]).write_text(
                "".join(f"{row[field]:0{width}x}\n" for row in cases))
        obj = work / "obj_dir"
        command = [str(VERILATOR), "--binary", "--timing", "-j", "4", "-Wno-fatal",
                   "-Wno-TIMESCALEMOD", "--top-module", "n2_mapped_tb",
                   f"-DDUT_TOP={spec['top']}", f"-DEXPECTED_LATENCY={LATENCY[name]}",
                   "--Mdir", str(obj), "-o", "sim.bin", str(CELLS), str(final), str(TB)]
        started = time.monotonic()
        build = subprocess.run(command, cwd=work, env=env, capture_output=True,
                               text=True, timeout=180)
        (work / "compile.log").write_text(build.stdout + build.stderr)
        sim = None
        if build.returncode == 0:
            sim = subprocess.run([str(obj / "sim.bin")], cwd=work,
                                 capture_output=True, text=True, timeout=60)
        (work / "simulation.log").write_text((sim.stdout + sim.stderr) if sim else "compile failed\n")
        match = re.search(r"N2_MAPPED_RESULT completed=(\d+) errors=(\d+) reset_inflight=(\d+) latency=(\d+)",
                          sim.stdout if sim else "")
        metrics = {"completed": int(match.group(1)), "errors": int(match.group(2)),
                   "reset_inflight": int(match.group(3)), "latency_cycles": int(match.group(4))} if match else {}
        passed = (build.returncode == 0 and sim is not None and sim.returncode == 0
                  and metrics == {"completed": 128, "errors": 0,
                                  "reset_inflight": 1, "latency_cycles": LATENCY[name]})
        results[name] = {"status": "pass" if passed else "fail", "metrics": metrics,
                         "final_mapped_netlist": ref(final), "nangate_cells": ref(CELLS),
                         "testbench": ref(TB),
                         "vectors": {part: ref(work / f"{part}.hex") for part in ("a", "b", "c")},
                         "compile_command": command, "compile_return_code": build.returncode,
                         "simulation_return_code": sim.returncode if sim else None,
                         "compile_log": ref(work / "compile.log"),
                         "simulation_log": ref(work / "simulation.log"),
                         "elapsed_seconds": time.monotonic() - started}
        print(json.dumps({"variant": name, "status": results[name]["status"],
                          "metrics": metrics}), flush=True)
    receipt = {"schema_version": SCHEMA_VERSION,
               "status": "pass" if all(x["status"] == "pass" for x in results.values()) else "fail",
               "scope": "Each final Nangate45 map completes 128 deterministic signed-INT8 N=2 matrix products against a Python-generated independent INT32 oracle, with in-flight reset and post-load input scrambling; finite simulation only.",
               "source_campaign": ref(BASE / "source-campaign.json"),
               "hardware_receipt": ref(HARDWARE), "variants": results,
               "training_admission": False,
               "limitations": ["Finite mapped simulation does not establish unbounded source-to-map equivalence or source specification correctness."]}
    (OUT / "result.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    if receipt["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
