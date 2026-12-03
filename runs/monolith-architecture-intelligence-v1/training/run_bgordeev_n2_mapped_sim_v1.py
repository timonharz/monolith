#!/usr/bin/env python3
"""Finite independent-oracle simulation of both final N=2 Nangate45 maps."""

from __future__ import annotations

import json
from pathlib import Path
import random
import re
import subprocess
import time

from run_bgordeev_n2_source_campaign_v1 import ROOT, TRACK, ref, sha, signed
from monolith.real_eda import discover_toolchain


BASE = TRACK / "source-expansion/bgordeev-int8-matmul-n2-source-pair-v1"
HARDWARE = BASE / "hardware-v1/result.json"
TB = BASE / "mapped_behavior_tb.sv"
CELLS = TRACK / "source-expansion/ibex-picorv32-mul-pair-v1/records/mapped-functional-simulation-v1/nangate45-cells.v"
OUT = BASE / "mapped-sim-v1"
LATENCY = {"sequential": 13, "systolic": 5}


def vectors() -> list[tuple[int, int, int]]:
    rng = random.Random(0x4D4F4E4F)
    cases = [([0x80, 0x7F, 0x00, 0xFF], [0x80, 0x01, 0x7F, 0xFF]),
             ([0, 0, 0, 0], [1, 2, 3, 4]),
             ([1, 2, 3, 4], [5, 6, 7, 8])]
    cases.extend(([rng.randrange(256) for _ in range(4)],
                  [rng.randrange(256) for _ in range(4)]) for _ in range(125))
    rows = []
    for a, b in cases:
        products = [sum(signed(a[i * 2 + k]) * signed(b[k * 2 + j]) for k in range(2))
                    for i in range(2) for j in range(2)]
        a_packed = sum(value << (8 * (3 - index)) for index, value in enumerate(a))
        b_packed = sum(value << (8 * (3 - index)) for index, value in enumerate(b))
        c_packed = sum((value & 0xFFFFFFFF) << (32 * index) for index, value in enumerate(products))
        rows.append((a_packed, b_packed, c_packed))
    return rows


def main() -> None:
    source = json.loads((BASE / "source-campaign.json").read_text())
    hardware = json.loads(HARDWARE.read_text())
    if source["status"] != "passed" or hardware["status"] != "timing_qualified_pending_proof":
        raise ValueError("Pinned N=2 source/hardware prerequisite is missing")
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite an existing mapped simulation: {OUT}")
    for path in (TB, CELLS):
        if not path.is_file():
            raise FileNotFoundError(path)
    OUT.mkdir()
    rows = vectors()
    results = {}
    tool = discover_toolchain()["tools"]
    for name in ("sequential", "systolic"):
        spec = hardware["variants"][name]
        final = ROOT / spec["final_mapped_netlist"]["path"]
        if sha(final) != spec["final_mapped_netlist"]["sha256"]:
            raise ValueError("Pinned final mapped netlist changed")
        work = OUT / name
        work.mkdir()
        for field, width in ((0, 8), (1, 8), (2, 32)):
            file = work / ("a.hex", "b.hex", "c.hex")[field]
            file.write_text("".join(f"{row[field]:0{width}x}\n" for row in rows))
        binary = work / "sim.vvp"
        command = [tool["iverilog"], "-g2012", "-s", "n2_mapped_tb",
                   f"-DDUT_TOP={spec['top']}", f"-DEXPECTED_LATENCY={LATENCY[name]}",
                   "-o", str(binary), str(CELLS), str(final), str(TB)]
        started = time.monotonic()
        build = subprocess.run(command, cwd=work, capture_output=True, text=True, timeout=180)
        (work / "compile.log").write_text(build.stdout + build.stderr)
        sim = None
        if build.returncode == 0:
            sim = subprocess.run([tool["vvp"], str(binary)], cwd=work,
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
    receipt = {"schema_version": "monolith-bgordeev-n2-final-map-finite-sim-v1",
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
