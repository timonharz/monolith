#!/usr/bin/env python3
"""Exercise the unedited Anthony source's final map against the MAC oracle."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time

from run_source_pilot import ROOT, RUN, TOOL_ROOT, ref, save
from run_mapped_sim import CELLS


BASE = RUN / "original-source-closure-v1"
MAPS = [BASE / "electrical-repair-v1/mapped-electrically-repaired.v",
        RUN / "candidates/bgordeev/electrical-repair-v1/mapped-electrically-repaired.v"]


def main() -> None:
    out = BASE / "mapped-sim-v1"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite simulation {out}")
    proof_paths = [BASE / "mapped-repair-equivalence-v1/result.json",
                   BASE / "source-to-final-map-v1/result.json",
                   RUN / "candidates/bgordeev/mapped-repair-equivalence-v1/result.json",
                   RUN / "candidates/bgordeev/source-to-final-map-v1/result.json"]
    for path in proof_paths:
        if json.loads(path.read_text())["status"] != "pass":
            raise ValueError(f"Mapping proof missing: {path}")
    files = [CELLS, *MAPS, RUN / "behavior_tb.sv"]
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    out.mkdir()
    obj = out / "obj_dir"
    command = [str(TOOL_ROOT / "verilator"), "--binary", "--timing", "-j", "4", "-Wno-fatal",
               "-Wno-TIMESCALEMOD", "-Wno-WIDTH", "-Wno-UNUSEDSIGNAL",
               "--top-module", "mac8_pair_tb", "--Mdir", str(obj), "-o", "sim.bin", *map(str, files)]
    env = os.environ.copy()
    env["PATH"] = str(ROOT / ".venv/bin") + os.pathsep + env.get("PATH", "")
    started = time.monotonic()
    comp = subprocess.run(command, cwd=out, env=env, capture_output=True, text=True, timeout=180)
    (out / "compile.log").write_text(comp.stdout + comp.stderr)
    sim = None
    if comp.returncode == 0:
        sim = subprocess.run([str(obj / "sim.bin")], cwd=out, capture_output=True, text=True, timeout=60)
    (out / "simulation.log").write_text((sim.stdout + sim.stderr) if sim else "compile failed\n")
    fields = dict(re.findall(r"(\w+)=(\d+)", sim.stdout.split("MAC8_RESULT", 1)[-1].split("\n", 1)[0])) if sim else {}
    metrics = {k: int(v) for k, v in fields.items()}
    passed = (sim is not None and sim.returncode == 0 and metrics.get("errors") == 0
              and metrics.get("anthony_accepted") == metrics.get("anthony_retired") == 128
              and metrics.get("bgordeev_accepted") == metrics.get("bgordeev_retired") == 128
              and metrics.get("pre_reset_accepts", 0) > 0 and metrics.get("reset_cycles") == 4
              and "Fatal" not in sim.stdout)
    receipt = {"schema_version": "monolith-original-anthony-final-map-finite-sim-v1",
               "status": "pass" if passed else "fail", "metrics": metrics,
               "scope": "Identical deterministic 8-bit stream and in-flight reset as source-sim-v2, with independent modulo-256 oracle; original unedited Anthony source mapped and electrically repaired, plus unchanged Bgordeev final map; finite simulation only.",
               "source_files": [ref(p) for p in files], "proofs": [ref(p) for p in proof_paths],
               "compile_command": command, "compile_returncode": comp.returncode,
               "simulation_returncode": sim.returncode if sim else None,
               "compile_log": ref(out / "compile.log"), "simulation_log": ref(out / "simulation.log"),
               "elapsed_seconds": round(time.monotonic() - started, 3)}
    save(out / "result.json", receipt)
    print(json.dumps({"status": receipt["status"], "metrics": metrics}, sort_keys=True))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
