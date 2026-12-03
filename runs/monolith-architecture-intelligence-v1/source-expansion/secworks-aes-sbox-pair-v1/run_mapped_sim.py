#!/usr/bin/env python3
"""Exercise all AES byte values through both source and final mapped S-boxes."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import time

from run_source_proof import ROOT, RUN, TOOL_ROOT, check_sources, ref, save


CELLS = ROOT / "runs/monolith-architecture-intelligence-v1/source-expansion/ibex-picorv32-mul-pair-v1/records/mapped-functional-simulation-v1/nangate45-cells.v"
OUT = RUN / "mapped-sim-v1"


def rename_map(source: Path, destination: Path, name: str) -> None:
    body = source.read_text()
    changed, count = re.subn(r"(?m)^(\s*module\s+)aes_sbox(?=\s*[\(#])",
                             r"\g<1>" + name, body, count=1)
    if count != 1:
        raise ValueError(f"Expected exactly one mapped top: {source}")
    destination.write_text(changed)


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite mapped simulation: {OUT}")
    check_sources()
    for name in ("rom", "cmt"):
        base = RUN / "candidates" / name
        for stage in ("source-to-final-map-v1", "strict-timing-original-v1"):
            data = json.loads((base / stage / "result.json").read_text())
            if data["status"] not in ("pass", "measured"):
                raise ValueError(f"Proof or timing missing: {name} {stage}")
    OUT.mkdir()
    maps = {}
    for name in ("rom", "cmt"):
        source = RUN / "candidates" / name / "synthesis/mapped.v"
        target = OUT / f"aes_sbox_map_{name}.v"
        rename_map(source, target, f"aes_sbox_map_{name}")
        maps[name] = {"original": ref(source), "simulation_copy": ref(target)}
    table = RUN / "source-proof-v1/oracle-table.hex"
    (OUT / "oracle-table.hex").write_bytes(table.read_bytes())
    files = [CELLS, RUN / "source-proof-v1/aes_sbox_rom.v",
             RUN / "source-proof-v1/aes_sbox_cmt.v",
             OUT / "aes_sbox_map_rom.v", OUT / "aes_sbox_map_cmt.v",
             RUN / "mapped_behavior_tb.sv"]
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    obj = OUT / "obj_dir"
    cmd = [str(TOOL_ROOT / "verilator"), "--binary", "--timing", "-j", "4", "-Wno-fatal",
           "-Wno-TIMESCALEMOD", "-Wno-WIDTH", "-Wno-UNUSEDSIGNAL",
           "--top-module", "aes_sbox_pair_tb", "--Mdir", str(obj), "-o", "sim.bin", *map(str, files)]
    env = os.environ.copy()
    env["PATH"] = str(ROOT / ".venv/bin") + os.pathsep + env.get("PATH", "")
    started = time.monotonic()
    comp = subprocess.run(cmd, cwd=OUT, env=env, capture_output=True, text=True, timeout=180)
    (OUT / "compile.log").write_text(comp.stdout + comp.stderr)
    sim = None
    if comp.returncode == 0:
        sim = subprocess.run([str(obj / "sim.bin")], cwd=OUT, capture_output=True, text=True, timeout=60)
    (OUT / "simulation.log").write_text((sim.stdout + sim.stderr) if sim else "compile failed\n")
    fields = dict(re.findall(r"(\w+)=(\w+)", sim.stdout.split("AES_SBOX_RESULT", 1)[-1].split("\n", 1)[0])) if sim else {}
    passed = (sim is not None and sim.returncode == 0 and fields.get("patterns") == "256"
              and fields.get("lane_values") == "256" and fields.get("errors") == "0"
              and all(fields.get(key) == "pass" for key in
                      ("source_rom", "source_cmt", "mapped_rom", "mapped_cmt")))
    receipt = {"schema_version": "monolith-secworks-aes-sbox-source-and-final-map-simulation-v1",
               "status": "pass" if passed else "fail", "metrics": fields,
               "scope": "Independent AES GF inverse/affine oracle; 256 patterns with each of four lanes traversing all 256 byte values; source and Nangate45 mapped netlists tested. This is finite simulation, paired with arbitrary-32-bit formal proofs.",
               "mapping_copies": maps, "oracle_table": ref(table),
               "source_files": [ref(path) for path in files],
               "compile_command": cmd, "compile_returncode": comp.returncode,
               "simulation_returncode": sim.returncode if sim else None,
               "compile_log": ref(OUT / "compile.log"),
               "simulation_log": ref(OUT / "simulation.log"),
               "elapsed_seconds": round(time.monotonic() - started, 3)}
    save(OUT / "result.json", receipt)
    print(json.dumps({"status": receipt["status"], "metrics": fields}, sort_keys=True))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
