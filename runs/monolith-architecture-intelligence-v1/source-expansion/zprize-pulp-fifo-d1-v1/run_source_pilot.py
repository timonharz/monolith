#!/usr/bin/env python3
"""Check a pinned cross-family depth-one FIFO contract before PPA work."""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
RUN = Path(__file__).resolve().parent
ZROOT = ROOT / "runs/monolith-public-allocation-corpus-v2"
PROOT = ROOT / "runs/monolith-architecture-intelligence-v1/source-expansion"
ZTREE = ZROOT / "upstream-metadata/zprize/tree.json"
PMANIFEST = PROOT / "cva6-v5.3.0-source-manifest.json"
VERILATOR = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite/bin/verilator"
ZSOURCES = [ZROOT / "sources/zprize/rtl/components/fifo.sv",
            ZROOT / "sources/zprize/rtl/components/fifo_ctrl.sv",
            ZROOT / "sources/zprize/rtl/components/fifo_core.sv"]
PSOURCE = PROOT / "upstream/cva6-v5.3.0/vendor/pulp-platform/common_cells/src/fifo_v3.sv"
FILES = [*ZSOURCES, PSOURCE, RUN / "zprize_wrapper.sv", RUN / "pulp_wrapper.sv", RUN / "source_tb.sv"]
OUT = RUN / "source-pilot-v1"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def blob(path: Path) -> str:
    b = path.read_bytes()
    return hashlib.sha1(b"blob " + str(len(b)).encode() + b"\0" + b).hexdigest()


def ref(path: Path) -> dict:
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)}


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    ztree = json.loads(ZTREE.read_text())
    pmanifest = json.loads(PMANIFEST.read_text())
    zentries = {row["path"]: row for row in ztree["tree"]}
    pentries = {row["path"]: row for row in pmanifest["tree_entries"]}
    for path in ZSOURCES:
        name = path.relative_to(ZROOT / "sources/zprize").as_posix()
        assert blob(path) == zentries[name]["sha"]
        assert "SPDX-License-Identifier: Apache-2.0 OR MIT" in path.read_text()[:250]
    pname = PSOURCE.relative_to(PROOT / "upstream/cva6-v5.3.0").as_posix()
    assert sha(PSOURCE) == pentries[pname]["sha256"]
    OUT.mkdir()
    cmd = [str(VERILATOR), "--binary", "--timing", "-j", "4", "-Wno-fatal",
           "-Wno-TIMESCALEMOD", "-Wno-WIDTH", "-Wno-UNUSEDSIGNAL", "-DSYNTHESIS=1",
           "--top-module", "zprize_pulp_fifo_d1_tb", "--Mdir", str(OUT / "obj_dir"),
           "-o", "sim.bin", *(str(p) for p in FILES)]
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
    receipt = {"protocol": "monolith-zprize-pulp-fifo-d1-source-contract-pilot-v1",
               "status": "pass" if passed else "fail_or_incomplete",
               "compile_returncode": compile_returncode, "simulation_returncode": sim_returncode,
               "elapsed_seconds": round(time.monotonic() - started, 3),
               "contract": "32-bit, one-entry ordered ready/valid FIFO with asynchronous active-low reset. The two sources may assert ready in different cycles but must preserve exactly the accepted ordered stream and capacity one.",
               "claim_limit": "Finite source simulation only; no mapped outcome or same-spec dataset admission.",
               "zprize_tree": ref(ZTREE), "zprize_tree_sha": ztree["sha"],
               "pulp_tree": ref(PMANIFEST), "pulp_commit": pmanifest["commit"],
               "source_files": [ref(p) for p in FILES], "compile_command": cmd,
               "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/zprize-pulp-fifo-d1-v1/run_source_pilot.py"}
    (OUT / "result.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    print(json.dumps({k: receipt[k] for k in ("status", "elapsed_seconds", "compile_returncode", "simulation_returncode")}, sort_keys=True))


if __name__ == "__main__":
    main()
