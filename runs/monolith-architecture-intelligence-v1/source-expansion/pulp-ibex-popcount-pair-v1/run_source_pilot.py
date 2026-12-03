#!/usr/bin/env python3
"""Pin, prove and simulate authentic PULP/Ibex 32-bit population counters."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
RUN = Path(__file__).resolve().parent
TOOL_ROOT = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite"
PULP_ROOT = ROOT / "runs/monolith-architecture-intelligence-v1/source-expansion/upstream/cva6-v5.3.0"
PULP = PULP_ROOT / "vendor/pulp-platform/common_cells/src/popcount.sv"
PULP_TREE = ROOT / "runs/monolith-architecture-intelligence-v1/source-expansion/cva6-v5.3.0-source-manifest.json"
IBEX_ROOT = ROOT / "runs/monolith-real-1/sources/ibex"
IBEX_TREE = ROOT / "runs/monolith-real-1/sources/ibex-upstream-tree.json"
IBEX = [IBEX_ROOT / "rtl/ibex_pkg.sv", IBEX_ROOT / "rtl/ibex_cheriot_pkg.sv",
        IBEX_ROOT / "rtl/ibex_alu.sv"]
INCLUDE = [IBEX_ROOT / "vendor/lowrisc_ip/ip/prim/rtl",
           IBEX_ROOT / "vendor/lowrisc_ip/dv/sv/dv_utils"]
WRAPPERS = [RUN / "pulp_wrapper.sv", RUN / "ibex_wrapper.sv"]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def blob(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def ref(path: Path) -> dict:
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)}


def save(path: Path, value: dict) -> None:
    body = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if path.exists() and path.read_text() != body:
        raise FileExistsError(f"Refusing changed receipt: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(body)


def pin_sources() -> dict:
    ibex_tree = json.loads(IBEX_TREE.read_text())
    pulp_tree = json.loads(PULP_TREE.read_text())
    if ibex_tree["sha"] != "f4515520c0045bb8ef1e72d46ed82499a6ac5f18":
        raise ValueError("Pinned Ibex revision changed")
    if pulp_tree["commit"] != "2ef1c1b1fca419354920c5487293bc605294904e":
        raise ValueError("Pinned CVA6/PULP revision changed")
    ibex_entries = {item["path"]: item for item in ibex_tree["tree"]}
    pulp_entries = {item["path"]: item for item in pulp_tree["tree_entries"]}
    for path in IBEX:
        if blob(path) != ibex_entries[path.relative_to(IBEX_ROOT).as_posix()]["sha"]:
            raise ValueError(f"Ibex source blob changed: {path}")
    if sha(PULP) != pulp_entries[PULP.relative_to(PULP_ROOT).as_posix()]["sha256"]:
        raise ValueError("PULP popcount source hash changed")
    if "SPDX-License-Identifier: Apache-2.0" not in IBEX[-1].read_text()[:250]:
        raise ValueError("Ibex ALU license header changed")
    if "Solderpad Hardware" not in PULP.read_text()[:250]:
        raise ValueError("PULP popcount SHL-0.51 header changed")
    manifest = {
        "protocol": "monolith-authentic-pulp-ibex-popcount-source-pins-v1",
        "families": {
            "pulp_common_cells_in_cva6": {"commit": pulp_tree["commit"], "license_spdx": "SHL-0.51",
                                          "sources": [ref(PULP)], "upstream_tree": ref(PULP_TREE)},
            "ibex": {"commit": ibex_tree["sha"], "license_spdx": "Apache-2.0",
                     "sources": [ref(p) for p in IBEX], "upstream_tree": ref(IBEX_TREE)},
        },
        "wrappers": [ref(p) for p in WRAPPERS],
        "formal_harness": ref(RUN / "formal_pair.sv"), "simulation_tb": ref(RUN / "behavior_tb.sv"),
    }
    save(RUN / "source-manifest.json", manifest)
    return manifest


def run_formal() -> dict:
    out = RUN / "formal-pair-v1"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite proof attempt: {out}")
    out.mkdir()
    files = [PULP, *IBEX, RUN / "formal_pair.sv"]
    read = ["read_slang", "-top", "popcount_pair_formal", "-D", "SYNTHESIS=1"]
    for path in INCLUDE:
        read += ["-I", str(path)]
    read += [str(path) for path in files]
    script = out / "proof.ys"
    script.write_text(" ".join(read) + "\nhierarchy -check -top popcount_pair_formal\n"
                      "prep -top popcount_pair_formal -flatten\n"
                      "sat -verify -prove mismatch 0 -show-inputs -show-outputs\nstat\n")
    cmd = [str(TOOL_ROOT / "bin/yosys"), "-Q", "-T", "-s", str(script)]
    started = time.monotonic()
    try:
        proc = subprocess.run(cmd, cwd=out, capture_output=True, text=True, timeout=240)
        code, stdout, stderr = proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        code = None
        stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
    log = out / "yosys.log"
    log.write_text(stdout + stderr)
    passed = code == 0 and "SUCCESS" in stdout
    result = {"protocol": "monolith-pulp-ibex-cpop-exhaustive-source-sat-v1",
              "status": "pass" if passed else "timeout" if code is None else "fail",
              "scope": "All 2^32 input bit patterns; exact original PULP popcount WIDTH=32 versus Ibex ALU RV32BFull/ALU_CPOP full 32-bit result; unconstrained combinational SAT.",
              "source_files": [ref(p) for p in files], "script": ref(script), "log": ref(log),
              "command": cmd, "returncode": code, "elapsed_seconds": time.monotonic() - started}
    save(out / "result.json", result)
    return result


def run_simulation() -> dict:
    out = RUN / "source-sim-v1"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite source simulation: {out}")
    out.mkdir()
    obj = out / "obj_dir"
    files = [PULP, *IBEX, *WRAPPERS, RUN / "behavior_tb.sv"]
    cmd = [str(TOOL_ROOT / "bin/verilator"), "--binary", "--timing", "-j", "4", "-Wno-fatal",
           "-Wno-TIMESCALEMOD", "-Wno-WIDTH", "-DSYNTHESIS=1",
           "--top-module", "popcount_pair_tb", "--Mdir", str(obj), "-o", "sim.bin"]
    for path in INCLUDE:
        cmd += [f"-I{path}"]
    cmd += [str(path) for path in files]
    env = os.environ.copy()
    env["PATH"] = str(ROOT / ".venv/bin") + os.pathsep + env.get("PATH", "")
    started = time.monotonic()
    compile = subprocess.run(cmd, cwd=out, env=env, capture_output=True, text=True, timeout=180)
    (out / "compile.log").write_text(compile.stdout + compile.stderr)
    sim = None
    if compile.returncode == 0:
        sim = subprocess.run([str(obj / "sim.bin")], cwd=out, capture_output=True, text=True, timeout=60)
    (out / "simulation.log").write_text((sim.stdout + sim.stderr) if sim else "compile failed\n")
    match = re.search(r"POPCOUNT_RESULT cycles=(\d+) accepted=(\d+) back_to_back=(\d+) resets=(\d+) errors=(\d+) latency_cycles=1 ii_cycles=1",
                      sim.stdout if sim else "")
    passed = sim is not None and sim.returncode == 0 and match is not None and int(match.group(5)) == 0
    result = {"protocol": "monolith-pulp-ibex-cpop-source-finite-sim-v1",
              "status": "pass" if passed else "fail", "compile_returncode": compile.returncode,
              "simulation_returncode": sim.returncode if sim else None,
              "metrics": ({"cycles": int(match.group(1)), "accepted": int(match.group(2)),
                           "back_to_back": int(match.group(3)), "resets": int(match.group(4)),
                           "errors": int(match.group(5)), "latency_cycles": 1,
                           "initiation_interval_cycles": 1} if match else None),
              "scope": "Directed zero/ones/one-hot patterns and 1024 deterministic LFSR inputs; reset, bubbles and consecutive valid cycles; independent RTL loop-count oracle.",
              "source_files": [ref(p) for p in files], "compile_log": ref(out / "compile.log"),
              "simulation_log": ref(out / "simulation.log"), "compile_command": cmd,
              "elapsed_seconds": time.monotonic() - started}
    save(out / "result.json", result)
    return result


if __name__ == "__main__":
    pin_sources()
    proof = run_formal()
    print(json.dumps({"formal_status": proof["status"], "formal_seconds": proof["elapsed_seconds"]}, sort_keys=True), flush=True)
    sim = run_simulation()
    print(json.dumps({"simulation_status": sim["status"], "metrics": sim["metrics"]}, sort_keys=True), flush=True)
