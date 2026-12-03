#!/usr/bin/env python3
"""Prove each original register-file source against its exact Nangate45 map."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from run_hardware import FILES, INCLUDE, LIBERTY, ROOT, RUN, TOPS


EQY = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite/bin/eqy"
TIMEOUT_SECONDS = 300


def artifact(path: Path) -> dict[str, str]:
    return {"path": path.relative_to(ROOT).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", choices=sorted(TOPS))
    args = parser.parse_args()
    name, top = args.candidate, TOPS[args.candidate]
    base = RUN / "candidates" / name
    output = base / "source-map-eqy-v1"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite proof {output}")
    synthesis = json.loads((base / "synthesis/result.json").read_text())
    timing = json.loads((base / "timing/result.json").read_text())
    if synthesis["status"] != "complete" or timing["measurement_status"] != "measured":
        raise ValueError(f"Incomplete map or timing qualification for {name}")
    mapped = Path(synthesis["mapped_verilog"])
    output.mkdir(parents=True)
    sources = output / "sources.f"
    sources.write_text("\n".join(["--top", top, "-D", "SYNTHESIS=1",
                                   *[part for inc in INCLUDE for part in ("-I", str(inc))],
                                   *[str(p) for p in FILES]]) + "\n")
    config = output / "equivalence.eqy"
    config.write_text(
        "[gold]\n"
        f"read_slang -F {sources}\n"
        f"prep -top {top}\n"
        "flatten\n"
        "sim -clock clk -resetn reset_n -n 1 -w\n\n"
        "[gate]\n"
        f"read_liberty -ignore_miss_func {LIBERTY}\n"
        f"read_verilog {mapped}\n"
        f"prep -top {top}\n"
        "uniquify\n"
        "sim -clock clk -resetn reset_n -n 1 -w\n\n"
        "[strategy simple]\n"
        "use sat\n"
        "depth 4\n"
    )
    command = [str(EQY), "-j", "4", "-d", str(output / "work"), str(config)]
    started = time.monotonic()
    proc = subprocess.Popen(command, cwd=ROOT, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, start_new_session=True)
    try:
        log_text, _ = proc.communicate(timeout=TIMEOUT_SECONDS)
        status = "pass" if proc.returncode == 0 else "fail"
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            log_text, _ = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            log_text, _ = proc.communicate()
        status = "timeout"
    log = output / "eqy.log"
    log.write_text(log_text)
    result = {
        "schema_version": "monolith-cva6-ibex-register-file-source-map-eqy-v1",
        "candidate": name,
        "top": top,
        "status": status,
        "return_code": proc.returncode,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "timeout_seconds": TIMEOUT_SECONDS,
        "method": "Partitioned EQY comparison after one reset edge; original pinned source versus exact final Nangate45 mapped netlist. Every partition, including both read outputs, must pass.",
        "claim_limit": "A pass establishes sequential map fidelity under clock-edge reset modeling, not power, routed PPA, or asynchronous reset pulses between edges.",
        "command": command,
        "sources": [artifact(path) for path in FILES],
        "liberty": artifact(LIBERTY),
        "mapped": artifact(mapped),
        "source_pair_proof": artifact(RUN / "source-proof-v2/status"),
        "oracle_proof": artifact(RUN / "oracle-proof-v1/status"),
        "filelist": artifact(sources),
        "config": artifact(config),
        "log": artifact(log),
        "log_tail": log_text[-2000:],
        "reproduction_command": f"./.venv/bin/python {Path(__file__).relative_to(ROOT)} {name}",
    }
    (output / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: result[key] for key in ("candidate", "status", "elapsed_seconds", "log_tail")}, indent=2))


if __name__ == "__main__":
    main()
