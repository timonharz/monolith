#!/usr/bin/env python3
"""Bounded, receipt-producing source-to-map check for pinned Ibex fast multdiv."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import signal
import subprocess
import time
from pathlib import Path


CAMPAIGN = Path(__file__).resolve().parent
ROOT = CAMPAIGN.parents[3]
OUT = CAMPAIGN / "source-to-mapped-eqy-v1" / "ibex__ibex_multdiv_fast"
SOURCE_LIST = ROOT / "runs/monolith-architecture-intelligence-v1/measurements/source-baselines/ibex__ibex_multdiv_fast/synthesis/sources_0.f"
MAPPED = ROOT / "runs/monolith-architecture-intelligence-v1/measurements/source-baselines/ibex__ibex_multdiv_fast/synthesis/mapped.v"
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
EQY = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite/bin/eqy"
TIMEOUT_SECONDS = 180


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def artifact(path: Path) -> dict[str, str]:
    return {"path": str(path.relative_to(ROOT)), "sha256": sha256(path)}


def main() -> None:
    if (OUT / "result.json").exists():
        raise SystemExit("Refusing to overwrite an existing proof receipt")
    OUT.mkdir(parents=True, exist_ok=True)
    config = OUT / "equivalence.eqy"
    config.write_text(
        "[gold]\n"
        f"read_slang -F {SOURCE_LIST}\n"
        "prep -top ibex_multdiv_fast\n\n"
        "[gate]\n"
        f"read_liberty -ignore_miss_func {LIBERTY}\n"
        f"read_verilog {MAPPED}\n"
        "prep -top ibex_multdiv_fast\n\n"
        "[strategy simple]\n"
        "use sat\n"
        "depth 3\n"
    )
    command = [str(EQY), "-j", "1", "-d", str(OUT / "work"), str(config)]
    started = time.monotonic()
    proc = subprocess.Popen(
        command,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        output, _ = proc.communicate(timeout=TIMEOUT_SECONDS)
        status = "pass" if proc.returncode == 0 else "fail"
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            output, _ = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            output, _ = proc.communicate()
        status = "timeout"
    log = OUT / "eqy.log"
    log.write_text(output)
    source_tokens = shlex.split(SOURCE_LIST.read_text())
    source_files = [Path(token) for token in source_tokens if token.startswith("/") and Path(token).is_file()]
    result = {
        "schema_version": "ibex-partitioned-source-to-map-v1",
        "design_id": "ibex__ibex_multdiv_fast",
        "status": status,
        "return_code": proc.returncode,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "timeout_seconds": TIMEOUT_SECONDS,
        "command": command,
        "method": "EQY partitioned bounded SAT, depth 3; source-to-mapped fidelity only, not a functional arithmetic proof",
        "source_list": artifact(SOURCE_LIST),
        "source_files": [artifact(path) for path in source_files],
        "mapped_verilog": artifact(MAPPED),
        "library": artifact(LIBERTY),
        "config": artifact(config),
        "log": artifact(log),
        "log_tail": output[-2000:],
    }
    (OUT / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ("status", "return_code", "elapsed_seconds", "timeout_seconds", "log_tail")}))


if __name__ == "__main__":
    main()
