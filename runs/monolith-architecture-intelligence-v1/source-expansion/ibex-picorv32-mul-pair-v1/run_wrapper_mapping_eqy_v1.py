#!/usr/bin/env python3
"""Partitioned source-to-map equivalence attempt for the complete Ibex shell."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time

from run_hardware import CAMPAIGN, LIBERTY, ROOT, artifact


OUT = CAMPAIGN / "records/ibex/source-to-mapped-eqy-v1"
SOURCE = CAMPAIGN / "records/ibex/elaboration/elaborated.v"
MAPPED = CAMPAIGN / "records/ibex/synthesis/mapped.v"
EQY = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite/bin/eqy"
TIMEOUT_SECONDS = 180


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite an existing proof attempt: {OUT}")
    OUT.mkdir(parents=True)
    config = OUT / "equivalence.eqy"
    config.write_text(
        "[gold]\n"
        f"read_verilog -formal {SOURCE}\n"
        "prep -top ibex_slow_mul32_stream\n"
        "flatten\n\n"
        "[gate]\n"
        f"read_liberty -ignore_miss_func {LIBERTY}\n"
        f"read_verilog {MAPPED}\n"
        "prep -top ibex_slow_mul32_stream\n\n"
        "[strategy simple]\n"
        "use sat\n"
        "depth 4\n"
    )
    command = [str(EQY), "-j", "1", "-d", str(OUT / "work"), str(config)]
    started = time.monotonic()
    proc = subprocess.Popen(command, cwd=ROOT, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, start_new_session=True)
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
    result = {
        "schema_version": "monolith-partitioned-source-to-map-v1",
        "design_id": "ibex__ibex_slow_mul32_stream_u32_low",
        "status": status,
        "return_code": proc.returncode,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "timeout_seconds": TIMEOUT_SECONDS,
        "method": "EQY partitions the complete source and mapped top and uses depth-four SAT; mapping fidelity only",
        "claim_limit": "A pass would require every EQY partition to close. No arithmetic correctness or unbounded transaction claim follows from this attempt.",
        "command": command,
        "source": artifact(SOURCE),
        "mapped": artifact(MAPPED),
        "liberty": artifact(LIBERTY),
        "config": artifact(config),
        "log": artifact(log),
        "log_tail": output[-1600:],
    }
    (OUT / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ("status", "return_code", "elapsed_seconds", "log_tail")}))


if __name__ == "__main__":
    main()
