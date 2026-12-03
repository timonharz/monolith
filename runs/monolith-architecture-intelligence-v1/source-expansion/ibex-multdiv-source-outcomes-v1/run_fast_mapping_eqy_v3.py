#!/usr/bin/env python3
"""Check Ibex fast mapping with the synthesis log's exact FSM recoding."""

from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import time
from pathlib import Path

from run_fast_mapping_eqy_v1 import CAMPAIGN, EQY, LIBERTY, MAPPED, ROOT, SOURCE_LIST, artifact


OUT = CAMPAIGN / "source-to-mapped-eqy-v3" / "ibex__ibex_multdiv_fast"
TIMEOUT_SECONDS = 180


def main() -> None:
    if (OUT / "result.json").exists():
        raise SystemExit("Refusing to overwrite an existing proof receipt")
    OUT.mkdir(parents=True, exist_ok=True)
    config = OUT / "equivalence.eqy"
    config.write_text(
        "[gold]\n"
        f"read_slang -F {SOURCE_LIST}\n"
        "prep -top ibex_multdiv_fast\n"
        "rename -hide w:mac_res_ext w:op_denominator_d\n\n"
        "[gate]\n"
        f"read_liberty -ignore_miss_func {LIBERTY}\n"
        f"read_verilog {MAPPED}\n"
        "prep -top ibex_multdiv_fast\n"
        "rename -hide w:mac_res_ext w:op_denominator_d\n\n"
        "[recode ibex_multdiv_fast md_state_q]\n"
        "000 0000001\n"
        "100 0000010\n"
        "010 0000100\n"
        "110 0001000\n"
        "001 0010000\n"
        "101 0100000\n"
        "011 1000000\n\n"
        "[recode ibex_multdiv_fast gen_mult_fast.mult_state_q]\n"
        "00 0001\n"
        "10 0010\n"
        "01 0100\n"
        "11 1000\n\n"
        "[strategy simple]\n"
        "use sat\n"
        "depth 3\n"
    )
    command = [str(EQY), "-j", "1", "-d", str(OUT / "work"), str(config)]
    started = time.monotonic()
    proc = subprocess.Popen(
        command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, start_new_session=True,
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
        "schema_version": "ibex-partitioned-source-to-map-v3",
        "design_id": "ibex__ibex_multdiv_fast",
        "status": status,
        "return_code": proc.returncode,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "timeout_seconds": TIMEOUT_SECONDS,
        "command": command,
        "method": "EQY partitioned bounded SAT, depth 3; binary-to-one-hot FSM recodes taken from pinned synthesis log; internal aliases excluded; mapping fidelity only",
        "synthesis_log": artifact(ROOT / "runs/monolith-architecture-intelligence-v1/measurements/source-baselines/ibex__ibex_multdiv_fast/synthesis/tool.log"),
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
