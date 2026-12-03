#!/usr/bin/env python3
"""Partitioned Ibex adapter mapping proof with explicit reset and safe state matches."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time

from run_hardware import CAMPAIGN, LIBERTY, ROOT, artifact


OUT = CAMPAIGN / "records/ibex/source-to-mapped-eqy-v5"
SOURCE = CAMPAIGN / "records/ibex/elaboration/elaborated.v"
MAPPED = CAMPAIGN / "records/ibex/synthesis/mapped.v"
SYNTHESIS_LOG = CAMPAIGN / "records/ibex/synthesis/tool.log"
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
        "flatten\n"
        "sim -clock clk -resetn reset_n -n 1 -w\n\n"
        "[gate]\n"
        f"read_liberty -ignore_miss_func {LIBERTY}\n"
        f"read_verilog {MAPPED}\n"
        "prep -top ibex_slow_mul32_stream\n"
        "uniquify\n"
        "sim -clock clk -resetn reset_n -n 1 -w\n\n"
        "[match ibex_slow_mul32_stream]\n"
        "nodefault\n"
        "gold-match clk\n"
        "gold-match reset_n\n"
        "gold-match req_valid_i\n"
        "gold-match req_ready_o\n"
        "gold-match a_i\n"
        "gold-match b_i\n"
        "gold-match resp_valid_o\n"
        "gold-match result_o\n"
        "gold-match active\n"
        "gold-match operand_a_q\n"
        "gold-match operand_b_q\n"
        "gold-match imd_val_q\n"
        "gold-match u_multdiv.md_state_q\n"
        "gold-match u_multdiv.multdiv_count_q\n"
        "gold-match u_multdiv.op_a_shift_q\n"
        "gold-match u_multdiv.op_b_shift_q\n"
        "gold-match u_multdiv.op_numerator_q\n\n"
        "[collect ibex_slow_mul32_stream]\n"
        "nobind req_ready_o\n"
        "nobind active\n\n"
        "[recode ibex_slow_mul32_stream u_multdiv.md_state_q]\n"
        "000 00001\n"
        "100 00010\n"
        "010 00100\n"
        "110 01000\n"
        "011 10000\n\n"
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
        "schema_version": "monolith-partitioned-source-to-map-v5",
        "design_id": "ibex__ibex_slow_mul32_stream_u32_low",
        "status": status,
        "return_code": proc.returncode,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "timeout_seconds": TIMEOUT_SECONDS,
        "method": "EQY depth-four partitioned SAT of full source/mapped adapter, initialized by one explicit active-low reset cycle; explicit external ports and selected register matches and avoided binding feedback outputs; synthesis-log binary-to-one-hot FSM recode; mapping fidelity only",
        "claim_limit": "A pass requires every partition to close. Register matches and recoding are proof assumptions checked by their own partitions, not a bypass of output equivalence.",
        "command": command,
        "source": artifact(SOURCE),
        "mapped": artifact(MAPPED),
        "liberty": artifact(LIBERTY),
        "synthesis_log": artifact(SYNTHESIS_LOG),
        "config": artifact(config),
        "log": artifact(log),
        "log_tail": output[-1600:],
    }
    (OUT / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ("status", "return_code", "elapsed_seconds", "log_tail")}))


if __name__ == "__main__":
    main()
