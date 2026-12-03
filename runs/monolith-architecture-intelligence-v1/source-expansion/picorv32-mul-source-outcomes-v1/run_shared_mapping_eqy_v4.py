#!/usr/bin/env python3
"""Try compositional source-to-map equivalence of the pinned PCPI shared multiplier.

This does not change the frozen two-cycle SAT receipt. Every EQY partition,
including the top-level PCPI outputs, must pass before any new mapping claim.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time


ROOT = Path(__file__).resolve().parents[4]
TRACK = ROOT / "runs/monolith-architecture-intelligence-v1"
OUT = TRACK / "source-expansion/picorv32-mul-source-outcomes-v1/source-to-mapped-eqy-v4"
SOURCE_LIST = TRACK / "measurements/source-baselines/picorv32__picorv32_pcpi_mul/synthesis/sources_0.f"
MAPPED = TRACK / "measurements/source-baselines/picorv32__picorv32_pcpi_mul/synthesis/mapped.v"
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
FROZEN_RECEIPT = TRACK / "phase3-sequential-equivalence-2026-11-22/attempt-v4/picorv32__picorv32_pcpi_mul/result.json"
EQY = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite/bin/eqy"
TIMEOUT_SECONDS = 120


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def artifact(path: Path) -> dict[str, str]:
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)}


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite an existing EQY attempt: {OUT}")
    frozen = json.loads(FROZEN_RECEIPT.read_text())
    expected = (
        (SOURCE_LIST, frozen["source_filelist_sha256"]),
        (MAPPED, frozen["mapped_verilog_sha256"]),
        (LIBERTY, frozen["technology_library_sha256"]),
    )
    for path, digest in expected:
        if sha(path) != digest:
            raise ValueError(f"Frozen proof input changed: {path}")
    OUT.mkdir(parents=True)
    config = OUT / "equivalence.eqy"
    config.write_text(
        "[gold]\n"
        f"read_slang -F {SOURCE_LIST}\n"
        "prep -top picorv32_pcpi_mul\n"
        "flatten\n"
        "sim -clock clk -resetn resetn -n 1 -w\n\n"
        "[gate]\n"
        f"read_liberty -ignore_miss_func {LIBERTY}\n"
        f"read_verilog {MAPPED}\n"
        "prep -top picorv32_pcpi_mul\n"
        "uniquify\n"
        "sim -clock clk -resetn resetn -n 1 -w\n\n"
        "[match picorv32_pcpi_mul]\n"
        "nodefault\n"
        "gold-match clk\n"
        "gold-match resetn\n"
        "gold-match pcpi_valid\n"
        "gold-match pcpi_insn\n"
        "gold-match pcpi_rs1\n"
        "gold-match pcpi_rs2\n"
        "gold-match pcpi_wr\n"
        "gold-match pcpi_rd\n"
        "gold-match pcpi_wait\n"
        "gold-match pcpi_ready\n"
        "gold-match instr_mul\n"
        "gold-match instr_mulh\n"
        "gold-match instr_mulhsu\n"
        "gold-match instr_mulhu\n"
        "gold-match pcpi_wait_q\n"
        "gold-match rs1\n"
        "gold-match rs2\n"
        "gold-match rd\n"
        "gold-match rdx\n"
        "gold-match mul_counter\n"
        "gold-match mul_waiting\n"
        "gold-match mul_finish\n\n"
        "[collect picorv32_pcpi_mul]\n"
        "group pcpi_wait mul_waiting\n"
        "group mul_waiting instr_mul\n"
        "group mul_waiting instr_mulh\n"
        "group mul_waiting instr_mulhsu\n"
        "group mul_waiting instr_mulhu\n"
        "group mul_waiting pcpi_wait_q\n"
        "group mul_waiting mul_counter\n"
        "group pcpi_ready pcpi_wr\n\n"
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
        "schema_version": "monolith-picorv32-shared-mul-mapping-eqy-v4",
        "design_id": "picorv32__picorv32_pcpi_mul",
        "status": status,
        "return_code": proc.returncode,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "timeout_seconds": TIMEOUT_SECONDS,
        "method": "Partitioned EQY source-to-final-mapped comparison with one explicit reset edge. Only external ports and selected sequential registers are matched; combinational temporaries are excluded. The multiplier control feedback cone is grouped into one proof partition rather than independently cut; every partition must pass.",
        "claim_limit": "A pass requires inspection of the matched partitions and their assumptions before dataset admission. A timeout or failed partition gives no equivalence claim.",
        "command": command,
        "frozen_prior_receipt": artifact(FROZEN_RECEIPT),
        "source_filelist": artifact(SOURCE_LIST),
        "mapped": artifact(MAPPED),
        "liberty": artifact(LIBERTY),
        "config": artifact(config),
        "log": artifact(log),
        "log_tail": output[-1800:],
    }
    (OUT / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: result[key] for key in ("status", "return_code", "elapsed_seconds", "log_tail")}, indent=2))


if __name__ == "__main__":
    main()
