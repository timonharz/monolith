#!/usr/bin/env python3
"""Bound the pinned PCPI fast multiplier source-to-map check through a response."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess
import time


ROOT = Path(__file__).resolve().parents[4]
TRACK = ROOT / "runs/monolith-architecture-intelligence-v1"
PRIOR = TRACK / "phase3-sequential-equivalence-2026-11-22/attempt-v3/picorv32__picorv32_pcpi_fast_mul"
OUT = TRACK / "source-expansion/picorv32-mul-source-outcomes-v1/fast-response-depth-sat-v1"
SOURCE_LIST = TRACK / "measurements/source-baselines/picorv32__picorv32_pcpi_fast_mul/synthesis/sources_0.f"
MAPPED = TRACK / "measurements/source-baselines/picorv32__picorv32_pcpi_fast_mul/synthesis/mapped.v"
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
YOSYS = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite/bin/yosys"
TIMEOUT_SECONDS = 120


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ref(path: Path) -> dict[str, str]:
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)}


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite an existing response-depth attempt: {OUT}")
    prior = json.loads((PRIOR / "result.json").read_text())
    for path, digest in ((SOURCE_LIST, prior["source_filelist_sha256"]),
                         (MAPPED, prior["mapped_verilog_sha256"]),
                         (LIBERTY, prior["technology_library_sha256"])):
        if sha(path) != digest:
            raise ValueError(f"Frozen proof input changed: {path}")
    source_script = PRIOR / "equivalence.ys"
    if sha(source_script) != prior["yosys_script_sha256"]:
        raise ValueError("Frozen two-cycle proof script changed")
    body = source_script.read_text().replace("-F sources_0.f", f"-F {SOURCE_LIST}")
    replacement = ("sat -seq 3 -prove-asserts -set-init-zero "
                   "-set-at 1 in_resetn 1 -set-at 2 in_resetn 1 -set-at 3 in_resetn 1 -verify")
    body, count = re.subn(r"(?m)^sat -seq 2 -prove-asserts -set-init-zero -verify$", replacement, body)
    if count != 1:
        raise ValueError("Expected exactly one frozen two-cycle SAT command")
    OUT.mkdir(parents=True)
    script = OUT / "equivalence.ys"
    script.write_text(body)
    started = time.monotonic()
    try:
        proc = subprocess.run([str(YOSYS), "-s", str(script)], cwd=ROOT, capture_output=True,
                              text=True, timeout=TIMEOUT_SECONDS)
        output = proc.stdout + proc.stderr
        return_code = proc.returncode
        status = "pass" if return_code == 0 and "SAT proof finished - no model found: SUCCESS!" in output else "fail"
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout or b""
        err = exc.stderr or b""
        output = (out.decode(errors="replace") if isinstance(out, bytes) else out)
        output += (err.decode(errors="replace") if isinstance(err, bytes) else err)
        return_code = None
        status = "timeout"
    log = OUT / "yosys.log"
    log.write_text(output)
    result = {
        "schema_version": "monolith-picorv32-fast-mul-response-depth-sat-v1",
        "design_id": "picorv32__picorv32_pcpi_fast_mul",
        "status": status,
        "return_code": return_code,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "timeout_seconds": TIMEOUT_SECONDS,
        "sequence_depth_cycles": 3,
        "reset_schedule": "Zero-initialized state followed by resetn=1 for all three checked steps; legal first-step PCPI request is symbolic.",
        "method": "Pinned source versus exact mapped Nangate45 top-output miter; bounded SAT through earliest measured two-cycle response. All non-reset inputs symbolic.",
        "claim_limit": "A pass would establish source-to-map fidelity for only the stated three-step horizon and initial state, not unbounded equivalence or RV32M functional correctness.",
        "prior_two_cycle_receipt": ref(PRIOR / "result.json"),
        "source_filelist": ref(SOURCE_LIST),
        "mapped": ref(MAPPED),
        "liberty": ref(LIBERTY),
        "script": ref(script),
        "log": ref(log),
        "log_tail": output[-1600:],
    }
    (OUT / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: result[key] for key in ("status", "elapsed_seconds", "sequence_depth_cycles", "log_tail")}, indent=2))


if __name__ == "__main__":
    main()
