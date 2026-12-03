#!/usr/bin/env python3
"""Bound the standalone pinned Ibex fast multdiv source-to-map check."""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
CAMPAIGN = Path(__file__).resolve().parent
DESIGN = "ibex__ibex_multdiv_fast"
TOP = "ibex_multdiv_fast"
BASE = ROOT / "runs/monolith-architecture-intelligence-v1/measurements/source-baselines" / DESIGN / "synthesis"
SOURCES = BASE / "sources_0.f"
MAPPED = BASE / "mapped.v"
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
YOSYS = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite/bin/yosys"
OUT = CAMPAIGN / "source-to-mapped-reset-aware-v7" / DESIGN
TIMEOUT_SECONDS = 120


def artifact(path: Path) -> dict[str, str]:
    return {"path": path.relative_to(ROOT).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite proof attempt: {OUT}")
    OUT.mkdir(parents=True)
    script = OUT / "equivalence.ys"
    script.write_text(
        "design -reset\n"
        f'read_liberty -ignore_miss_func "{LIBERTY}"\n'
        f"read_slang -F {SOURCES}\n"
        f"hierarchy -check -top {TOP}\nflatten\nproc\nopt\n"
        f"rename {TOP} monolith_gold\ndesign -stash gold\ndesign -reset\n"
        f'read_liberty -ignore_miss_func "{LIBERTY}"\n'
        f'read_verilog "{MAPPED}"\n'
        f"hierarchy -check -top {TOP}\nflatten\nproc\nopt\n"
        f"rename {TOP} monolith_gate\ndesign -stash gate\ndesign -reset\n"
        "design -copy-from gold monolith_gold\n"
        "design -copy-from gate monolith_gate\n"
        "miter -equiv -make_assert monolith_gold monolith_gate monolith_equiv\n"
        "hierarchy -check -top monolith_equiv\n"
        "flatten\nproc\nopt\nasync2sync\nopt\n"
        "sat -seq 3 -prove-asserts -set-init-zero "
        "-set-at 1 in_rst_ni 0 -set-at 2 in_rst_ni 1 -set-at 3 in_rst_ni 1 "
        "-show-ports -verify\nstat\n"
    )
    started = time.monotonic()
    try:
        proc = subprocess.run([str(YOSYS), "-s", str(script)], cwd=ROOT,
                              capture_output=True, text=True, timeout=TIMEOUT_SECONDS)
        output = proc.stdout + proc.stderr
        return_code = proc.returncode
        status = "pass" if return_code == 0 and "SUCCESS" in output else "fail"
    except subprocess.TimeoutExpired as exc:
        raw = exc.stdout or b""
        err = exc.stderr or b""
        output = (raw.decode(errors="replace") if isinstance(raw, bytes) else raw)
        output += (err.decode(errors="replace") if isinstance(err, bytes) else err)
        return_code = None
        status = "timeout"
    log = OUT / "yosys.log"
    log.write_text(output)
    result = {
        "schema_version": "ibex-reset-aware-source-to-map-v3",
        "design_id": DESIGN,
        "status": status,
        "yosys_return_code": return_code,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "timeout_seconds": TIMEOUT_SECONDS,
        "sequence_depth_cycles": 3,
        "reset_protocol": "SAT step 1 asserts in_rst_ni low; steps 2 and 3 release it high. Source and gate share the reset. Initial state is zero.",
        "method": "Top-output source/mapped miter, async2sync and three-cycle bounded SAT with all non-reset inputs symbolic; mapping fidelity only.",
        "claim_limit": "This depth does not establish a complete multiply transaction or unbounded equivalence.",
        "source_filelist": artifact(SOURCES),
        "mapped_verilog": artifact(MAPPED),
        "liberty": artifact(LIBERTY),
        "script": artifact(script),
        "log": artifact(log),
        "log_tail": output[-1600:],
    }
    (OUT / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ("status", "elapsed_seconds", "yosys_return_code", "log_tail")}))


if __name__ == "__main__":
    main()
