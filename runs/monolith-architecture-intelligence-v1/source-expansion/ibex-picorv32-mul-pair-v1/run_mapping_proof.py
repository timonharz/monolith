#!/usr/bin/env python3
"""Preserve a bounded source-to-map proof for the complete Ibex slow adapter."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path


CAMPAIGN = Path(__file__).resolve().parent
ROOT = CAMPAIGN.parents[3]
IBEX_RECORDS = CAMPAIGN / "records/ibex"
SOURCE = IBEX_RECORDS / "elaboration/elaborated.v"
MAPPED = IBEX_RECORDS / "synthesis/mapped.v"
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
YOSYS = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite/bin/yosys"
TOP = "ibex_slow_mul32_stream"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def artifact(path: Path) -> dict[str, str]:
    return {"path": str(path.resolve().relative_to(ROOT)), "sha256": sha(path)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", required=True, choices=[f"v{i:02d}" for i in range(1, 10)])
    parser.add_argument("--depth", type=int, required=True)
    parser.add_argument("--timeout", type=int, default=360)
    parser.add_argument("--single-request", action="store_true")
    args = parser.parse_args()
    if args.depth < 3 or args.timeout < 1:
        raise ValueError("Depth must include reset and at least one post-reset step")
    out = IBEX_RECORDS / f"source-to-mapped-reset-{args.attempt}"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite an existing proof attempt: {out}")
    out.mkdir(parents=True)
    for source, name in ((SOURCE, "monolith_gold"), (MAPPED, "monolith_gate")):
        body = source.read_text()
        pattern = re.compile(r"(?m)^(\s*module\s+)" + re.escape(TOP) + r"(?=\s*[\(#])")
        changed, count = pattern.subn(r"\g<1>" + name, body, count=1)
        if count != 1:
            raise ValueError(f"Could not rename source top in {source}")
        (out / f"{name}.v").write_text(changed)
    reset_steps = " ".join(["-set-at 1 in_reset_n 0"] +
                           [f"-set-at {step} in_reset_n 1" for step in range(2, args.depth + 1)])
    request_steps = ""
    if args.single_request:
        request_steps = " " + " ".join(
            f"-set-at {step} in_req_valid_i {1 if step == 2 else 0}"
            for step in range(1, args.depth + 1)
        )
    script = out / "equivalence.ys"
    script.write_text(
        f"read_liberty -ignore_miss_func \"{LIBERTY}\"\n"
        f"read_verilog \"{out / 'monolith_gold.v'}\" \"{out / 'monolith_gate.v'}\"\n"
        "miter -equiv -make_assert monolith_gold monolith_gate monolith_equiv\n"
        "hierarchy -check -top monolith_equiv\n"
        "flatten\nproc\nopt\nasync2sync\nopt\n"
        f"sat -seq {args.depth} -prove-asserts -set-init-zero {reset_steps}{request_steps} -verify\n"
        "stat\n"
    )
    start = time.monotonic()
    try:
        proc = subprocess.run([str(YOSYS), "-s", str(script)], cwd=ROOT, text=True,
                              capture_output=True, timeout=args.timeout)
        return_code = proc.returncode
        stdout, stderr = proc.stdout, proc.stderr
        status = "pass" if return_code == 0 and "SUCCESS" in stdout else "fail"
    except subprocess.TimeoutExpired as exc:
        return_code = None
        stdout = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        status = "timeout"
    log = out / "yosys.log"
    log.write_text(stdout + stderr)
    result = {
        "schema_version": "monolith-source-to-map-reset-bounded-v1",
        "status": status,
        "design_id": "ibex__ibex_slow_mul32_stream_u32_low",
        "sequence_depth_cycles": args.depth,
        "timeout_seconds": args.timeout,
        "single_request_schedule": args.single_request,
        "elapsed_seconds": round(time.monotonic() - start, 3),
        "yosys_return_code": return_code,
        "method": "Yosys source/mapped top-output miter, async2sync, zero initial state, explicit reset asserted at step 1 and released through the remaining bounded steps; mapping fidelity only" + ("; one request at step 2 and no other requests, with all operand bits unconstrained" if args.single_request else ""),
        "claim_limit": "The SAT result checks mapped fidelity for the stated depth and request schedule. It does not prove arithmetic correctness for every input or unbounded transaction streams.",
        "source": artifact(SOURCE),
        "mapped": artifact(MAPPED),
        "liberty": artifact(LIBERTY),
        "script": artifact(script),
        "log": artifact(log),
        "log_tail": (stdout + stderr)[-1600:],
    }
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ("status", "sequence_depth_cycles", "elapsed_seconds", "yosys_return_code", "log_tail")}))


if __name__ == "__main__":
    main()
