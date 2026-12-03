#!/usr/bin/env python3
"""Bounded symbolic source-to-spec check for one pinned N=2 transaction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import time

from run_bgordeev_n2_source_campaign_v1 import ROOT, TRACK, ref, sha


BASE = TRACK / "source-expansion/bgordeev-int8-matmul-n2-source-pair-v1"
SOURCE = ROOT / "runs/monolith-v0.3/sources/audit-bgordeev/rtl"
SPEC = BASE / "formal_spec_one_transaction.sv"
YOSYS = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite/bin/yosys"
TOPS = {"sequential": "n2_matrix_spec_sequential", "systolic": "n2_matrix_spec_systolic"}
DEPTHS = {"sequential": 17, "systolic": 8}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=sorted(TOPS))
    args = parser.parse_args()
    source_campaign = json.loads((BASE / "source-campaign.json").read_text())
    if source_campaign["status"] != "passed":
        raise ValueError("Pinned N=2 source campaign did not pass")
    out = BASE / "source-to-spec-bmc-v1" / args.variant
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite an existing BMC attempt: {out}")
    out.mkdir(parents=True)
    rtl = [SOURCE / "sequential_matmul.sv", SOURCE / "matmul_controller.sv",
           SOURCE / "systolic_array.sv", SOURCE / "systolic_pe.sv"]
    known = {row["path"]: row["sha256"] for row in source_campaign["source"]["rtl"]}
    for path in rtl:
        if known.get(path.relative_to(ROOT).as_posix()) != sha(path):
            raise ValueError("Pinned original RTL changed")
    script = out / "proof.ys"
    script.write_text("\n".join([
        "read_slang -top " + TOPS[args.variant] + " " + " ".join(map(str, [*rtl, SPEC])),
        "hierarchy -check -top " + TOPS[args.variant],
        "prep -top " + TOPS[args.variant] + " -flatten",
        "memory_map", "async2sync", "opt", "chformal -lower",
        f"sat -seq {DEPTHS[args.variant]} -set-init-zero -set rst_n 1 -set-at 1 rst_n 0 -prove-asserts -verify",
        "stat", "",
    ]))
    started = time.monotonic()
    try:
        proc = subprocess.run([str(YOSYS), "-Q", "-T", "-s", str(script)], cwd=out,
                              capture_output=True, text=True, timeout=180)
        output = proc.stdout + proc.stderr
        status = "pass" if proc.returncode == 0 and "SUCCESS!" in output else "fail"
        return_code = proc.returncode
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        output, status, return_code = stdout + stderr, "timeout", None
    log = out / "yosys.log"
    log.write_text(output)
    receipt = {"schema_version": "monolith-bgordeev-n2-source-to-spec-bmc-v1",
               "variant": args.variant, "status": status, "return_code": return_code,
               "scope": f"{DEPTHS[args.variant]}-cycle reset-initialized bounded SAT for one transaction with arbitrary 2x2 signed INT8 operands captured at reset, exact expected response age, busy/done, and an independent 32-bit matrix oracle. No second transaction or unbounded guarantee.",
               "depth_cycles": DEPTHS[args.variant],
               "source_campaign": ref(BASE / "source-campaign.json"),
               "source_files": [ref(path) for path in [*rtl, SPEC]],
               "proof_script": ref(script), "proof_log": ref(log),
               "elapsed_seconds": time.monotonic() - started,
               "log_tail": output[-1600:]}
    (out / "result.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    print(json.dumps({key: receipt[key] for key in ("variant", "status", "elapsed_seconds", "log_tail")}, indent=2))


if __name__ == "__main__":
    main()
