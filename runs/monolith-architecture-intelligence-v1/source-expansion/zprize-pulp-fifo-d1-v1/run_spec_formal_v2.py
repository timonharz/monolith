#!/usr/bin/env python3
"""Prove each depth-one FIFO against an independent ordered queue model."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

from run_hardware import DESIGNS, ROOT, RUN


YOSYS = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite/bin/yosys"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", choices=sorted(DESIGNS))
    args = parser.parse_args()
    spec = DESIGNS[args.candidate]
    out = RUN / "candidates" / args.candidate / "source-to-spec-v2"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    out.mkdir()
    sources = [*spec["sources"], RUN / "formal_spec_v2.sv"]
    (out / "sources.f").write_text("\n".join(f'"{p}"' for p in sources) + "\n")
    top = f"{args.candidate}_fifo_spec"
    script = out / "proof.ys"
    script.write_text("\n".join([
        "read_slang -top " + top + " -D SYNTHESIS=1 -F sources.f",
        "hierarchy -check -top " + top,
        "prep -top " + top + " -flatten", "memory_map", "async2sync", "opt", "chformal -lower",
        "sat -tempinduct -seq 2 -prove-asserts -set-init-zero -verify",
        "stat", "",
    ]))
    start = time.monotonic()
    try:
        done = subprocess.run([str(YOSYS), "-Q", "-T", "-l", "yosys.log", "-s", "proof.ys"],
                              cwd=out, capture_output=True, text=True, timeout=120)
        (out / "stdout.log").write_text(done.stdout)
        (out / "stderr.log").write_text(done.stderr)
        returncode = done.returncode
        status = "pass" if returncode == 0 and "Induction step proven" in done.stdout else "fail_or_error"
    except subprocess.TimeoutExpired as exc:
        (out / "stdout.log").write_bytes(exc.stdout or b"")
        (out / "stderr.log").write_bytes(exc.stderr or b"")
        returncode, status = None, "timeout"
    receipt = {"protocol": "monolith-cross-family-fifo-d1-source-to-queue-spec-induction-v2",
               "candidate": args.candidate, "status": status, "returncode": returncode,
               "elapsed_seconds": round(time.monotonic() - start, 3),
               "proof_scope": "Two-step Yosys SAT temporal induction against an independent one-entry queue model. Checks readiness, validity, ordered data, reset, and simultaneous full push/pop for arbitrary input sequences under the synchronous-clock model. No claim for between-edge asynchronous reset behavior.",
               "source_files": [{"path": p.relative_to(ROOT).as_posix(), "sha256": sha(p)} for p in sources],
               "proof_script_sha256": sha(script),
               "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/zprize-pulp-fifo-d1-v1/run_spec_formal_v2.py " + args.candidate}
    (out / "result.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    print(json.dumps({k: receipt[k] for k in ("candidate", "status", "elapsed_seconds", "returncode")}, sort_keys=True))


if __name__ == "__main__":
    main()
