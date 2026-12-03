#!/usr/bin/env python3
"""Prove each depth-one FIFO source against its exact Nangate45 map."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

from run_hardware import DESIGNS, LIBERTY, ROOT, RUN


YOSYS = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite/bin/yosys"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", choices=sorted(DESIGNS))
    args = parser.parse_args()
    spec = DESIGNS[args.candidate]
    top = spec["top"]
    base = RUN / "candidates" / args.candidate
    out = base / "source-to-map-v1"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    synth = json.loads((base / "synthesis/result.json").read_text())
    assert synth["status"] == "complete"
    mapped = Path(synth["mapped_verilog"])
    if not mapped.is_absolute():
        mapped = ROOT / mapped
    out.mkdir()
    (out / "sources.f").write_text("\n".join(f'"{p}"' for p in spec["sources"]) + "\n")
    script = out / "proof.ys"
    script.write_text("\n".join([
        "design -reset", "read_slang -top " + top + " -D SYNTHESIS=1 -F sources.f",
        "hierarchy -check -top " + top, "flatten", "proc", "opt", "memory_map", "opt",
        "rename " + top + " monolith_gold", "design -stash gold",
        "design -reset", f'read_liberty -ignore_miss_func "{LIBERTY}"',
        f'read_verilog "{mapped}"', "hierarchy -check -top " + top,
        "flatten", "proc", "opt", "rename " + top + " monolith_gate",
        "design -stash gate", "design -reset",
        "design -copy-from gold monolith_gold", "design -copy-from gate monolith_gate",
        "miter -equiv -make_assert monolith_gold monolith_gate monolith_equiv",
        "hierarchy -check -top monolith_equiv", "flatten", "proc", "opt", "async2sync", "opt",
        "sat -seq 3 -set-at 1 in_rst_n 0 -prove-asserts -set-init-zero -verify",
        "stat", "",
    ]))
    started = time.monotonic()
    try:
        done = subprocess.run([str(YOSYS), "-Q", "-T", "-l", "yosys.log", "-s", "proof.ys"],
                              cwd=out, capture_output=True, text=True, timeout=120)
        (out / "stdout.log").write_text(done.stdout)
        (out / "stderr.log").write_text(done.stderr)
        returncode = done.returncode
        status = "pass" if returncode == 0 and "SAT proof finished - no model found" in done.stdout else "fail_or_error"
    except subprocess.TimeoutExpired as exc:
        (out / "stdout.log").write_bytes(exc.stdout or b"")
        (out / "stderr.log").write_bytes(exc.stderr or b"")
        returncode, status = None, "timeout"
    receipt = {"protocol": "monolith-cross-family-fifo-d1-source-to-map-bounded-v1",
               "candidate": args.candidate, "status": status, "returncode": returncode,
               "elapsed_seconds": round(time.monotonic() - started, 3),
               "proof_scope": "Three-cycle source-to-original-mapped output miter with first-cycle reset asserted and zero initial formal state. Bounded only; covers first accepted item response.",
               "source_files": [{"path": p.relative_to(ROOT).as_posix(), "sha256": sha(p)} for p in spec["sources"]],
               "mapped_netlist": {"path": mapped.relative_to(ROOT).as_posix(), "sha256": sha(mapped)},
               "liberty_sha256": sha(LIBERTY), "proof_script_sha256": sha(script),
               "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/zprize-pulp-fifo-d1-v1/run_mapping_proof.py " + args.candidate}
    (out / "result.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    print(json.dumps({k: receipt[k] for k in ("candidate", "status", "elapsed_seconds", "returncode")}, sort_keys=True))


if __name__ == "__main__":
    main()
