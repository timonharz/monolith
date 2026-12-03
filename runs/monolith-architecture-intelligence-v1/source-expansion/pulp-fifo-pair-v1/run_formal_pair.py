#!/usr/bin/env python3
"""Boundedly compare authentic FIFO outputs for all legal input traces."""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
RUN = Path(__file__).resolve().parent
TREE = ROOT / "runs/monolith-architecture-intelligence-v1/source-expansion/upstream/cva6-v5.3.0"
YOSYS = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite/bin/yosys"
FILES = [TREE / "vendor/pulp-platform/common_cells/src/deprecated/generic_fifo.sv",
         TREE / "vendor/pulp-platform/common_cells/src/fifo_v3.sv",
         RUN / "generic_wrapper.sv", RUN / "v3_wrapper.sv", RUN / "formal_pair.sv"]
OUT = RUN / "formal-pair-v1"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"Refusing to overwrite {OUT}")
    if json.loads((RUN / "source-sim-v1/result.json").read_text())["status"] != "pass":
        raise ValueError("The source oracle run must pass first")
    OUT.mkdir(parents=True)
    script = OUT / "proof.ys"
    script.write_text("\n".join([
        "read_slang -top pulp_fifo_pair_formal -D PULP_FPGA_EMUL=1 -D SYNTHESIS=1 " + " ".join(f'"{p}"' for p in FILES),
        "hierarchy -check -top pulp_fifo_pair_formal",
        "prep -top pulp_fifo_pair_formal -flatten",
        "memory_map", "async2sync", "opt", "chformal -lower",
        "sat -seq 20 -prove-asserts -set-assumes -set-init-zero -verify",
        "stat", "",
    ]))
    start = time.monotonic()
    try:
        done = subprocess.run([str(YOSYS), "-Q", "-T", "-l", "yosys.log", "-s", "proof.ys"],
                              cwd=OUT, capture_output=True, text=True, timeout=180)
        status = "pass" if done.returncode == 0 and "SAT proof finished - no model found" in done.stdout else "fail_or_error"
        (OUT / "stdout.log").write_text(done.stdout)
        (OUT / "stderr.log").write_text(done.stderr)
        returncode = done.returncode
    except subprocess.TimeoutExpired as exc:
        status = "timeout"
        (OUT / "stdout.log").write_bytes(exc.stdout or b"")
        (OUT / "stderr.log").write_bytes(exc.stderr or b"")
        returncode = None
    receipt = {
        "protocol": "monolith-pulp-fifo-legal-input-bounded-equivalence-v1",
        "status": status,
        "returncode": returncode,
        "elapsed_seconds": round(time.monotonic() - start, 3),
        "depth_cycles": 20,
        "proof_scope": "Twenty-step SAT with zero initial state, arbitrary reset schedule, and legal push/pop assumptions; compares ready, valid and valid data. This is bounded, not unbounded equivalence.",
        "source_files": [{"path": p.relative_to(ROOT).as_posix(), "sha256": sha(p)} for p in FILES],
        "proof_script_sha256": sha(script),
        "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/pulp-fifo-pair-v1/run_formal_pair.py",
    }
    (OUT / "result.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    print(json.dumps({k: receipt[k] for k in ("status", "elapsed_seconds", "returncode")}, sort_keys=True))


if __name__ == "__main__":
    main()
