#!/usr/bin/env python3
"""Retry FIFO pair proof with a Slang filelist for paths containing spaces."""

from __future__ import annotations

import json
import subprocess
import time

from run_formal_pair import FILES, ROOT, RUN, YOSYS, sha


OUT = RUN / "formal-pair-v2"


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"Refusing to overwrite {OUT}")
    OUT.mkdir(parents=True)
    (OUT / "sources.f").write_text("\n".join(f'"{p}"' for p in FILES) + "\n")
    script = OUT / "proof.ys"
    script.write_text("\n".join([
        "read_slang -top pulp_fifo_pair_formal -D PULP_FPGA_EMUL=1 -D SYNTHESIS=1 -F sources.f",
        "hierarchy -check -top pulp_fifo_pair_formal",
        "prep -top pulp_fifo_pair_formal -flatten",
        "memory_map", "async2sync", "opt", "chformal -lower",
        "sat -seq 20 -prove-asserts -set-assumes -set-init-zero -verify",
        "stat", "",
    ]))
    started = time.monotonic()
    try:
        done = subprocess.run([str(YOSYS), "-Q", "-T", "-l", "yosys.log", "-s", "proof.ys"],
                              cwd=OUT, capture_output=True, text=True, timeout=180)
        (OUT / "stdout.log").write_text(done.stdout)
        (OUT / "stderr.log").write_text(done.stderr)
        status = "pass" if done.returncode == 0 and "SAT proof finished - no model found" in done.stdout else "fail_or_error"
        returncode = done.returncode
    except subprocess.TimeoutExpired as exc:
        (OUT / "stdout.log").write_bytes(exc.stdout or b"")
        (OUT / "stderr.log").write_bytes(exc.stderr or b"")
        status = "timeout"
        returncode = None
    receipt = {"protocol": "monolith-pulp-fifo-legal-input-bounded-equivalence-v2",
               "status": status, "returncode": returncode,
               "elapsed_seconds": round(time.monotonic() - started, 3), "depth_cycles": 20,
               "proof_scope": "Twenty-step SAT with zero initial state and legal push/pop assumptions; arbitrary reset schedule; ready, valid and valid data compared. Bounded only.",
               "sources": [{"path": p.relative_to(ROOT).as_posix(), "sha256": sha(p)} for p in FILES],
               "script_sha256": sha(script), "filelist_sha256": sha(OUT / "sources.f"),
               "previous_failure": "Yosys read_slang interpreted quoted absolute source paths as literal filenames",
               "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/pulp-fifo-pair-v1/run_formal_pair_v2.py"}
    (OUT / "result.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    print(json.dumps({k: receipt[k] for k in ("status", "elapsed_seconds", "returncode")}, sort_keys=True))


if __name__ == "__main__":
    main()
