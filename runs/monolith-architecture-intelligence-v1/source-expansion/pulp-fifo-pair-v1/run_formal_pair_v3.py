#!/usr/bin/env python3
"""Bound the FIFO pair proof to the first full-queue frontier."""

from __future__ import annotations

import json
import subprocess
import time

from run_formal_pair import FILES, ROOT, RUN, YOSYS, sha


OUT = RUN / "formal-pair-v3"


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"Refusing to overwrite {OUT}")
    OUT.mkdir(parents=True)
    prior = RUN / "formal-pair-v2"
    (OUT / "sources.f").write_bytes((prior / "sources.f").read_bytes())
    original = (prior / "proof.ys").read_text()
    assert original.count("sat -seq 20 -prove-asserts -set-assumes -set-init-zero -verify") == 1
    script = OUT / "proof.ys"
    script.write_text(original.replace("sat -seq 20 -prove-asserts -set-assumes -set-init-zero -verify",
                                       "sat -seq 10 -prove-asserts -set-assumes -set-init-zero -verify"))
    started = time.monotonic()
    try:
        done = subprocess.run([str(YOSYS), "-Q", "-T", "-l", "yosys.log", "-s", "proof.ys"],
                              cwd=OUT, capture_output=True, text=True, timeout=120)
        (OUT / "stdout.log").write_text(done.stdout)
        (OUT / "stderr.log").write_text(done.stderr)
        returncode = done.returncode
        status = "pass" if returncode == 0 and "SAT proof finished - no model found" in done.stdout else "fail_or_error"
    except subprocess.TimeoutExpired as exc:
        (OUT / "stdout.log").write_bytes(exc.stdout or b"")
        (OUT / "stderr.log").write_bytes(exc.stderr or b"")
        returncode, status = None, "timeout"
    result = {"protocol": "monolith-pulp-fifo-legal-input-bounded-equivalence-v3",
              "status": status, "returncode": returncode,
              "elapsed_seconds": round(time.monotonic() - started, 3), "depth_cycles": 10,
              "proof_scope": "Ten-step SAT with zero initial state, arbitrary reset schedule and legal push/pop assumptions; compares ready, valid and valid data. Bounded only.",
              "sources": [{"path": p.relative_to(ROOT).as_posix(), "sha256": sha(p)} for p in FILES],
              "script_sha256": sha(script), "filelist_sha256": sha(OUT / "sources.f"),
              "previous_attempt": "Twenty-step SAT timed out after 180 seconds without a counterexample",
              "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/pulp-fifo-pair-v1/run_formal_pair_v3.py"}
    (OUT / "result.json").write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("status", "elapsed_seconds", "returncode")}, sort_keys=True))


if __name__ == "__main__":
    main()
