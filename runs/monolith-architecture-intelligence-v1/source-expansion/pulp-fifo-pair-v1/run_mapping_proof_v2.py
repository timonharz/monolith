#!/usr/bin/env python3
"""Retry FIFO mapping proof with an explicit startup reset cycle."""

from __future__ import annotations

import argparse
import json
import subprocess
import time

from run_mapping_proof import DESIGNS, LIBERTY, ROOT, RUN, YOSYS, sha


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", choices=sorted(DESIGNS))
    args = parser.parse_args()
    out = RUN / "candidates" / args.candidate / "source-to-map-v2"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    old = RUN / "candidates" / args.candidate / "source-to-map-v1"
    out.mkdir(parents=True)
    (out / "sources.f").write_bytes((old / "sources.f").read_bytes())
    script = (old / "proof.ys").read_text()
    assert script.count("sat -seq 3 -prove-asserts -set-init-zero -verify") == 1
    script = script.replace("sat -seq 3 -prove-asserts -set-init-zero -verify",
                            "sat -seq 3 -set-at 1 rst_n 0 -prove-asserts -set-init-zero -verify -show-inputs -show-outputs -dump_vcd trace.vcd")
    (out / "proof.ys").write_text(script)
    start = time.monotonic()
    try:
        done = subprocess.run([str(YOSYS), "-Q", "-T", "-l", "yosys.log", "-s", "proof.ys"],
                              cwd=out, capture_output=True, text=True, timeout=180)
        (out / "stdout.log").write_text(done.stdout)
        (out / "stderr.log").write_text(done.stderr)
        returncode = done.returncode
        status = "pass" if returncode == 0 and "SAT proof finished - no model found" in done.stdout else "fail_or_error"
    except subprocess.TimeoutExpired as exc:
        (out / "stdout.log").write_bytes(exc.stdout or b"")
        (out / "stderr.log").write_bytes(exc.stderr or b"")
        returncode, status = None, "timeout"
    top, source, wrapper = DESIGNS[args.candidate]
    mapped = ROOT / "runs/monolith-architecture-intelligence-v1/source-expansion/pulp-fifo-pair-v1/candidates" / args.candidate / "synthesis/mapped.v"
    result = {"protocol": "monolith-pulp-fifo-source-to-nangate45-reset-bounded-v2",
              "candidate": args.candidate, "status": status, "returncode": returncode,
              "elapsed_seconds": round(time.monotonic() - start, 3),
              "proof_scope": "Three-cycle source-to-original-mapped output miter with rst_n forced low at first step, then arbitrary; zero initial state for all formal flops. Bounded only.",
              "source_files": [{"path": p.relative_to(ROOT).as_posix(), "sha256": sha(p)} for p in (source, wrapper)],
              "mapped_netlist_sha256": sha(mapped), "liberty_sha256": sha(LIBERTY),
              "proof_script_sha256": sha(out / "proof.ys"),
              "previous_failure": "v1 miter found a model from unconstrained pre-reset startup state",
              "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/pulp-fifo-pair-v1/run_mapping_proof_v2.py " + args.candidate}
    (out / "result.json").write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("candidate", "status", "elapsed_seconds", "returncode")}, sort_keys=True))


if __name__ == "__main__":
    main()
