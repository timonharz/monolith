#!/usr/bin/env python3
"""Verify the source-to-map proof detects a corrupted mapped read bit."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

from run_hardware import ROOT, RUN, TOPS


SBY = ROOT / ".tools/oss-cad-suite-20261101/oss-cad-suite/bin/sby"


def ref(path: Path) -> dict[str, str]:
    return {"path": path.relative_to(ROOT).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", choices=sorted(TOPS))
    args = parser.parse_args()
    base = RUN / "candidates" / args.candidate
    original = base / "source-map-miter-v1"
    output = base / "source-map-mutant-v1"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    original_result = json.loads((original / "result.json").read_text())
    if original_result["status"] != "pass":
        raise ValueError("The unmodified source-to-map proof must pass first")
    output.mkdir(parents=True)
    for name in ("source-map-sources.f", "source-map-miter.sby"):
        shutil.copyfile(original / name, output / name)
    miter = (original / "source_map_miter.v").read_text()
    before = "assert (src_a == map_a);"
    after = "assert (src_a == (map_a ^ 32'h00000001));"
    if miter.count(before) != 1:
        raise ValueError("Expected exactly one mapped-read comparison")
    mutant = output / "source_map_miter.v"
    mutant.write_text(miter.replace(before, after))
    command = [str(SBY), "-d", "proof", "source-map-miter.sby"]
    started = time.monotonic()
    proc = subprocess.Popen(command, cwd=output, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, start_new_session=True)
    try:
        log_text, _ = proc.communicate(timeout=120)
        status_path = output / "proof/status"
        proof_status = status_path.read_text().split()[0] if status_path.exists() else None
        status = "expected_counterexample" if proof_status == "FAIL" else "unexpected_result"
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGTERM)
        log_text, _ = proc.communicate(timeout=10)
        proof_status = None
        status = "timeout"
    log = output / "sby.log"
    log.write_text(log_text)
    result = {
        "schema_version": "monolith-register-file-map-mutation-control-v1",
        "candidate": args.candidate,
        "status": status,
        "proof_status": proof_status,
        "return_code": proc.returncode,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "mutation": "Invert bit 0 of mapped read port A at the asserted comparison; every original source and mapped netlist byte remains identical.",
        "original_proof": ref(original / "result.json"),
        "original_miter": ref(original / "source_map_miter.v"),
        "mutant_miter": ref(mutant),
        "sby_config": ref(output / "source-map-miter.sby"),
        "source_filelist": ref(output / "source-map-sources.f"),
        "log": ref(log),
        "reproduction_command": f"./.venv/bin/python {Path(__file__).relative_to(ROOT)} {args.candidate}",
    }
    if (output / "proof/status").exists():
        result["proof_status_file"] = ref(output / "proof/status")
    (output / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: result[key] for key in ("candidate", "status", "proof_status", "elapsed_seconds")},
                     sort_keys=True))


if __name__ == "__main__":
    main()
