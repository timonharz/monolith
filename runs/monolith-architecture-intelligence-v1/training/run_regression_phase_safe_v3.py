#!/usr/bin/env python3
"""Run and receipt the full project pytest suite for the phase-safe update."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone


WORKSPACE = Path(__file__).resolve().parents[3]
OUTPUT = WORKSPACE / "runs/monolith-architecture-intelligence-v1/regression/phase-safe-harness-v3"


def main() -> int:
    if OUTPUT.exists():
        raise SystemExit(f"Refusing to overwrite regression receipt: {OUTPUT}")
    OUTPUT.mkdir(parents=True)
    command = [str(WORKSPACE / ".venv/bin/python"), "-m", "pytest", "-q"]
    started_utc = datetime.now(timezone.utc).isoformat()
    started = time.monotonic()
    process = subprocess.run(command, cwd=WORKSPACE, capture_output=True, text=True)
    elapsed = time.monotonic() - started
    stdout_path = OUTPUT / "stdout.log"
    stderr_path = OUTPUT / "stderr.log"
    stdout_path.write_text(process.stdout)
    stderr_path.write_text(process.stderr)
    version = subprocess.run([command[0], "--version"], cwd=WORKSPACE,
                             capture_output=True, text=True, check=True).stdout.strip()
    match = re.search(r"(\d+) passed(?:,\s*(\d+) skipped)?(?:,\s*(\d+) deselected)?", process.stdout)
    result = {
        "protocol": "monolith-v1-full-pytest-regression-v1",
        "started_utc": started_utc,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "command": "cd <workspace> && .venv/bin/python -m pytest -q",
        "python_version": version,
        "platform": platform.platform(),
        "return_code": process.returncode,
        "status": "pass" if process.returncode == 0 else "fail",
        "test_counts": ({
            "passed": int(match.group(1)),
            "skipped": int(match.group(2) or 0),
            "deselected": int(match.group(3) or 0),
        } if match else None),
        "elapsed_seconds": round(elapsed, 3),
        "stdout": {"path": str(stdout_path.relative_to(WORKSPACE)),
                   "sha256": hashlib.sha256(stdout_path.read_bytes()).hexdigest()},
        "stderr": {"path": str(stderr_path.relative_to(WORKSPACE)),
                   "sha256": hashlib.sha256(stderr_path.read_bytes()).hexdigest()},
    }
    result_path = OUTPUT / "result.json"
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": result["status"], "test_counts": result["test_counts"],
                      "elapsed_seconds": result["elapsed_seconds"],
                      "receipt": str(result_path.relative_to(WORKSPACE))},
                     indent=2, sort_keys=True))
    if process.stdout:
        print(process.stdout[-4000:])
    if process.stderr:
        print(process.stderr[-4000:], file=sys.stderr)
    return process.returncode


if __name__ == "__main__":
    raise SystemExit(main())
