#!/usr/bin/env python3
"""Correct a wrapper's fail/timeout classification without altering its receipt."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[4]
BASE = Path(__file__).resolve().parent
PRIOR = BASE / "fast-final-map-miter-v1"
OUT = BASE / "fast-final-map-classification-v2"


def ref(path: Path) -> dict[str, str]:
    return {"path": path.relative_to(ROOT).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    prior = json.loads((PRIOR / "result.json").read_text())
    status_path = PRIOR / "proof/status"
    log_path = PRIOR / "proof/logfile.txt"
    status = status_path.read_text().split()[0]
    log = log_path.read_text()
    if (prior["status"] != "fail" or prior["proof_status"] != "TIMEOUT" or
            status != "TIMEOUT" or "DONE (TIMEOUT, rc=8)" not in log or
            "did not produce any traces" not in log or
            (PRIOR / "proof/engine_0/trace.vcd").exists()):
        raise ValueError("The historical attempt is not a trace-free tool timeout")
    proof_outputs = sorted({int(x) for x in re.findall(r"Proved output (\d+)", log)})
    if proof_outputs != [0, 1]:
        raise ValueError("Unexpected PDR partial-output report")
    for key in ("source", "final_map", "liberty", "filelist", "miter", "config", "log"):
        reference = prior[key]
        if ref(ROOT / reference["path"]) != reference:
            raise ValueError(f"Frozen proof input changed: {key}")
    result = {
        "schema_version": "monolith-picorv32-fast-final-map-proof-classification-v2",
        "status": "timeout_no_counterexample",
        "formal_admission": False,
        "dataset_admission": False,
        "historical_wrapper_status": "fail",
        "authoritative_sby_status": "TIMEOUT",
        "elapsed_seconds": prior["elapsed_seconds"],
        "sby_timeout_seconds": 600,
        "proved_pdr_output_indices": proof_outputs,
        "unproved_output_claim": "The complete multi-output miter did not pass; PDR's partial output indices are not promoted to source-to-map equivalence claims.",
        "counterexample_observed": False,
        "classification_reason": "The attempt wrapper treated every non-PASS SBY exit as fail, but SBY explicitly ended with TIMEOUT and produced no trace. This is inconclusive, not a proof failure or counterexample.",
        "historical_attempt": ref(PRIOR / "result.json"),
        "sby_status": ref(status_path),
        "sby_log": ref(log_path),
        "source": prior["source"],
        "final_timed_map": prior["final_map"],
        "reproduction_command": f"./.venv/bin/python {Path(__file__).relative_to(ROOT)}",
    }
    OUT.mkdir(parents=True)
    (OUT / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: result[key] for key in
                      ("status", "formal_admission", "counterexample_observed", "proved_pdr_output_indices")},
                     sort_keys=True))


if __name__ == "__main__":
    main()
