#!/usr/bin/env python3
"""Record why the provisional v9 Pico pair is not qualified for training."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from audit_source_to_map_response_depth_v1 import audit_candidate


ROOT = Path(__file__).resolve().parents[3]
TRACK = ROOT / "runs/monolith-architecture-intelligence-v1"
V8 = TRACK / "dataset/verified-architecture-comparisons-v8"
V9 = TRACK / "dataset/verified-architecture-comparisons-v9"
SOURCE = TRACK / "source-expansion/picorv32-mul-source-outcomes-v1"
OUT = V9 / "qualification-failure-v1.json"
SHARED_ID = "picorv32__picorv32_pcpi_mul"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ref(path: Path) -> dict[str, str]:
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)}


def main() -> None:
    rows = [json.loads(line) for line in (V9 / "comparisons.jsonl").read_text().splitlines() if line.strip()]
    row = next(item for item in rows if item["comparison_id"] == "picorv32__pcpi_shared_vs_fast_multiplier")
    shared = next(candidate for candidate in row["candidates"] if candidate["candidate_id"] == SHARED_ID)
    fast = next(candidate for candidate in row["candidates"] if candidate["candidate_id"] != SHARED_ID)
    shared_proof_path = SOURCE / "source-to-mapped-eqy-v4/qualification-v1.json"
    shared_proof = json.loads(shared_proof_path.read_text())
    if (shared_proof["status"] != "pass" or
            shared["verification"]["source_to_mapped"]["receipt"]["sha256"] != sha(shared_proof_path)):
        raise ValueError("The provisional row does not cite the passing shared-multiplier proof")
    fast_depth = audit_candidate(fast)
    if fast_depth["response_depth_necessary_condition_met"]:
        raise ValueError("V9 no longer has the expected fast-multiplier depth failure")
    attempts = []
    for location in ("fast-source-to-mapped-eqy-v1", "fast-source-to-mapped-eqy-v2",
                     "fast-response-depth-sat-v1"):
        path = SOURCE / location / "result.json"
        receipt = json.loads(path.read_text())
        attempts.append({"method": location, "status": receipt["status"],
                         "elapsed_seconds": receipt["elapsed_seconds"], "receipt": ref(path)})
    if any(item["status"] == "pass" for item in attempts):
        raise ValueError("A later fast proof passed; investigate rather than freeze a failure audit")
    result = {
        "schema_version": "monolith-v9-restoration-failure-audit-v1",
        "status": "not_admitted_fast_candidate_mapping_unresolved",
        "dataset_candidate": ref(V9 / "manifest.json"),
        "qualified_dataset_remains": ref(V8 / "quality-audit-depth-v2.json"),
        "comparison_id": row["comparison_id"],
        "shared_candidate_id": SHARED_ID,
        "shared_mapping_qualification": ref(shared_proof_path),
        "shared_partition_pass_count": shared_proof["partition_pass_count"],
        "fast_candidate_id": fast["candidate_id"],
        "fast_response_depth_finding": fast_depth,
        "fast_followup_attempts": attempts,
        "reason": "The provisional v9 row changed the shared multiplier mapping proof, but retained the fast multiplier's two-cycle SAT receipt. Its measured response requires at least three SAT steps from the earliest request. A default EQY attempt failed, a grouped EQY multiplier partition timed out, and a direct three-step SAT attempt timed out. No response-reaching fast mapping proof passed.",
        "label_eligible": False,
        "training_eligible": False,
        "claim_limit": "The shared multiplier's inductive source-to-map proof is valid as a standalone outcome. The pair is not a qualified training comparison. V8 remains the latest validated comparison dataset; v9 is a preserved failed admission attempt.",
        "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/audit_v9_restoration_failure_v1.py",
    }
    payload = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if OUT.exists():
        if OUT.read_text() != payload:
            raise FileExistsError(f"Refusing to overwrite an existing v9 failure audit: {OUT}")
    else:
        OUT.write_text(payload)
    print(json.dumps({key: result[key] for key in ("status", "comparison_id", "label_eligible",
                      "shared_partition_pass_count", "fast_followup_attempts")}, indent=2))


if __name__ == "__main__":
    main()
