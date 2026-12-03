#!/usr/bin/env python3
"""Validate v8's depth gate, quarantine, and inherited provenance checks."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from audit_source_to_map_response_depth_v1 import audit_candidate


ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "runs/monolith-architecture-intelligence-v1/dataset"
V7 = BASE / "verified-architecture-comparisons-v7"
V8 = BASE / "verified-architecture-comparisons-v8"
AUDIT = BASE / "response-depth-audit-v1.json"
OLD_VALIDATOR = Path(__file__).with_name("validate_verified_architecture_comparisons_v1.py")
OUT = V8 / "quality-audit-depth-v2.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    manifest = json.loads((V8 / "manifest.json").read_text())
    audit = json.loads(AUDIT.read_text())
    v7_rows = rows(V7 / "comparisons.jsonl")
    admitted = rows(V8 / "comparisons.jsonl")
    quarantined = rows(V8 / "quarantined-comparisons.jsonl")
    if manifest["records_sha256"] != sha(V8 / "comparisons.jsonl"):
        raise ValueError("Admitted v8 record hash mismatch")
    if manifest["quarantine_sha256"] != sha(V8 / "quarantined-comparisons.jsonl"):
        raise ValueError("Quarantine record hash mismatch")
    if audit["source_dataset"]["sha256"] != sha(V7 / "comparisons.jsonl"):
        raise ValueError("Depth audit does not pin the current v7 data")
    parent_map = {row["comparison_id"]: row for row in v7_rows}
    retained = set(audit["retained_comparison_ids"])
    deferred = set(audit["deferred_comparison_ids"])
    finding_map = {row["comparison_id"]: row for row in audit["findings"]}
    authentic = [row for row in admitted if row["provenance_tier"].startswith("A_")]
    if {row["comparison_id"] for row in authentic} != retained:
        raise ValueError("V8 authentic admissions differ from depth-retained IDs")
    if {row["comparison_id"] for row in quarantined} != deferred:
        raise ValueError("V8 quarantine differs from depth-deferred IDs")
    for row in admitted:
        if row != parent_map[row["comparison_id"]]:
            raise ValueError(f"V8 altered a frozen v7 row: {row['comparison_id']}")
        if row["provenance_tier"].startswith("A_"):
            checked = [audit_candidate(candidate) for candidate in row["candidates"]]
            if checked != finding_map[row["comparison_id"]]["candidate_findings"]:
                raise ValueError(f"Recomputed depth evidence differs: {row['comparison_id']}")
            if not all(candidate["response_depth_necessary_condition_met"] for candidate in checked):
                raise ValueError(f"Response-depth failure admitted to ranking labels: {row['comparison_id']}")
    for entry in quarantined:
        key = entry["comparison_id"]
        if entry["frozen_v7_record"] != parent_map[key]:
            raise ValueError(f"Quarantine altered a frozen v7 row: {key}")
        if entry["response_depth_finding"] != finding_map[key] or entry["response_depth_finding"]["response_depth_necessary_condition_met"]:
            raise ValueError(f"Quarantine finding disagrees with depth audit: {key}")
    command = [sys.executable, str(OLD_VALIDATOR), "--dataset", str(V8.relative_to(ROOT))]
    proc = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        raise ValueError(f"Inherited provenance/timing validator failed: {proc.stdout}{proc.stderr}")
    inherited = json.loads((V8 / "quality-audit.json").read_text())
    if inherited["status"] != "passed" or inherited["authentic_pair_count"] != len(authentic):
        raise ValueError("Inherited quality audit is inconsistent")
    result = {
        "schema_version": "monolith-verified-comparison-quality-audit-depth-v2",
        "status": "passed_with_quarantine",
        "admitted_authentic_pair_count": len(authentic),
        "quarantined_authentic_pair_count": len(quarantined),
        "generated_diagnostic_pair_count": len(admitted) - len(authentic),
        "response_depth_rechecked_candidate_count": sum(len(row["candidates"]) for row in authentic),
        "inherited_provenance_checks_passed": inherited["checks_passed"],
        "depth_audit_sha256": sha(AUDIT),
        "admitted_records_sha256": sha(V8 / "comparisons.jsonl"),
        "quarantined_records_sha256": sha(V8 / "quarantined-comparisons.jsonl"),
        "inherited_audit_sha256": sha(V8 / "quality-audit.json"),
        "claim_limit": "Response-depth is a necessary, not sufficient, condition for a bounded SAT check to exercise a legal transaction. No unbounded proof or learned generalization is claimed.",
        "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/validate_verified_architecture_comparisons_v2.py",
    }
    if OUT.exists():
        if json.loads(OUT.read_text()) != result:
            raise FileExistsError(f"Refusing to overwrite an existing depth audit: {OUT}")
    else:
        OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: result[key] for key in ("status", "admitted_authentic_pair_count",
                      "quarantined_authentic_pair_count", "response_depth_rechecked_candidate_count",
                      "inherited_provenance_checks_passed")}, indent=2))


if __name__ == "__main__":
    main()
