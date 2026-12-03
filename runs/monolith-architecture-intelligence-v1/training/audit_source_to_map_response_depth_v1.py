#!/usr/bin/env python3
"""Audit whether each frozen bounded mapping check can reach a measured response."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
DATASET = ROOT / "runs/monolith-architecture-intelligence-v1/dataset/verified-architecture-comparisons-v7"
OUT = ROOT / "runs/monolith-architecture-intelligence-v1/dataset/response-depth-audit-v1.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def artifact(path: Path) -> dict[str, str]:
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)}


def rooted(value: str) -> Path:
    path = Path(value)
    path = path if path.is_absolute() else ROOT / path
    path = path.resolve()
    path.relative_to(ROOT)
    return path


def proof_script(receipt_path: Path) -> tuple[Path, dict | None]:
    receipt = json.loads(receipt_path.read_text()) if receipt_path.suffix == ".json" else None
    if receipt is None:
        return receipt_path.parent / "equivalence.ys", None
    reference = receipt.get("script") or receipt.get("yosys_script")
    if isinstance(reference, dict):
        script = rooted(reference["path"])
        if sha(script) != reference["sha256"]:
            raise ValueError(f"Proof script hash differs from receipt: {script}")
    elif isinstance(reference, str):
        script = rooted(reference)
        expected = receipt.get("yosys_script_sha256") or receipt.get("script_sha256")
        if expected and sha(script) != expected:
            raise ValueError(f"Proof script hash differs from receipt: {script}")
    else:
        script = receipt_path.parent / "equivalence.ys"
    if receipt.get("status") != "pass":
        raise ValueError(f"Frozen comparison cites a nonpassing mapping receipt: {receipt_path}")
    return script, receipt


def audit_candidate(candidate: dict) -> dict:
    ref = candidate["verification"]["source_to_mapped"]["receipt"]
    receipt_path = rooted(ref["path"])
    if sha(receipt_path) != ref["sha256"]:
        raise ValueError(f"Proof receipt hash differs from dataset: {receipt_path}")
    script_path, receipt = proof_script(receipt_path)
    script = script_path.read_text()
    commands = re.findall(r"(?m)^\s*sat\s+([^\n]+)", script)
    if len(commands) != 1 or "-prove-asserts" not in commands[0] or "-verify" not in commands[0]:
        raise ValueError(f"Expected exactly one asserting bounded SAT command: {script_path}")
    match = re.search(r"-seq\s+(\d+)", commands[0])
    if match is None:
        raise ValueError(f"Mapping check lacks sequence depth: {script_path}")
    depth = int(match.group(1))
    if "miter -equiv -make_assert" not in script:
        raise ValueError(f"Mapping check lacks asserted equivalence miter: {script_path}")
    explicit_reset = bool(re.search(r"-set-at\s+1\s+in_\w*(?:rst|reset)\w*\s+0\b", commands[0]))
    latency = candidate["performance"]["mean_latency_cycles"]
    if not isinstance(latency, (int, float)) or not math.isfinite(latency) or latency <= 0:
        raise ValueError(f"Invalid measured latency for {candidate['candidate_id']}")
    earliest_response_step = 1 + math.ceil(latency) + int(explicit_reset)
    depth_sufficient = depth >= earliest_response_step
    return {
        "candidate_id": candidate["candidate_id"],
        "measured_latency_cycles": latency,
        "bounded_sat_depth_cycles": depth,
        "explicit_first_step_reset": explicit_reset,
        "earliest_response_step_under_first_possible_request": earliest_response_step,
        "response_depth_necessary_condition_met": depth_sufficient,
        "mapping_receipt": artifact(receipt_path),
        "proof_script": artifact(script_path),
        "interpretation": "Depth is a necessary lower bound for response coverage, not proof that a legal transaction was forced or that equivalence holds without bound.",
    }


def main() -> None:
    records_path = DATASET / "comparisons.jsonl"
    rows = [json.loads(line) for line in records_path.read_text().splitlines() if line.strip()]
    findings = []
    for row in rows:
        if not row["provenance_tier"].startswith("A_"):
            continue
        candidates = [audit_candidate(candidate) for candidate in row["candidates"]]
        eligible = all(candidate["response_depth_necessary_condition_met"] for candidate in candidates)
        findings.append({
            "comparison_id": row["comparison_id"],
            "candidate_findings": candidates,
            "response_depth_necessary_condition_met": eligible,
            "proposed_v8_disposition": "retain_bounded_mapping_tier" if eligible else "defer_until_response_depth_mapping_proof",
        })
    retained = [row["comparison_id"] for row in findings if row["response_depth_necessary_condition_met"]]
    deferred = [row["comparison_id"] for row in findings if not row["response_depth_necessary_condition_met"]]
    result = {
        "schema_version": "monolith-source-to-map-response-depth-audit-v1",
        "status": "completed_with_depth_failures" if deferred else "completed",
        "source_dataset": artifact(records_path),
        "source_manifest": artifact(DATASET / "manifest.json"),
        "authentic_pair_count": len(findings),
        "necessary_depth_met_pair_count": len(retained),
        "necessary_depth_failed_pair_count": len(deferred),
        "retained_comparison_ids": retained,
        "deferred_comparison_ids": deferred,
        "findings": findings,
        "policy": "For a bounded top-output miter, at least one request must be able to enter at the first non-reset step and the measured response must fit inside the SAT horizon. Require depth >= 1 + ceil(measured latency cycles) + one explicit initial reset step, if present. This is necessary but not sufficient for transaction-level coverage.",
        "claim_limit": "No rows are called unbounded proofs. Passing this audit does not establish that the proof script forces a legal request; finite functional simulation remains separate evidence. Failed rows must not be used as qualified performance-ranking labels.",
    }
    if OUT.exists():
        if json.loads(OUT.read_text()) != result:
            raise FileExistsError(f"Refusing to overwrite an existing response-depth audit: {OUT}")
    else:
        OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: result[key] for key in ("status", "authentic_pair_count",
                      "necessary_depth_met_pair_count", "necessary_depth_failed_pair_count",
                      "retained_comparison_ids", "deferred_comparison_ids")}, indent=2))


if __name__ == "__main__":
    main()
