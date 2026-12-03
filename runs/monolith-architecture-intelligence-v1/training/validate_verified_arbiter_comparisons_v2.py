#!/usr/bin/env python3
"""Reaudit frozen v1 and the v2 formal-harness and model replay overlay."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "runs/monolith-architecture-intelligence-v1"
PARENT = RUN / "dataset/verified-arbiter-comparisons-v1"
DATASET = RUN / "dataset/verified-arbiter-comparisons-v2"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parent_audit = PARENT / "quality-audit.json"
    frozen_parent_audit_sha = sha(parent_audit)
    command = [
        sys.executable,
        str(RUN / "training/validate_verified_arbiter_comparisons_v1.py"),
    ]
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    if completed.returncode != 0 or sha(parent_audit) != frozen_parent_audit_sha:
        raise ValueError(f"Frozen v1 reaudit failed or changed: {completed.stderr}")
    checks = []

    def artifact(reference: dict, label: str) -> Path:
        path = (ROOT / reference["path"]).resolve()
        path.relative_to(ROOT)
        if sha(path) != reference["sha256"]:
            raise ValueError(f"Hash mismatch: {label}: {path}")
        checks.append(label)
        return path

    manifest = json.loads((DATASET / "manifest.json").read_text())
    if manifest["dataset_id"] != "verified-arbiter-comparisons-v2":
        raise ValueError("Wrong dataset")
    artifact(manifest["builder"], "builder")
    artifact(manifest["formal_replay_builder"], "replay_builder")
    parent_files = {Path(item["path"]).name: artifact(item, "parent")
                    for item in manifest["parent_artifacts"]}
    if set(parent_files) != {
        "manifest.json", "comparisons.jsonl", "summary.json", "quality-audit.json"
    }:
        raise ValueError("Incomplete frozen parent inventory")
    replay_path = artifact(manifest["formal_replay"], "formal_replay")
    records_path = artifact(manifest["records"], "records")
    summary_path = artifact(manifest["summary"], "summary")
    row = json.loads(records_path.read_text())
    parent_row = json.loads((PARENT / "comparisons.jsonl").read_text())
    if row.pop("formal_replay") != manifest["formal_replay"] or row != parent_row:
        raise ValueError("v2 changed a frozen label or provenance field")
    replay = json.loads(replay_path.read_text())
    if replay["status"] != "all_models_byte_identical":
        raise ValueError("Formal replay failed")
    artifact(replay["tool"], "formal_tool")
    expected = {"pair", "protocol", "cover", "mutant",
                "ppc_source_to_map", "tree_source_to_map"}
    if set(replay["jobs"]) != expected:
        raise ValueError("Formal replay did not cover all proofs")
    for label, job in replay["jobs"].items():
        status = "fail" if label == "mutant" else "pass"
        if job["expected_status"] != status or job["observed_status"] != status:
            raise ValueError(f"Unexpected replay status: {label}")
        original_status = artifact(job["original_status"], f"{label}:original_status")
        replay_status = artifact(job["replay_status"], f"{label}:replay_status")
        if (original_status.read_text().split()[0].lower() != status or
                replay_status.read_text().split()[0].lower() != status):
            raise ValueError(f"Status file contradicts receipt: {label}")
        original_model = artifact(job["original_model"], f"{label}:original_model")
        replay_model = artifact(job["replay_model"], f"{label}:replay_model")
        if sha(original_model) != sha(replay_model):
            raise ValueError(f"Replayed formal model differs: {label}")
        if job["original_aig"] is not None:
            original_aig = artifact(job["original_aig"], f"{label}:original_aig")
            replay_aig = artifact(job["replay_aig"], f"{label}:replay_aig")
            if sha(original_aig) != sha(replay_aig) or job["aig_byte_identical"] is not True:
                raise ValueError(f"Replayed AIG differs: {label}")
        for material in job["material_refs"]:
            artifact(material, f"{label}:material")
        for key in ("original_config", "replay_config",
                    "original_design_script", "replay_design_script", "replay_log"):
            artifact(job[key], f"{label}:{key}")
        checks.append(f"{label}:byte_identical_formal_replay")
    summary = json.loads(summary_path.read_text())
    if (summary["dataset_id"] != "verified-arbiter-comparisons-v2" or
            summary["record_count"] != 1 or summary["candidate_count"] != 2 or
            summary["training_ready"] is not False or
            summary["formal_replay"] != manifest["formal_replay"] or
            any(summary[key] != 0 for key in (
                "latency_labels", "throughput_labels", "power_labels"
            ))):
        raise ValueError("v2 summary overstates training or metric coverage")
    audit = {
        "schema_version": "monolith-verified-arbiter-quality-audit-v2",
        "status": "passed",
        "parent_checks_passed": json.loads(parent_audit.read_text())["checks_passed"],
        "new_checks_passed": len(checks),
        "checks_failed": 0,
        "record_count": 1,
        "formal_replay_jobs": len(replay["jobs"]),
        "training_ready": False,
        "claim_limit": summary["claim_limit"],
    }
    output = DATASET / "quality-audit.json"
    body = json.dumps(audit, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if output.exists() and output.read_text() != body:
        raise FileExistsError("Refusing to overwrite changed v2 audit")
    output.write_text(body)
    print(json.dumps(audit, sort_keys=True))


if __name__ == "__main__":
    main()
