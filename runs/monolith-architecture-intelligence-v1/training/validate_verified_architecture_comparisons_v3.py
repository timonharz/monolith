#!/usr/bin/env python3
"""Validate v9's inductive Pico restoration, quarantine, and inherited gates."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from audit_source_to_map_response_depth_v1 import audit_candidate


ROOT = Path(__file__).resolve().parents[3]
TRACK = ROOT / "runs/monolith-architecture-intelligence-v1"
BASE = TRACK / "dataset"
V8 = BASE / "verified-architecture-comparisons-v8"
V9 = BASE / "verified-architecture-comparisons-v9"
QUALIFIER = TRACK / "source-expansion/picorv32-mul-source-outcomes-v1/qualify_shared_mapping_eqy_v4.py"
PROOF = TRACK / "source-expansion/picorv32-mul-source-outcomes-v1/source-to-mapped-eqy-v4/qualification-v1.json"
V8_VALIDATOR = Path(__file__).with_name("validate_verified_architecture_comparisons_v2.py")
OLD_VALIDATOR = Path(__file__).with_name("validate_verified_architecture_comparisons_v1.py")
OUT = V9 / "quality-audit-inductive-v3.json"
RESTORED_ID = "picorv32__pcpi_shared_vs_fast_multiplier"
SHARED_ID = "picorv32__picorv32_pcpi_mul"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def check_command(script: Path, args: list[str] | None = None) -> None:
    command = [sys.executable, str(script), *(args or [])]
    proc = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        raise ValueError(f"Validation step failed {command}: {proc.stdout}{proc.stderr}")


def main() -> None:
    check_command(QUALIFIER)
    check_command(V8_VALIDATOR)
    check_command(OLD_VALIDATOR, ["--dataset", str(V9.relative_to(ROOT))])
    manifest = json.loads((V9 / "manifest.json").read_text())
    summary = json.loads((V9 / "summary.json").read_text())
    inherited = json.loads((V9 / "quality-audit.json").read_text())
    proof = json.loads(PROOF.read_text())
    if (manifest["records_sha256"] != sha(V9 / "comparisons.jsonl") or
            manifest["quarantine_sha256"] != sha(V9 / "quarantined-comparisons.jsonl") or
            manifest["summary_sha256"] != sha(V9 / "summary.json")):
        raise ValueError("V9 manifest does not pin records, quarantine and summary")
    if inherited["status"] != "passed" or inherited["authentic_pair_count"] != 4:
        raise ValueError("Inherited provenance/timing validator failed v9")
    parent = rows(V8 / "comparisons.jsonl")
    admitted = rows(V9 / "comparisons.jsonl")
    old_quarantine = rows(V8 / "quarantined-comparisons.jsonl")
    quarantine = rows(V9 / "quarantined-comparisons.jsonl")
    if admitted[:len(parent)] != parent:
        raise ValueError("V9 altered a previously admitted v8 record")
    if quarantine != [entry for entry in old_quarantine if entry["comparison_id"] != RESTORED_ID]:
        raise ValueError("V9 altered or dropped an unrelated quarantined record")
    old_entry = next(entry for entry in old_quarantine if entry["comparison_id"] == RESTORED_ID)
    restored = admitted[-1]
    if restored["comparison_id"] != RESTORED_ID or restored["functional_task_group"] != "rv32m_multiply_subset":
        raise ValueError("Restored comparison has wrong identity or functional task")
    old_row = copy.deepcopy(old_entry["frozen_v7_record"])
    old_shared = next(candidate for candidate in old_row["candidates"] if candidate["candidate_id"] == SHARED_ID)
    new_shared = next(candidate for candidate in restored["candidates"] if candidate["candidate_id"] == SHARED_ID)
    old_mapping = old_shared["verification"].pop("source_to_mapped")
    new_mapping = new_shared["verification"].pop("source_to_mapped")
    old_row.pop("scope")
    restored_without_claim = copy.deepcopy(restored)
    restored_without_claim.pop("scope")
    if restored_without_claim != old_row:
        raise ValueError("Restored comparison changed a metric, contract, source, timing, or other evidence")
    if (new_mapping["status"] != "pass" or
            new_mapping["receipt"]["sha256"] != sha(PROOF) or
            new_mapping["prior_bounded_receipt"] != old_mapping["receipt"] or
            new_mapping["scope"] != proof["proof_scope"]):
        raise ValueError("Restored mapping evidence does not match the inductive qualification")
    if "512 deterministic finite vectors" not in restored["scope"] or "temporal-induction" not in restored["scope"]:
        raise ValueError("Restored scope omits finite-functional or inductive-mapping limits")
    if (proof["status"] != "pass" or proof["partition_count"] != 7 or
            proof["partition_pass_count"] != 7 or
            set(proof["top_outputs_checked"]) != {"pcpi_wr", "pcpi_rd", "pcpi_wait", "pcpi_ready"}):
        raise ValueError("Complete PCPI inductive proof is missing")
    fast = next(candidate for candidate in restored["candidates"] if candidate["candidate_id"] != SHARED_ID)
    fast_depth = audit_candidate(fast)
    if not fast_depth["response_depth_necessary_condition_met"]:
        raise ValueError("Fast PicoRV32 multiplier proof cannot reach its response")
    authentic = [row for row in admitted if row["provenance_tier"].startswith("A_")]
    families = sorted({family for row in authentic for family in row["source_family_identity"]})
    tasks = sorted({row["functional_task_group"] for row in authentic})
    if (len(admitted) != summary["record_count"] or len(authentic) != summary["authentic_pair_count"] or
            len(quarantine) != summary["quarantined_authentic_pair_count"] or
            families != summary["authentic_source_families"] or tasks != summary["authentic_functional_task_groups"] or
            summary["training_ready"] is not False):
        raise ValueError("V9 summary conflicts with qualified record contents")
    result = {
        "schema_version": "monolith-verified-comparison-quality-audit-inductive-v3",
        "status": "passed_with_inductive_restoration_and_quarantine",
        "admitted_authentic_pair_count": len(authentic),
        "quarantined_authentic_pair_count": len(quarantine),
        "generated_diagnostic_pair_count": len(admitted) - len(authentic),
        "inductively_requalified_pair_ids": [RESTORED_ID],
        "inductive_partition_count": proof["partition_count"],
        "inductive_top_outputs_checked": proof["top_outputs_checked"],
        "restored_fast_candidate_response_depth_met": fast_depth["response_depth_necessary_condition_met"],
        "inherited_provenance_timing_checks_passed": inherited["checks_passed"],
        "proof_qualification_sha256": sha(PROOF),
        "parent_v8_depth_audit_sha256": sha(V8 / "quality-audit-depth-v2.json"),
        "admitted_records_sha256": sha(V9 / "comparisons.jsonl"),
        "quarantined_records_sha256": sha(V9 / "quarantined-comparisons.jsonl"),
        "inherited_audit_sha256": sha(V9 / "quality-audit.json"),
        "training_ready": False,
        "claim_limit": "The restored shared multiplier has inductive source-to-map equivalence under its reset model. Its RV32M behavior and transaction metrics remain finite-test evidence. Three matrix pairs still lack response-depth mapping proof, and four authentic pairs do not support generalization.",
        "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/validate_verified_architecture_comparisons_v3.py",
    }
    payload = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if OUT.exists():
        if OUT.read_text() != payload:
            raise FileExistsError(f"Refusing to overwrite an existing v9 audit: {OUT}")
    else:
        OUT.write_text(payload)
    print(json.dumps({key: result[key] for key in ("status", "admitted_authentic_pair_count",
                      "quarantined_authentic_pair_count", "inductive_partition_count",
                      "inherited_provenance_timing_checks_passed")}, indent=2))


if __name__ == "__main__":
    main()
