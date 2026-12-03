#!/usr/bin/env python3
"""Restore one PicoRV32 pair after a complete inductive source-to-map proof."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "runs/monolith-architecture-intelligence-v1/dataset"
V8 = BASE / "verified-architecture-comparisons-v8"
OUT = BASE / "verified-architecture-comparisons-v9"
BUILDER = Path(__file__).resolve()
PROOF = ROOT / "runs/monolith-architecture-intelligence-v1/source-expansion/picorv32-mul-source-outcomes-v1/source-to-mapped-eqy-v4/qualification-v1.json"
RESTORED_ID = "picorv32__pcpi_shared_vs_fast_multiplier"
SHARED_ID = "picorv32__picorv32_pcpi_mul"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ref(path: Path) -> dict[str, str]:
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)}


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def canonical_lines(values: list[dict]) -> str:
    return "".join(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
                   for value in values)


def save(path: Path, content: str) -> None:
    if path.exists():
        if path.read_text() != content:
            raise FileExistsError(f"Refusing to overwrite an existing dataset artifact: {path}")
    else:
        path.write_text(content)


def main() -> None:
    if not OUT.exists():
        OUT.mkdir(parents=True)
    parent_audit = json.loads((V8 / "quality-audit-depth-v2.json").read_text())
    if parent_audit["status"] != "passed_with_quarantine":
        raise ValueError("The v8 response-depth quarantine has not passed")
    proof = json.loads(PROOF.read_text())
    if (proof["status"] != "pass" or proof["partition_count"] != proof["partition_pass_count"] or
            set(proof["top_outputs_checked"]) != {"pcpi_wr", "pcpi_rd", "pcpi_wait", "pcpi_ready"}):
        raise ValueError("Complete inductive source-to-map evidence is required")
    admitted = rows(V8 / "comparisons.jsonl")
    quarantine = rows(V8 / "quarantined-comparisons.jsonl")
    if len(admitted) != 4 or len(quarantine) != 4:
        raise ValueError("Unexpected v8 parent counts")
    old_entry = next((entry for entry in quarantine if entry["comparison_id"] == RESTORED_ID), None)
    if old_entry is None:
        raise ValueError("Missing frozen PicoRV32 shared-versus-fast comparison")
    new_row = copy.deepcopy(old_entry["frozen_v7_record"])
    shared = next((candidate for candidate in new_row["candidates"] if candidate["candidate_id"] == SHARED_ID), None)
    if shared is None:
        raise ValueError("PicoRV32 shared multiplier candidate missing")
    old_mapping = shared["verification"]["source_to_mapped"]
    if old_mapping["receipt"]["sha256"] != proof["frozen_two_cycle_receipt"]["sha256"]:
        raise ValueError("New proof does not identify the quarantined historical mapping receipt")
    shared["verification"]["source_to_mapped"] = {
        "status": "pass",
        "receipt": {"kind": "partitioned_inductive_source_to_mapped_proof", **ref(PROOF)},
        "scope": proof["proof_scope"],
        "prior_bounded_receipt": old_mapping["receipt"],
    }
    new_row["scope"] = (
        "Same pinned PicoRV32 source file and four-op RV32M PCPI contract. Each architecture "
        "passes 512 deterministic finite vectors with an independent Python oracle and "
        "stable-valid-until-ready requests. The shared multiplier has complete partitioned "
        "source-to-mapped temporal-induction equivalence after reset; the fast multiplier "
        "retains its response-reaching two-cycle bounded source-to-map check. Both have "
        "clean, matched pre-layout Nangate45 timing. Functional ISA correctness is finite, "
        "not formally proved without bound."
    )
    new_rows = admitted + [new_row]
    new_quarantine = [entry for entry in quarantine if entry["comparison_id"] != RESTORED_ID]
    if len(new_quarantine) != 3 or len({row["comparison_id"] for row in new_rows}) != 5:
        raise ValueError("Restoration altered unexpected comparison records")
    records_path = OUT / "comparisons.jsonl"
    quarantine_path = OUT / "quarantined-comparisons.jsonl"
    save(records_path, canonical_lines(new_rows))
    save(quarantine_path, canonical_lines(new_quarantine))
    authentic = [row for row in new_rows if row["provenance_tier"].startswith("A_")]
    families = sorted({family for row in authentic for family in row["source_family_identity"]})
    task_groups = sorted({row["functional_task_group"] for row in authentic})
    summary = {
        "schema_version": "monolith-verified-architecture-comparison-dataset-v1",
        "dataset_id": "verified-architecture-comparisons-v9",
        "status": "complete_with_inductive_proof_restoration_and_quarantine",
        "record_count": len(new_rows),
        "authentic_pair_count": len(authentic),
        "generated_diagnostic_pair_count": len(new_rows) - len(authentic),
        "quarantined_authentic_pair_count": len(new_quarantine),
        "inductively_requalified_pair_ids": [RESTORED_ID],
        "authentic_source_families": families,
        "authentic_source_family_count": len(families),
        "distinct_authentic_architectures": len({candidate["candidate_id"] for row in authentic for candidate in row["candidates"]}),
        "authentic_functional_task_groups": task_groups,
        "authentic_functional_task_group_count": len(task_groups),
        "training_ready": False,
        "training_readiness_reason": "Four authentic pairs across three functional tasks remain below the predeclared ten-pair/five-task gate; three historical matrix pairs remain quarantined for response-depth mapping proof.",
        "training_split_policy": "No supervised fit or held-out claim. Future splits must group jointly by functional task and source family; the PicoRV32 architecture comparisons share a source-family boundary.",
        "pareto_labels_preserve_objectives": True,
        "no_power_labels": True,
        "physical_or_silicon_ppa_claims": False,
        "qualification_note": "The restored shared multiplier has complete, reset-initialized partitioned temporal-induction source-to-map equivalence. Other admitted bounded proofs meet necessary response depth but are not unbounded. Functional workloads remain finite.",
        "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/build_verified_architecture_comparisons_v9.py && ./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/validate_verified_architecture_comparisons_v3.py",
    }
    summary_path = OUT / "summary.json"
    save(summary_path, json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
    manifest = {
        "schema_version": "monolith-verified-architecture-comparison-dataset-v1",
        "dataset_id": summary["dataset_id"],
        "builder_path": BUILDER.relative_to(ROOT).as_posix(),
        "builder_sha256": sha(BUILDER),
        "records_path": records_path.relative_to(ROOT).as_posix(),
        "records_sha256": sha(records_path),
        "summary_path": summary_path.relative_to(ROOT).as_posix(),
        "summary_sha256": sha(summary_path),
        "quarantine_path": quarantine_path.relative_to(ROOT).as_posix(),
        "quarantine_sha256": sha(quarantine_path),
        "record_count": len(new_rows),
        "parent_artifacts": [ref(V8 / name) for name in
                             ("manifest.json", "summary.json", "comparisons.jsonl", "quarantined-comparisons.jsonl", "quality-audit-depth-v2.json")]
                            + [ref(PROOF)],
        "functional_task_group_rule": "Use each qualified row's explicit functional_task_group. Source-family split groups are a separate anti-leakage constraint.",
    }
    save(OUT / "manifest.json", json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({key: summary[key] for key in ("dataset_id", "authentic_pair_count",
                      "authentic_functional_task_group_count", "quarantined_authentic_pair_count",
                      "training_ready")}, indent=2))


if __name__ == "__main__":
    main()
