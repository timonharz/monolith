#!/usr/bin/env python3
"""Validate the new repaired-source tier against frozen v13 and live receipts."""

from __future__ import annotations

import json
import math
from pathlib import Path

from validate_verified_architecture_comparisons_v1 import (
    better, canonical_sha, check_artifact, expected_front, rooted, sha, validate_candidate,
)


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "runs/monolith-architecture-intelligence-v1"
PARENT = RUN / "dataset/verified-architecture-comparisons-v13"
DATASET = RUN / "dataset/verified-architecture-comparisons-v14"
TIER = "B_verified_nonarchitectural_source_repair"


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def checked_ref(reference: dict, label: str, checks: list[dict]) -> Path:
    check_artifact(reference, label, checks)
    return rooted(reference["path"])


def main() -> None:
    checks: list[dict] = []
    manifest = load(DATASET / "manifest.json")
    if manifest["dataset_id"] != "verified-architecture-comparisons-v14":
        raise ValueError("Wrong dataset manifest")
    if sha(rooted(manifest["builder_path"])) != manifest["builder_sha256"]:
        raise ValueError("Builder source changed after dataset creation")
    for key in ("records", "summary", "quarantine"):
        if sha(rooted(manifest[f"{key}_path"])) != manifest[f"{key}_sha256"]:
            raise ValueError(f"Dataset {key} hash mismatch")
    for artifact in manifest["parent_artifacts"]:
        checked_ref(artifact, f"parent:{artifact['path']}", checks)
    for name in ("quality-audit.json", "quality-audit-v13.json"):
        audit = load(PARENT / name)
        if audit["status"] != "passed" or audit["checks_failed"] != 0:
            raise ValueError(f"Frozen v13 audit failed: {name}")
    prior = rows(PARENT / "comparisons.jsonl")
    current = rows(DATASET / "comparisons.jsonl")
    if current[:len(prior)] != prior or len(prior) != 7 or len(current) != 8:
        raise ValueError("V14 did not preserve all seven parent records exactly")
    if (DATASET / "quarantined-comparisons.jsonl").read_bytes() != (PARENT / "quarantined-comparisons.jsonl").read_bytes():
        raise ValueError("Frozen quarantine changed")
    row = current[-1]
    if row["comparison_id"] != "anthony__bgordeev__u8_running_mac_mod256" or \
       row["provenance_tier"] != TIER or row["training_eligible"] or not row["label_eligible"] or \
       row["data_split"] != "deferred_family_holdout" or len(row["candidates"]) != 2:
        raise ValueError("MAC row status, tier, split or candidate count invalid")
    if row["functional_contract"]["sha256"] != canonical_sha(row["functional_contract"]["definition"]):
        raise ValueError("Functional contract changed")
    contract = load(checked_ref(row["functional_contract"]["receipt"], "contract", checks))
    if row["functional_contract"]["sha256"] != contract["sha256"]:
        raise ValueError("Functional contract receipt disagrees")
    candidate_families = {item["source_family"] for item in row["candidates"]}
    if candidate_families != set(row["source_family_identity"]) or \
       candidate_families & set(load(PARENT / "summary.json")["authentic_source_families"]):
        raise ValueError("MAC families leak into prior authentic components")
    qualification_path = row["candidates"][0]["outcome_artifact"]
    qual = load(checked_ref(qualification_path, "mac:qualification", checks))
    if qual["status"] != "qualified_repaired_source_bounded_mapping_and_finite":
        raise ValueError("MAC comparison qualification failed")
    source_sim = load(checked_ref(qual["evidence"]["source_oracle"], "mac:source_oracle", checks))
    mapped_sim = load(checked_ref(qual["evidence"]["mapped_oracle"], "mac:mapped_oracle", checks))
    if source_sim["status"] != "pass" or mapped_sim["status"] != "pass" or \
       source_sim["metrics"] != mapped_sim["metrics"]:
        raise ValueError("Source/final-map oracle mismatch")
    # Separate tier B is checked directly while the parent tier A/D audit remains frozen.
    for candidate in row["candidates"]:
        validate_candidate(candidate, TIER, checks, {})
        name = "anthony" if "anthony" in candidate["source_family"] else "bgordeev"
        q = qual["candidates"][name]
        if candidate["candidate_id"] != q["candidate_id"]:
            raise ValueError("Candidate differs from qualification")
        for field in ("elaboration", "synthesis", "source_to_spec", "mapped_repair_equivalence", "mapped_netlist"):
            checked_ref(q[field], f"{name}:{field}", checks)
        spec = load(checked_ref(candidate["verification"]["source_to_spec"]["receipt"], f"{name}:source_spec", checks))
        mapped = load(checked_ref(candidate["verification"]["source_to_mapped"]["receipt"], f"{name}:source_map", checks))
        fix = load(checked_ref(candidate["verification"]["postmap_hold_repair"]["equivalence_receipt"], f"{name}:map_repair", checks))
        timing = load(checked_ref(candidate["timing"]["timing_receipt"], f"{name}:timing", checks))
        if spec["status"] != "pass" or mapped["status"] != "pass" or fix["status"] != "pass" or \
           mapped["sequence_depth"] < q["latency_cycles"] + 1 or \
           timing["measurement_status"] != "measured" or timing["constraints_digest"] != qual["timing_policy_sha256"]:
            raise ValueError(f"Proof depth or final timing failed for {name}")
        if any(value != 0 for value in q["electrical_violations"].values()) or \
           q["setup_slack_ns"] < 0 or q["hold_slack_ns"] < 0:
            raise ValueError(f"Electrical/STA failure remains for {name}")
        if not math.isclose(candidate["performance"]["mapped_area_library_units_after_buffer_repair"],
                            q["area_library_units"], rel_tol=0, abs_tol=1e-10):
            raise ValueError("Area label differs from qualification")
        if name == "anthony":
            source_fix = load(checked_ref(candidate["verification"]["source_output_repair"]["receipt"],
                                          "anthony:source_output_repair", checks))
            if source_fix["status"] != "pass":
                raise ValueError("Anthony output repair not proved")
    objective_map = {
        "mapped_area_library_units": ("mapped_area_library_units_after_buffer_repair", "min"),
        "minimum_period_ns": ("minimum_period_ns", "min"),
        "mean_latency_ns": ("mean_latency_ns", "min"),
        "mean_initiation_interval_cycles": ("mean_initiation_interval_cycles", "min"),
        "mean_sustained_operations_per_second": ("mean_sustained_operations_per_second", "max"),
    }
    for objective, (field, direction) in objective_map.items():
        idx = better(row["candidates"][0]["performance"][field], row["candidates"][1]["performance"][field], direction)
        expected = None if idx is None else row["candidates"][idx]["candidate_id"]
        if row["objective_preferences"][objective]["preferred_candidate_id"] != expected:
            raise ValueError(f"Incorrect MAC preference label: {objective}")
    if expected_front(row["candidates"]) != row["pareto_front_area_period_latency_throughput"]:
        raise ValueError("MAC Pareto front mismatch")
    summary = load(DATASET / "summary.json")
    if summary["record_count"] != 8 or summary["authentic_pair_count"] != 6 or \
       summary["repaired_source_pair_count"] != 1 or summary["training_ready"] is not False or \
       summary["source_family_task_connected_component_count"] != 2 or \
       summary["qualified_source_family_task_component_count_including_repaired_tier"] != 3:
        raise ValueError("V14 summary or split gate is inaccurate")
    audit = {"schema_version": "monolith-verified-architecture-comparison-quality-audit-v14",
             "status": "passed", "comparison_count": 8, "authentic_pair_count": 6,
             "repaired_source_pair_count": 1, "generated_diagnostic_pair_count": 1,
             "inherited_checks": [226, 29], "new_checks_passed": len(checks), "checks_failed": 0,
             "training_ready": False, "checks": checks,
             "claim_limit": "The new repaired-source MAC tradeoff has pinned source and graph hashes, bounded symbolic and mapping checks, finite source/final-map oracles, and clean Nangate45 timing. It remains separate from six pure authentic pairs. No held-out learned-policy claim is supported."}
    path = DATASET / "quality-audit-v14.json"
    body = json.dumps(audit, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if path.exists() and path.read_text() != body:
        raise FileExistsError(f"Refusing to overwrite changed audit: {path}")
    if not path.exists():
        path.write_text(body)
    print(json.dumps({key: audit[key] for key in ("status", "comparison_count", "authentic_pair_count",
                      "repaired_source_pair_count", "new_checks_passed", "training_ready")}, sort_keys=True))


if __name__ == "__main__":
    main()
