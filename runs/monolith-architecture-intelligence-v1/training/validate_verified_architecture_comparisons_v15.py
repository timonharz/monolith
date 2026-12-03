#!/usr/bin/env python3
"""Audit the unedited-source MAC supersession without double-counting v14."""

from __future__ import annotations

import json
import math
from pathlib import Path

from build_verified_architecture_comparisons_v10 import save
from validate_verified_architecture_comparisons_v1 import (
    better, canonical_sha, check_artifact, expected_front, rooted, sha, validate_candidate,
)


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "runs/monolith-architecture-intelligence-v1"
PARENT = RUN / "dataset/verified-architecture-comparisons-v14"
DATASET = RUN / "dataset/verified-architecture-comparisons-v15"
TIER = "A_authentic_open_source_same_spec_architecture_pair"


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def checked_ref(reference: dict, label: str, checks: list[dict]) -> Path:
    check_artifact(reference, label, checks)
    return rooted(reference["path"])


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    checks: list[dict] = []
    manifest = load(DATASET / "manifest.json")
    if manifest["dataset_id"] != "verified-architecture-comparisons-v15" or \
       sha(rooted(manifest["builder_path"])) != manifest["builder_sha256"]:
        raise ValueError("Wrong dataset or builder hash")
    for key in ("records", "summary", "quarantine"):
        if sha(rooted(manifest[f"{key}_path"])) != manifest[f"{key}_sha256"]:
            raise ValueError(f"Changed dataset {key}")
    for artifact in manifest["parent_artifacts"]:
        checked_ref(artifact, f"parent:{artifact['path']}", checks)
    if load(PARENT / "quality-audit-v14.json")["status"] != "passed":
        raise ValueError("Frozen v14 audit failed")
    prior = rows(PARENT / "comparisons.jsonl")
    current = rows(DATASET / "comparisons.jsonl")
    if len(prior) != len(current) or len(current) != 8 or current[:7] != prior[:7] or \
       prior[-1]["provenance_tier"] != "B_verified_nonarchitectural_source_repair" or \
       current[-1]["comparison_id"] != prior[-1]["comparison_id"] or \
       len({r["comparison_id"] for r in current}) != 8:
        raise ValueError("Historical rows changed or the MAC pair was double-counted")
    if (DATASET / "quarantined-comparisons.jsonl").read_bytes() != \
       (PARENT / "quarantined-comparisons.jsonl").read_bytes():
        raise ValueError("Historical quarantine changed")
    row = current[-1]
    if row["provenance_tier"] != TIER or row["training_eligible"] or not row["label_eligible"] or \
       row["source_family_task_connected_component"] != "source_family_task_component_3" or \
       row["data_split"] != "deferred_family_holdout" or len(row["candidates"]) != 2:
        raise ValueError("MAC tier, eligibility or split is inaccurate")
    if row["functional_contract"]["sha256"] != canonical_sha(row["functional_contract"]["definition"]):
        raise ValueError("MAC contract hash mismatch")
    qual_path = checked_ref(row["candidates"][0]["outcome_artifact"], "qualification", checks)
    qual = load(qual_path)
    if qual["status"] != "qualified_original_source_observed_cone_bounded_mapping_and_finite" or \
       qual["provenance_tier"] != TIER or qual["pair_id"] != row["comparison_id"]:
        raise ValueError("Original-source qualification does not match the dataset row")
    source_sim = load(checked_ref(qual["evidence"]["source_oracle"], "source_oracle", checks))
    map_sim = load(checked_ref(qual["evidence"]["mapped_oracle"], "mapped_oracle", checks))
    if source_sim["status"] != map_sim["status"] or source_sim["status"] != "pass" or \
       source_sim["metrics"] != map_sim["metrics"]:
        raise ValueError("Original and mapped stream oracles disagree")
    metrics = map_sim["metrics"]
    if metrics["reset_cycles"] != 4 or metrics["pre_reset_accepts"] <= 0 or metrics["errors"] != 0:
        raise ValueError("Reset or oracle coverage is insufficient")
    for candidate in row["candidates"]:
        validate_candidate(candidate, TIER, checks, {})
        name = "anthony" if "anthony" in candidate["source_family"] else "bgordeev"
        q = qual["candidates"][name]
        source_manifest = load(checked_ref(q["source_manifest"], f"{name}:source_manifest", checks))
        if source_manifest["synthesis_source_repair"] is not None or \
           source_manifest["files"] != q["rtl_source_hashes"] or \
           "source_output_repair" in candidate["verification"] or \
           "source_output_repair" in q:
            raise ValueError(f"Source repair leaked into pure tier: {name}")
        for source in q["rtl_source_hashes"]:
            checked_ref(source, f"{name}:rtl:{source['path']}", checks)
        graph_path = checked_ref(q["graph_reference"], f"{name}:graph", checks)
        graph = load(graph_path)
        if q["architecture_fingerprint"] != sha(graph_path) or \
           candidate["architecture_fingerprint"] != sha(graph_path) or \
           len(graph.get("modules", {})) < 2:
            raise ValueError(f"Nonhierarchical or changed graph: {name}")
        source_proof = load(checked_ref(q["source_to_spec"], f"{name}:source_spec", checks))
        mapped_proof = load(checked_ref(q["source_to_mapped"], f"{name}:source_map", checks))
        repair_proof = load(checked_ref(q["mapped_repair_equivalence"], f"{name}:cell_repair", checks))
        timing = load(checked_ref(q["timing_receipt"], f"{name}:timing", checks))
        if any(result["status"] != "pass" for result in (source_proof, mapped_proof, repair_proof)) or \
           mapped_proof["sequence_depth"] < metrics[f"{name}_latency"] + 1 or \
           timing["measurement_status"] != "measured" or \
           timing["constraints_digest"] != qual["timing_policy_sha256"]:
            raise ValueError(f"Proof depth or final timing failed: {name}")
        if metrics[f"{name}_accepted"] != metrics[f"{name}_retired"] or \
           metrics[f"{name}_retired"] != 128 or \
           any(timing[stage]["timing_data"][key] != 0 for stage in ("reference", "verification")
               for key in ("max_capacitance_violation_count", "max_fanout_violation_count",
                           "max_slew_violation_count")) or \
           timing["metrics"]["verified_setup_slack_ns"] < 0 or \
           timing["metrics"]["verified_hold_slack_ns"] < 0:
            raise ValueError(f"Stream or electrical qualification failed: {name}")
        if not math.isclose(candidate["performance"]["mapped_area_library_units_after_buffer_repair"],
                            q["area_library_units"], rel_tol=0, abs_tol=1e-10):
            raise ValueError(f"Area differs from qualification: {name}")
        if name == "anthony":
            rtl = checked_ref(source_manifest["files"][0], "anthony:original_rtl", checks)
            wrapper = checked_ref(source_manifest["files"][1], "anthony:observed_wrapper", checks)
            if ".accum_valid_o()," not in wrapper.read_text() or \
               "assign resp_valid_o = a_valid && b_valid;" not in wrapper.read_text() or \
               "assign accum_valid_o" in rtl.read_text() or \
               len(graph["modules"]) != 2 or \
               "anthony_mac8_stream" not in graph["modules"]:
                raise ValueError("Anthony observed interface or original hierarchy changed")
            observed = rooted("runs/monolith-architecture-intelligence-v1/source-expansion/anthony-bgordeev-mac8-pair-v1/original-source-closure-v1/observed-elaboration/observed-elaborated.v")
            if mapped_proof["original_sha256"] != sha(observed) or \
               mapped_proof["repaired_sha256"] != sha(checked_ref(q["mapped_netlist"], "anthony:final_map", checks)):
                raise ValueError("Anthony source-to-final-map proof used another netlist")
            original_timing = load(checked_ref(q["original_timing"], "anthony:original_timing", checks))
            repair = load(checked_ref(q["repair"], "anthony:repair", checks))
            synthesis = load(checked_ref(q["synthesis"], "anthony:synthesis", checks))
            if original_timing["measurement_status"] != "design_rule_violations" or \
               original_timing["reference"]["timing_data"]["max_capacitance_violation_count"] != 2 or \
               repair["source_modified"] or repair["constraints_modified"] or len(repair["changes"]) != 2 or \
               not math.isclose(synthesis["metrics"]["cell_area_library_units"] +
                                sum(change["area_delta_library_units"] for change in repair["changes"]),
                                q["area_library_units"], rel_tol=0, abs_tol=1e-10):
                raise ValueError("Anthony electrical repair accounting failed")
    objective_map = {
        "mapped_area_library_units": ("mapped_area_library_units_after_buffer_repair", "min"),
        "minimum_period_ns": ("minimum_period_ns", "min"),
        "mean_latency_ns": ("mean_latency_ns", "min"),
        "mean_initiation_interval_cycles": ("mean_initiation_interval_cycles", "min"),
        "mean_sustained_operations_per_second": ("mean_sustained_operations_per_second", "max"),
    }
    for objective, (field, direction) in objective_map.items():
        idx = better(row["candidates"][0]["performance"][field],
                     row["candidates"][1]["performance"][field], direction)
        expected = None if idx is None else row["candidates"][idx]["candidate_id"]
        if row["objective_preferences"][objective]["preferred_candidate_id"] != expected:
            raise ValueError(f"Incorrect MAC preference label: {objective}")
    if expected_front(row["candidates"]) != row["pareto_front_area_period_latency_throughput"]:
        raise ValueError("Incorrect MAC Pareto front")
    summary = load(DATASET / "summary.json")
    if summary["record_count"] != 8 or summary["authentic_pair_count"] != 7 or \
       summary["repaired_source_pair_count"] != 0 or \
       summary["source_family_task_connected_component_count"] != 3 or \
       summary["authentic_source_family_count"] != 9 or summary["training_ready"] is not False:
        raise ValueError("V15 summary or training gate inaccurate")
    generic = load(DATASET / "quality-audit.json")
    if generic["status"] != "passed" or generic["checks_failed"] != 0 or \
       generic["authentic_pair_count"] != 7:
        raise ValueError("Generic integrity audit failed")
    audit = {"schema_version": "monolith-verified-architecture-comparison-quality-audit-v15",
             "status": "passed", "comparison_count": 8, "authentic_pair_count": 7,
             "repaired_source_pair_count": 0, "generated_diagnostic_pair_count": 1,
             "inherited_generic_checks": generic["checks_passed"],
             "new_checks_passed": len(checks), "checks_failed": 0,
             "training_ready": False, "checks": checks,
             "claim_limit": "The unedited Anthony MAC is qualified only through the observed wrapper, which leaves its undriven accum_valid_o unconnected. The whole source module does not pass strict check. All current proofs are bounded, timing is pre-layout, and seven authentic pairs across three components cannot establish learned generalization."}
    save(DATASET / "quality-audit-v15.json", json.dumps(audit, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: audit[key] for key in ("status", "comparison_count", "authentic_pair_count",
                      "repaired_source_pair_count", "new_checks_passed", "training_ready")}, sort_keys=True))


if __name__ == "__main__":
    main()
