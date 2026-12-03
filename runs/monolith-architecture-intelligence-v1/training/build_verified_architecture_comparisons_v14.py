#!/usr/bin/env python3
"""Append a separately tiered repaired-source MAC tradeoff to frozen v13."""

from __future__ import annotations

import json
from pathlib import Path

from build_verified_architecture_comparisons_v10 import json_text, preference, ref, save, sha


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "runs/monolith-architecture-intelligence-v1"
PARENT = RUN / "dataset/verified-architecture-comparisons-v13"
OUT = RUN / "dataset/verified-architecture-comparisons-v14"
QUAL_PATH = RUN / "source-expansion/anthony-bgordeev-mac8-pair-v1/qualification-v1/result.json"
BUILDER = Path(__file__).resolve()
TIER = "B_verified_nonarchitectural_source_repair"


def checked_ref(reference: dict) -> Path:
    path = (ROOT / reference["path"]).resolve()
    path.relative_to(ROOT)
    if sha(path) != reference["sha256"]:
        raise ValueError(f"Changed MAC qualification artifact: {path}")
    return path


def main() -> None:
    OUT.mkdir(exist_ok=True)
    qualification = json.loads(QUAL_PATH.read_text())
    if qualification["status"] != "qualified_repaired_source_bounded_mapping_and_finite" or \
       qualification["provenance_tier"] != TIER:
        raise ValueError("MAC outcome is not qualified at the repaired-source tier")
    contract_path = checked_ref(qualification["functional_contract"]["receipt"])
    contract = json.loads(contract_path.read_text())
    definition = {key: value for key, value in contract.items() if key != "sha256"}
    if contract["sha256"] != qualification["functional_contract"]["sha256"]:
        raise ValueError("MAC functional contract hash changed")
    technology = {"name": "Nangate45 typical", "library_artifact": qualification["library"],
                  "library_sha256": qualification["library"]["sha256"]}
    candidates = []
    for name in ("anthony", "bgordeev"):
        item = qualification["candidates"][name]
        for field in ("source_manifest", "graph_reference", "elaboration", "synthesis", "original_timing",
                      "repair", "mapped_repair_equivalence", "source_to_spec", "source_to_mapped",
                      "timing_receipt", "mapped_netlist"):
            checked_ref(item[field])
        for source in item["rtl_source_hashes"]:
            checked_ref(source)
        if name == "anthony":
            checked_ref(item["source_output_repair"])
        timing = json.loads(checked_ref(item["timing_receipt"]).read_text())
        if timing["measurement_status"] != "measured" or timing["constraints_digest"] != qualification["timing_policy_sha256"]:
            raise ValueError("MAC timing policy mismatch")
        performance = {
            "mapped_area_library_units_after_buffer_repair": item["area_library_units"],
            "minimum_period_ns": item["minimum_period_ns"], "operating_period_ns": item["operating_period_ns"],
            "mean_latency_cycles": item["latency_cycles"], "mean_latency_ns": item["latency_ns"],
            "mean_initiation_interval_cycles": item["steady_ii_cycles"],
            "mean_sustained_operations_per_second": item["steady_items_per_second"],
            "power_watts": None, "transaction_count": 128,
        }
        proof = json.loads(checked_ref(item["source_to_mapped"]).read_text())
        if proof["status"] != "pass" or proof["sequence_depth"] < item["latency_cycles"] + 1:
            raise ValueError("MAC source-to-final-map proof does not reach a response")
        verification = {
            "source_to_spec": {"status": "pass", "receipt": item["source_to_spec"],
                               "scope": "16-cycle reset-initialized symbolic running-sum specification BMC."},
            "source_to_mapped": {"status": "pass", "receipt": item["source_to_mapped"],
                                 "scope": f"{proof['sequence_depth']}-cycle zero-initialized source-to-final-map SAT with async2sync; the depth can reach a response."},
            "functional_simulation": {"status": "passed", "receipt": qualification["evidence"]["source_oracle"],
                                      "scope": "128 ordered transactions after in-flight reset per candidate, independent modulo-256 oracle."},
            "mapped_functional_simulation": {"status": "passed", "receipt": qualification["evidence"]["mapped_oracle"]},
            "postmap_hold_repair": {"status": "pass", "repair_receipt": item["repair"],
                                    "equivalence_receipt": item["mapped_repair_equivalence"],
                                    "timing_constraints_modified": False},
            "original_timing": item["original_timing"],
        }
        if name == "anthony":
            verification["source_output_repair"] = {"status": "pass", "receipt": item["source_output_repair"],
                                                     "scope": "One formerly undriven unused output assigned; all original observed outputs match for 16 reset-initialized cycles."}
        candidates.append({
            "candidate_id": item["candidate_id"], "architecture_name": item["architecture_name"],
            "architecture_fingerprint": item["architecture_fingerprint"],
            "graph_reference": {"kind": "yosys_hierarchical_graph", **item["graph_reference"]},
            "functional_contract_id": contract["id"], "functional_contract_sha256": contract["sha256"],
            "source_family": item["source_family"], "source_commit": item["source_commit"],
            "repository": item["repository"], "license_spdx": item["license_spdx"],
            "provenance_tier": TIER, "source_manifest": item["source_manifest"],
            "rtl_source_hashes": item["rtl_source_hashes"], "outcome_artifact": ref(QUAL_PATH),
            "pair_result_eligible": True, "technology": technology,
            "timing": {"qualification_status": "qualified", "timing_receipt": item["timing_receipt"],
                       "timing_policy": timing["constraints"],
                       "timing_policy_sha256": qualification["timing_policy_sha256"],
                       "reference_clock_period_ns": 100.0,
                       "period_role": "reference_clock_used_to_derive_candidate_minimum_period",
                       "minimum_period_ns": item["minimum_period_ns"],
                       "operating_period_ns": item["operating_period_ns"],
                       "setup_slack_ns": item["setup_slack_ns"], "hold_slack_ns": item["hold_slack_ns"],
                       "electrical_violations": item["electrical_violations"],
                       "physical_parasitics": False},
            "verification": verification, "performance": performance,
            "evaluation_runtime_seconds": item["evaluation_runtime_seconds"],
        })
    preferences = {
        "mapped_area_library_units": preference(candidates, "mapped_area_library_units_after_buffer_repair", "lower_is_better"),
        "minimum_period_ns": preference(candidates, "minimum_period_ns", "lower_is_better"),
        "mean_latency_ns": preference(candidates, "mean_latency_ns", "lower_is_better"),
        "mean_initiation_interval_cycles": preference(candidates, "mean_initiation_interval_cycles", "lower_is_better"),
        "mean_sustained_operations_per_second": preference(candidates, "mean_sustained_operations_per_second", "higher_is_better"),
    }
    row = {
        "schema_version": "monolith-verified-architecture-comparison-v1",
        "comparison_id": qualification["pair_id"],
        "comparison_status": "qualified_same_spec_comparison", "provenance_tier": TIER,
        "source_family_identity": sorted(item["source_family"] for item in candidates),
        "family_split_group": "u8_running_mac_mod256", "functional_task_group": "u8_running_mac_mod256",
        "source_family_task_connected_component": "source_family_task_component_3_repaired_source",
        "data_split": "deferred_family_holdout", "label_eligible": True, "training_eligible": False,
        "training_exclusion_reason": "Repaired-source pair is a separate provenance tier. Only six pure authentic pairs and two pure-authentic leakage components remain; native MPS is unavailable in this execution environment.",
        "functional_contract": {"id": contract["id"], "sha256": contract["sha256"],
                                "definition": definition, "receipt": ref(contract_path)},
        "technology": technology,
        "timing_comparison_policy": {
            "description": "Identical Nangate45 library and mapping/timing constraints; candidate-specific equivalent electrical cell repairs; pre-layout wire-load model.",
            "candidate_operating_periods_are_derived_separately": True,
            "policy_sha256": qualification["timing_policy_sha256"],
            "reference_clock_period_ns": 100.0},
        "scope": "Pinned MIT Anthony multi-cycle MAC and Bgordeev one-cycle PE MAC implement an 8-bit running sum modulo 256 under separate handshake adapters. Anthony has a one-line output-driver repair that leaves all observed original outputs equivalent in 16-cycle BMC. Both sources pass a 16-cycle symbolic oracle and each final map passes a response-reaching SAT check and 128 post-reset transaction tests. Final Nangate45 maps meet unchanged setup, hold and electrical checks. No unbounded proof, power or routed PPA.",
        "candidates": candidates, "objective_preferences": preferences,
        "pareto_front_area_period_latency_throughput": qualification["pareto_front"],
        "performance_is_not_scalarized": True,
    }
    parent_rows = [json.loads(line) for line in (PARENT / "comparisons.jsonl").read_text().splitlines() if line.strip()]
    if len(parent_rows) != 7 or sum(item["provenance_tier"].startswith("A_") for item in parent_rows) != 6:
        raise ValueError("Frozen v13 parent changed")
    rows = parent_rows + [row]
    records_path = OUT / "comparisons.jsonl"
    save(records_path, "".join(json.dumps(item, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n" for item in rows))
    quarantine_path = OUT / "quarantined-comparisons.jsonl"
    save(quarantine_path, (PARENT / "quarantined-comparisons.jsonl").read_text())
    prior = json.loads((PARENT / "summary.json").read_text())
    summary = dict(prior)
    summary.update({
        "dataset_id": "verified-architecture-comparisons-v14",
        "status": "complete_with_repaired_source_mac_tradeoff",
        "record_count": len(rows), "repaired_source_pair_count": 1,
        "distinct_repaired_source_architectures": 2,
        "qualified_source_family_count_including_repaired_tier": 9,
        "qualified_functional_task_group_count_including_repaired_tier": 5,
        "qualified_source_family_task_component_count_including_repaired_tier": 3,
        "training_ready": False,
        "training_readiness_reason": "Six pure authentic pairs still form two leakage-free components. The new independent MAC pair uses an explicitly repaired source tier; it is a useful verified tradeoff, not enough to establish learned generalization or meet the ten-pair gate.",
        "training_split_policy": "Defer all rows. Keep the repaired-source MAC component isolated from pure-authentic rows and do not split related source families or task configurations.",
        "qualification_note": "MAC pair adds 16-cycle source specification BMC, response-reaching mapped checks, 128 finite source/final-map oracle transactions per candidate, and valid repaired Nangate45 timing. Original Anthony testbench cannot compile due missing flush_i pin.",
        "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/build_verified_architecture_comparisons_v14.py && ./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/validate_verified_architecture_comparisons_v14.py",
    })
    summary_path = OUT / "summary.json"
    save(summary_path, json_text(summary))
    manifest = {
        "schema_version": "monolith-verified-architecture-comparison-dataset-v1",
        "dataset_id": summary["dataset_id"],
        "builder_path": BUILDER.relative_to(ROOT).as_posix(), "builder_sha256": sha(BUILDER),
        "records_path": records_path.relative_to(ROOT).as_posix(), "records_sha256": sha(records_path),
        "summary_path": summary_path.relative_to(ROOT).as_posix(), "summary_sha256": sha(summary_path),
        "quarantine_path": quarantine_path.relative_to(ROOT).as_posix(), "quarantine_sha256": sha(quarantine_path),
        "record_count": len(rows),
        "parent_artifacts": [ref(PARENT / name) for name in
            ("manifest.json", "summary.json", "comparisons.jsonl", "quarantined-comparisons.jsonl", "quality-audit.json", "quality-audit-v13.json")]
            + [ref(QUAL_PATH)],
        "provenance_tier_rule": "Pure authentic tier A remains unchanged; source-output-repaired MAC comparison is tier B and must be split separately.",
    }
    save(OUT / "manifest.json", json_text(manifest))
    print(json.dumps({"dataset_id": summary["dataset_id"], "records": len(rows),
                      "authentic_pairs": summary["authentic_pair_count"],
                      "repaired_source_pairs": 1, "training_ready": False}, sort_keys=True))


if __name__ == "__main__":
    main()
