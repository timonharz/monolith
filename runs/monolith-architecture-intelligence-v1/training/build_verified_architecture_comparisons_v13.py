#!/usr/bin/env python3
"""Append the authentic PULP/Ibex popcount tradeoff and leakage components."""

from __future__ import annotations

import json
from pathlib import Path

from build_verified_architecture_comparisons_v10 import json_text, preference, ref, save, sha


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "runs/monolith-architecture-intelligence-v1"
PARENT = RUN / "dataset/verified-architecture-comparisons-v12"
OUT = RUN / "dataset/verified-architecture-comparisons-v13"
QUAL_PATH = RUN / "source-expansion/pulp-ibex-popcount-pair-v1/qualification-v1/result.json"
BUILDER = Path(__file__).resolve()
TIER = "A_authentic_open_source_same_spec_architecture_pair"


def components(rows: list[dict]) -> dict[str, str]:
    authentic = [row for row in rows if row["provenance_tier"] == TIER]
    parent = {row["comparison_id"]: row["comparison_id"] for row in authentic}

    def find(key: str) -> str:
        while parent[key] != key:
            key = parent[key]
        return key

    for index, a in enumerate(authentic):
        for b in authentic[index + 1:]:
            if (set(a["source_family_identity"]) & set(b["source_family_identity"]) or
                    a["functional_task_group"] == b["functional_task_group"]):
                left, right = find(a["comparison_id"]), find(b["comparison_id"])
                parent[max(left, right)] = min(left, right)
    roots = sorted({find(key) for key in parent})
    return {key: f"source_family_task_component_{roots.index(find(key)) + 1}" for key in parent}


def main() -> None:
    OUT.mkdir(exist_ok=True)
    qualification = json.loads(QUAL_PATH.read_text())
    if qualification["status"] != "qualified_exhaustive_source_bounded_mapping_and_finite":
        raise ValueError("Popcount outcome is not qualified")
    contract_path = ROOT / qualification["functional_contract"]["receipt"]["path"]
    contract = json.loads(contract_path.read_text())
    definition = {key: value for key, value in contract.items() if key != "sha256"}
    if qualification["functional_contract"]["sha256"] != contract["sha256"]:
        raise ValueError("Popcount functional contract hash changed")
    technology = {"name": "Nangate45 typical", "library_artifact": qualification["library"],
                  "library_sha256": qualification["library"]["sha256"]}
    candidates = []
    for name in ("pulp", "ibex"):
        item = qualification["candidates"][name]
        for field in ("source_manifest", "graph_reference", "synthesis", "original_timing", "repair",
                      "mapped_repair_equivalence", "source_to_mapped", "timing_receipt", "mapped_netlist"):
            reference = item[field]
            if sha(ROOT / reference["path"]) != reference["sha256"]:
                raise ValueError(f"Changed popcount evidence: {name}:{field}")
        for source in item["rtl_source_hashes"]:
            if sha(ROOT / source["path"]) != source["sha256"]:
                raise ValueError(f"Changed popcount source: {source['path']}")
        timing = json.loads((ROOT / item["timing_receipt"]["path"]).read_text())
        if timing["measurement_status"] != "measured" or timing["constraints_digest"] != qualification["timing_policy_sha256"]:
            raise ValueError("Popcount timing mismatch")
        performance = {
            "mapped_area_library_units_after_buffer_repair": item["area_library_units"],
            "minimum_period_ns": item["minimum_period_ns"],
            "operating_period_ns": item["operating_period_ns"],
            "mean_latency_cycles": item["latency_cycles"], "mean_latency_ns": item["latency_ns"],
            "mean_initiation_interval_cycles": item["steady_ii_cycles"],
            "mean_sustained_operations_per_second": item["steady_items_per_second"],
            "power_watts": None, "transaction_count": 1000,
        }
        candidates.append({
            "candidate_id": item["candidate_id"], "architecture_name": item["architecture_name"],
            "architecture_fingerprint": item["architecture_fingerprint"],
            "graph_reference": {"kind": "yosys_hierarchical_graph", **item["graph_reference"]},
            "functional_contract_id": contract["contract_id"],
            "functional_contract_sha256": contract["sha256"],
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
            "verification": {
                "source_to_mapped": {"status": "pass", "receipt": item["source_to_mapped"],
                                     "scope": "Two-cycle initialized source-to-final-map SAT with async2sync normalization; includes first registered response."},
                "functional_simulation": {"status": "passed", "receipt": qualification["evidence"]["source_oracle"],
                                          "scope": "1,000 accepted requests, 937 consecutive request pairs, three resets, independent loop-count oracle."},
                "mapped_functional_simulation": {"status": "passed", "receipt": qualification["evidence"]["mapped_oracle"]},
                "postmap_hold_repair": {"status": "pass", "repair_receipt": item["repair"],
                                        "equivalence_receipt": item["mapped_repair_equivalence"],
                                        "timing_constraints_modified": False},
                "original_timing": item["original_timing"],
            },
            "performance": performance,
            "evaluation_runtime_seconds": item["evaluation_runtime_seconds"],
        })
    preference_labels = {
        "mapped_area_library_units": preference(candidates, "mapped_area_library_units_after_buffer_repair", "lower_is_better"),
        "minimum_period_ns": preference(candidates, "minimum_period_ns", "lower_is_better"),
        "mean_latency_ns": preference(candidates, "mean_latency_ns", "lower_is_better"),
        "mean_initiation_interval_cycles": preference(candidates, "mean_initiation_interval_cycles", "lower_is_better"),
        "mean_sustained_operations_per_second": preference(candidates, "mean_sustained_operations_per_second", "higher_is_better"),
    }
    new_row = {
        "schema_version": "monolith-verified-architecture-comparison-v1",
        "comparison_id": "pulp_common_cells__ibex__u32_popcount",
        "comparison_status": "qualified_same_spec_comparison", "provenance_tier": TIER,
        "source_family_identity": ["ibex", "pulp_common_cells_in_cva6"],
        "family_split_group": "u32_popcount", "functional_task_group": "u32_popcount",
        "data_split": "deferred_family_holdout", "label_eligible": True, "training_eligible": False,
        "training_exclusion_reason": "Six pairs from four task families but only two source-family/task connected components; no leakage-free held-out neural comparison is possible.",
        "functional_contract": {"id": contract["contract_id"], "sha256": contract["sha256"],
                                "definition": definition, "receipt": ref(contract_path)},
        "technology": technology,
        "timing_comparison_policy": {
            "description": "Identical Nangate45 library, mapping, IO delays, load, uncertainty, reset and wire-load model; two equivalent hold buffers per candidate; unchanged timing constraints.",
            "candidate_operating_periods_are_derived_separately": True,
            "policy_sha256": qualification["timing_policy_sha256"],
            "reference_clock_period_ns": 100.0},
        "pair_formal_equivalence": {
            "status": "pass", "receipt": qualification["evidence"]["exhaustive_pair_formal"],
            "scope": "Unconstrained combinational SAT proof for all 2^32 input bit patterns on original PULP popcount and Ibex ALU CPOP; identical registered wrapper shell. Map proofs remain two-cycle bounded."},
        "scope": "Pinned SHL-0.51 PULP popcount and Apache-2.0 Ibex ALU CPOP implement the same 32-bit Hamming weight under identical one-edge valid shells. Exhaustive source SAT, 1,000 source and final mapped oracle transactions, two-cycle initialized source-to-final-map SAT and equivalence-checked two-buffer hold repairs pass. Both final Nangate45 maps meet unchanged setup/hold/electrical checks. Area and period trade off; no routed PPA or power.",
        "candidates": candidates, "objective_preferences": preference_labels,
        "pareto_front_area_period_latency_throughput": qualification["pareto_front"],
        "performance_is_not_scalarized": True,
    }
    parent_rows = [json.loads(line) for line in (PARENT / "comparisons.jsonl").read_text().splitlines() if line.strip()]
    if len(parent_rows) != 6 or sum(row["provenance_tier"] == TIER for row in parent_rows) != 5:
        raise ValueError("Frozen v12 parent changed")
    rows = parent_rows + [new_row]
    split_components = components(rows)
    for row in rows:
        if row["provenance_tier"] == TIER:
            row["source_family_task_connected_component"] = split_components[row["comparison_id"]]
    records_path = OUT / "comparisons.jsonl"
    save(records_path, "".join(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n" for row in rows))
    quarantine_path = OUT / "quarantined-comparisons.jsonl"
    save(quarantine_path, (PARENT / "quarantined-comparisons.jsonl").read_text())
    inherited_summary = json.loads((PARENT / "summary.json").read_text())
    summary = dict(inherited_summary)
    summary.update({
        "dataset_id": "verified-architecture-comparisons-v13", "status": "complete_with_authentic_popcount_tradeoff",
        "record_count": len(rows), "authentic_pair_count": 6,
        "distinct_authentic_architectures": 12,
        "authentic_functional_task_groups": sorted(set(inherited_summary["authentic_functional_task_groups"]) | {"u32_popcount"}),
        "authentic_functional_task_group_count": 4,
        "source_family_task_connected_component_count": len(set(split_components.values())),
        "source_family_task_connected_components": {
            component: sorted(key for key, value in split_components.items() if value == component)
            for component in sorted(set(split_components.values()))},
        "training_ready": False,
        "training_readiness_reason": "Six authentic pairs span four functional tasks, but shared Ibex and PULP sources connect addition, popcount and FIFO rows. Only two leakage-free source-family/task components exist; held-out ranking remains unsupported.",
        "training_split_policy": "Defer all rows. Treat the recorded source-family/task connected components as indivisible; never split related task configurations or shared Ibex/PULP sources across train/test.",
        "qualification_note": "Popcount source equivalence is exhaustive for all input values; source-to-final-map proofs are two-cycle initialized, and reset/stream behavior is finite-simulated. Both final maps close unchanged Nangate45 timing after equivalent hold repair.",
        "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/build_verified_architecture_comparisons_v13.py && ./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/validate_verified_architecture_comparisons_v1.py --dataset runs/monolith-architecture-intelligence-v1/dataset/verified-architecture-comparisons-v13",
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
        "parent_artifacts": [ref(PARENT / name) for name in ("manifest.json", "summary.json", "comparisons.jsonl", "quarantined-comparisons.jsonl")]
        + [ref(QUAL_PATH)],
        "functional_task_group_rule": "Popcount is a fourth task, but addition, FIFO and popcount share source-family links and form one leakage component; multiply is the other.",
    }
    save(OUT / "manifest.json", json_text(manifest))
    print(json.dumps({"dataset_id": summary["dataset_id"], "authentic_pair_count": summary["authentic_pair_count"],
                      "functional_task_groups": summary["authentic_functional_task_group_count"],
                      "leakage_components": summary["source_family_task_connected_component_count"],
                      "training_ready": False}, sort_keys=True))


if __name__ == "__main__":
    main()
