#!/usr/bin/env python3
"""Add a mixed-tier inverse AES task while preserving source-family leakage."""

from __future__ import annotations

import json
from pathlib import Path

from build_verified_architecture_comparisons_v10 import json_text, ref, save, sha


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "runs/monolith-architecture-intelligence-v1"
PARENT = RUN / "dataset/verified-combinational-comparisons-v2"
QUAL_PATH = RUN / "source-expansion/secworks-opentitan-aes-inverse-v1/qualification-v1/result.json"
OUT = RUN / "dataset/verified-combinational-comparisons-v3"
MIXED_TIER = "mixed_A_original_32bit_and_B_authentic_component_adapter"


def checked_ref(reference: dict) -> Path:
    path = (ROOT / reference["path"]).resolve()
    path.relative_to(ROOT)
    if sha(path) != reference["sha256"]:
        raise ValueError(f"Changed qualification artifact: {path}")
    return path


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite combinational dataset: {OUT}")
    parent_manifest = json.loads((PARENT / "manifest.json").read_text())
    parent_audit = json.loads((PARENT / "quality-audit.json").read_text())
    if (parent_manifest["dataset_id"] != "verified-combinational-comparisons-v2" or
            parent_audit["status"] != "passed" or parent_audit["checks_failed"] != 0):
        raise ValueError("Frozen two-family forward AES cohort is not qualified")
    old_path = checked_ref({"path": parent_manifest["records_path"],
                            "sha256": parent_manifest["records_sha256"]})
    old_rows = [json.loads(line) for line in old_path.read_text().splitlines() if line.strip()]
    qual = json.loads(QUAL_PATH.read_text())
    if (len(old_rows) != 2 or
            qual["status"] != "qualified_mixed_tier_three_candidate_inverse_sbox" or
            qual["metric_cohort"] != old_rows[0]["metric_cohort"] or
            qual["technology"]["library"] != old_rows[0]["technology"]["library_artifact"] or
            qual["common_timing_constraints"] != old_rows[0]["timing_comparison_policy"] or
            qual["functional_contract"]["definition"]["id"] !=
            "aes-inverse-sbox-four-parallel-bytes-v1"):
        raise ValueError("Inverse task is not comparable within the measured combinational cohort")
    for field in ("source_pins", "source_proof_campaign", "independent_oracle"):
        checked_ref(qual[field])
    candidates = []
    for name in ("secworks_rom", "opentitan_canright", "opentitan_lut"):
        item = qual["candidates"][name]
        for field in ("original_module", "source_to_spec", "graph_reference", "elaboration",
                      "synthesis", "mapped_netlist", "source_to_mapped", "timing_receipt"):
            checked_ref(item[field])
        if item["adapter"] is not None:
            checked_ref(item["adapter"])
        for source in item["rtl_source_hashes"]:
            checked_ref(source)
        source_proof = json.loads(checked_ref(item["source_to_spec"]).read_text())
        map_proof = json.loads(checked_ref(item["source_to_mapped"]).read_text())
        synthesis = json.loads(checked_ref(item["synthesis"]).read_text())
        timing = json.loads(checked_ref(item["timing_receipt"]).read_text())
        if (source_proof["status"] != "pass" or map_proof["status"] != "pass" or
                synthesis["status"] != "complete" or timing["status"] != "measured" or
                synthesis["metrics"]["cell_area_library_units"] != item["cell_area_library_units"] or
                timing["critical_path_ns"] != item["critical_path_ns"] or
                map_proof["mapped_netlist"] != item["mapped_netlist"] or
                timing["netlist"] != item["mapped_netlist"] or
                any(value != 0 for value in timing["electrical_violations"].values())):
            raise ValueError(f"Inverse source, map, or clean PPA mismatch: {name}")
        candidates.append({
            "candidate_id": item["candidate_id"],
            "architecture_name": "Secworks ROM inverse S-box" if name == "secworks_rom"
                else f"four-lane OpenTitan {name.split('_')[-1]} inverse S-box adapter",
            "source_family": item["source_family"],
            "source_commit": item["source_commit"],
            "license_spdx": item["license_spdx"],
            "provenance_tier": item["provenance_tier"],
            "original_module": item["original_module"],
            "research_adapter": item["adapter"],
            "source_manifest": qual["source_pins"],
            "rtl_source_hashes": item["rtl_source_hashes"],
            "graph_reference": {"kind": "yosys_source_hardware_graph", **item["graph_reference"]},
            "architecture_fingerprint": item["architecture_fingerprint"],
            "outcome_artifact": ref(QUAL_PATH),
            "functional_contract_sha256": qual["functional_contract"]["sha256"],
            "technology": {"name": "Nangate45 typical",
                           "library_artifact": qual["technology"]["library"],
                           "library_sha256": qual["technology"]["library"]["sha256"]},
            "verification": {
                "source_to_independent_spec": {
                    "status": "pass", "receipt": item["source_to_spec"],
                    "scope": "Exact arbitrary-32-bit combinational SAT against independent AES inverse permutation oracle."},
                "source_to_final_map": {
                    "status": "pass", "receipt": item["source_to_mapped"],
                    "scope": "Exact arbitrary-32-bit source-to-final-Nangate45-map SAT."},
            },
            "timing": {
                "qualification_status": "qualified",
                "protocol": "strict_combinational_input_to_output_v1",
                "receipt": item["timing_receipt"],
                "constraints": qual["common_timing_constraints"],
                "critical_path_ns": item["critical_path_ns"],
                "electrical_violations": item["electrical_violations"],
                "physical_parasitics": False,
            },
            "performance": {
                "mapped_area_library_units": item["cell_area_library_units"],
                "mapped_cell_count": item["mapped_cell_count"],
                "combinational_critical_path_ns": item["critical_path_ns"],
                "latency_cycles": None, "sustained_operations_per_second": None,
                "power_watts": None,
            },
            "evaluation_runtime_seconds": item["evaluation_runtime_seconds"],
        })
    row = {
        "schema_version": "monolith-verified-combinational-architecture-comparison-v1",
        "comparison_id": "aes_inverse_sbox32__three_authentic_source_components",
        "comparison_status": "qualified_same_spec_three_candidate_comparison",
        "provenance_tier": MIXED_TIER,
        "metric_cohort": qual["metric_cohort"],
        "source_family_identity": ["opentitan_aes", "secworks_aes"],
        "family_split_group": "aes_sbox_secworks_opentitan_joint",
        "functional_task_group": "aes_inverse_sbox32",
        "data_split": "deferred_family_holdout",
        "label_eligible": True,
        "training_eligible": False,
        "training_exclusion_reason": "Forward and inverse AES groups reuse the same Secworks and OpenTitan source families and S-box modules; all three rows belong to one leakage component, insufficient for generalization.",
        "functional_contract": qual["functional_contract"],
        "technology": candidates[0]["technology"],
        "timing_comparison_policy": qual["common_timing_constraints"],
        "verification_scope": qual["claim_limits"],
        "candidates": candidates,
        "objective_preferences": qual["objective_preferences"],
        "pareto_front_area_delay": qual["pareto_front_area_delay"],
        "performance_is_not_scalarized": True,
    }
    all_rows = old_rows + [row]
    ids = [r["comparison_id"] for r in all_rows]
    if len(set(ids)) != 3 or len({c["candidate_id"] for r in all_rows
                                  for c in r["candidates"]}) != 7:
        raise ValueError("Duplicate comparison or candidate configuration")
    OUT.mkdir()
    records_path = OUT / "comparisons.jsonl"
    summary_path = OUT / "summary.json"
    save(records_path, "".join(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                         allow_nan=False) + "\n" for value in all_rows))
    summary = {
        "schema_version": "monolith-verified-combinational-comparison-summary-v3",
        "dataset_id": "verified-combinational-comparisons-v3",
        "status": "complete",
        "record_count": 3,
        "measured_candidate_configuration_count": 7,
        "source_family_count": 2,
        "source_families": ["opentitan_aes", "secworks_aes"],
        "functional_task_group_count": 2,
        "functional_task_groups": ["aes_forward_sbox32", "aes_inverse_sbox32"],
        "family_task_leakage_component_count": 1,
        "family_task_leakage_components": {"aes_sbox_joint_component": sorted(ids)},
        "tier_a_unmodified_forward_pair_count": 1,
        "tier_b_adapted_forward_pair_count": 1,
        "mixed_tier_inverse_three_candidate_group_count": 1,
        "metric_cohort": qual["metric_cohort"],
        "training_ready": False,
        "training_readiness_reason": "All three comparison rows share Secworks/OpenTitan AES sources through the inverse task. There is only one leakage component, no held-out task-family generalization, and no clocked or power labels.",
        "separation_policy": "Preserve forward versus inverse functional contracts and Tier A original 32-bit versus Tier B four-lane-adapted source provenance; group all three rows together for train/validation/test leakage control. Do not mix combinational propagation delay with sequential minimum period or invent throughput/power.",
        "parent_dataset": ref(PARENT / "manifest.json"),
    }
    save(summary_path, json_text(summary))
    manifest = {
        "schema_version": "monolith-verified-combinational-comparison-dataset-v3",
        "dataset_id": summary["dataset_id"],
        "builder_path": Path(__file__).resolve().relative_to(ROOT).as_posix(),
        "builder_sha256": sha(Path(__file__)),
        "records_path": records_path.relative_to(ROOT).as_posix(),
        "records_sha256": sha(records_path),
        "summary_path": summary_path.relative_to(ROOT).as_posix(),
        "summary_sha256": sha(summary_path),
        "parent_dataset": ref(PARENT / "manifest.json"),
        "parent_audit": ref(PARENT / "quality-audit.json"),
        "inverse_qualification": ref(QUAL_PATH),
        "sequential_dataset_boundary": ref(RUN / "dataset/verified-architecture-comparisons-v16/manifest.json"),
        "record_count": 3,
    }
    save(OUT / "manifest.json", json_text(manifest))
    print(json.dumps({"dataset_id": summary["dataset_id"], "records": 3,
                      "candidates": 7, "leakage_components": 1,
                      "training_ready": False}, sort_keys=True))


if __name__ == "__main__":
    main()
