#!/usr/bin/env python3
"""Add the qualified OpenTitan adapted component pair without conflating tiers."""

from __future__ import annotations

import json
from pathlib import Path

from build_verified_architecture_comparisons_v10 import json_text, ref, save, sha


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "runs/monolith-architecture-intelligence-v1"
PARENT = RUN / "dataset/verified-combinational-comparisons-v1"
QUAL_PATH = RUN / "source-expansion/opentitan-secworks-aes-sbox-pair-v1/qualification-v1/result.json"
OUT = RUN / "dataset/verified-combinational-comparisons-v2"
TIER = "B_authentic_upstream_components_with_identical_four_lane_adapter"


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
    if (parent_manifest["dataset_id"] != "verified-combinational-comparisons-v1" or
            json.loads((PARENT / "quality-audit.json").read_text())["status"] != "passed"):
        raise ValueError("Frozen v1 dataset has not passed audit")
    parent_records = checked_ref({"path": parent_manifest["records_path"],
                                  "sha256": parent_manifest["records_sha256"]})
    old_rows = [json.loads(line) for line in parent_records.read_text().splitlines() if line.strip()]
    if len(old_rows) != 1:
        raise ValueError("Expected exactly one frozen Secworks comparison")
    old = old_rows[0]
    qual = json.loads(QUAL_PATH.read_text())
    if (qual["status"] != "qualified_authentic_components_with_identical_research_adapter" or
            qual["provenance_tier"] != TIER or
            qual["metric_cohort"] != old["metric_cohort"] or
            qual["functional_contract"] != old["functional_contract"] or
            qual["library"] != old["technology"]["library_artifact"] or
            qual["common_timing_constraints"] != old["timing_comparison_policy"]):
        raise ValueError("OpenTitan comparison does not match the same verified cohort")
    for field in ("source_pins", "source_proof_campaign", "independent_oracle", "library"):
        checked_ref(qual[field])
    candidates = []
    for name in ("canright", "lut"):
        item = qual["candidates"][name]
        for field in ("original_module", "adapter", "source_manifest", "source_to_spec",
                      "elaboration", "graph_reference", "synthesis", "mapped_netlist",
                      "source_to_mapped", "timing_receipt"):
            checked_ref(item[field])
        for source in item["rtl_source_hashes"]:
            checked_ref(source)
        synthesis = json.loads(checked_ref(item["synthesis"]).read_text())
        timing = json.loads(checked_ref(item["timing_receipt"]).read_text())
        source_proof = json.loads(checked_ref(item["source_to_spec"]).read_text())
        mapped_proof = json.loads(checked_ref(item["source_to_mapped"]).read_text())
        if (synthesis["status"] != "complete" or timing["status"] != "measured" or
                source_proof["status"] != "pass" or mapped_proof["status"] != "pass" or
                synthesis["metrics"]["cell_area_library_units"] != item["cell_area_library_units"] or
                timing["critical_path_ns"] != item["critical_path_ns"]):
            raise ValueError(f"Verification or PPA evidence mismatch: {name}")
        candidates.append({
            "candidate_id": item["candidate_id"],
            "architecture_name": item["architecture_name"],
            "source_family": item["source_family"],
            "source_commit": item["source_commit"],
            "repository": item["repository"],
            "license_spdx": item["license_spdx"],
            "provenance_tier": TIER,
            "original_module": item["original_module"],
            "research_adapter": item["adapter"],
            "source_manifest": item["source_manifest"],
            "rtl_source_hashes": item["rtl_source_hashes"],
            "graph_reference": {"kind": "yosys_source_hardware_graph", **item["graph_reference"]},
            "architecture_fingerprint": item["architecture_fingerprint"],
            "outcome_artifact": ref(QUAL_PATH),
            "functional_contract_sha256": qual["functional_contract"]["sha256"],
            "technology": {"name": "Nangate45 typical", "library_artifact": qual["library"],
                           "library_sha256": qual["library"]["sha256"]},
            "verification": {
                "source_to_independent_spec": {"status": "pass", "receipt": item["source_to_spec"],
                    "scope": "Exact combinational arbitrary-32-bit SAT against independent AES GF oracle with explicit four-lane forward adapter."},
                "source_to_final_map": {"status": "pass", "receipt": item["source_to_mapped"],
                    "scope": "Exact combinational arbitrary-32-bit adapted-source-to-Nangate45-map SAT."},
            },
            "timing": {"qualification_status": "qualified", "protocol": "strict_combinational_input_to_output_v1",
                       "receipt": item["timing_receipt"], "constraints": qual["common_timing_constraints"],
                       "critical_path_ns": item["critical_path_ns"],
                       "electrical_violations": item["electrical_violations"],
                       "physical_parasitics": False},
            "performance": {
                "mapped_area_library_units": item["cell_area_library_units"],
                "mapped_cell_count": item["mapped_cell_count"],
                "combinational_critical_path_ns": item["critical_path_ns"],
                "latency_cycles": None, "sustained_operations_per_second": None,
                "power_watts": None},
            "evaluation_runtime_seconds": item["evaluation_runtime_seconds"],
        })
    row = {
        "schema_version": "monolith-verified-combinational-architecture-comparison-v1",
        "comparison_id": qual["pair_id"],
        "comparison_status": "qualified_same_spec_comparison",
        "provenance_tier": TIER,
        "metric_cohort": qual["metric_cohort"],
        "source_family_identity": ["opentitan_aes"],
        "family_split_group": "opentitan_aes_sbox32_adapter",
        "functional_task_group": old["functional_task_group"],
        "data_split": "deferred_family_holdout",
        "label_eligible": True,
        "training_eligible": False,
        "training_exclusion_reason": "Only two AES task-family pairs are available, one with an explicit research adapter; neither establishes leakage-free learned ranking generalization.",
        "functional_contract": qual["functional_contract"],
        "technology": candidates[0]["technology"],
        "timing_comparison_policy": qual["common_timing_constraints"],
        "verification_scope": qual["claim_limits"],
        "candidates": candidates,
        "objective_preferences": qual["objective_preferences"],
        "pareto_front_area_delay": qual["pareto_front_area_delay"],
        "performance_is_not_scalarized": True,
    }
    OUT.mkdir()
    rows_path = OUT / "comparisons.jsonl"
    summary_path = OUT / "summary.json"
    save(rows_path, "".join(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False) + "\n" for value in (old, row)))
    summary = {
        "schema_version": "monolith-verified-combinational-comparison-summary-v2",
        "dataset_id": "verified-combinational-comparisons-v2",
        "status": "complete",
        "record_count": 2,
        "candidate_count": 4,
        "tier_a_unmodified_source_pair_count": 1,
        "tier_b_authentic_component_adapter_pair_count": 1,
        "source_family_count": 2,
        "source_families": ["opentitan_aes", "secworks_aes"],
        "task_group_count": 1,
        "metric_cohort": qual["metric_cohort"],
        "training_ready": False,
        "training_readiness_reason": "Two same-task architecture pairs, including one explicitly adapted component pair, do not support leakage-free policy learning or held-out architecture-family generalization. Latency, throughput and power are absent.",
        "separation_policy": "Keep nonclocked area/propagation-delay labels separate from sequential minimum-period, latency and throughput labels. Preserve original-source Tier A versus research-adapted Tier B provenance.",
        "parent_dataset": ref(PARENT / "manifest.json"),
    }
    save(summary_path, json_text(summary))
    manifest = {
        "schema_version": "monolith-verified-combinational-comparison-dataset-v2",
        "dataset_id": summary["dataset_id"],
        "builder_path": Path(__file__).resolve().relative_to(ROOT).as_posix(),
        "builder_sha256": sha(Path(__file__)),
        "records_path": rows_path.relative_to(ROOT).as_posix(),
        "records_sha256": sha(rows_path),
        "summary_path": summary_path.relative_to(ROOT).as_posix(),
        "summary_sha256": sha(summary_path),
        "parent_dataset": ref(PARENT / "manifest.json"),
        "parent_audit": ref(PARENT / "quality-audit.json"),
        "opentitan_qualification": ref(QUAL_PATH),
        "sequential_dataset_boundary": ref(RUN / "dataset/verified-architecture-comparisons-v15/manifest.json"),
        "record_count": 2,
    }
    save(OUT / "manifest.json", json_text(manifest))
    print(json.dumps({"dataset_id": summary["dataset_id"], "candidate_count": 4,
                      "record_count": 2, "training_ready": False}, sort_keys=True))


if __name__ == "__main__":
    main()
