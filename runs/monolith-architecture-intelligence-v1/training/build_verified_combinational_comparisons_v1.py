#!/usr/bin/env python3
"""Build a provenance-tracked, nonclocked authentic AES architecture cohort."""

from __future__ import annotations

import json
from pathlib import Path

from build_verified_architecture_comparisons_v10 import json_text, ref, save, sha


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "runs/monolith-architecture-intelligence-v1"
QUAL_PATH = RUN / "source-expansion/secworks-aes-sbox-pair-v1/qualification-v1/result.json"
OUT = RUN / "dataset/verified-combinational-comparisons-v1"
TIER = "A_authentic_open_source_same_spec_architecture_pair"


def checked_ref(reference: dict) -> Path:
    path = (ROOT / reference["path"]).resolve()
    path.relative_to(ROOT)
    if sha(path) != reference["sha256"]:
        raise ValueError(f"Changed qualification artifact: {path}")
    return path


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite combinational dataset: {OUT}")
    qual = json.loads(QUAL_PATH.read_text())
    if qual["status"] != "qualified_authentic_combinational_area_delay_only" or \
       qual["provenance_tier"] != TIER or \
       qual["metric_cohort"] != "combinational_area_propagation_delay_only":
        raise ValueError("Authentic combinational comparison not qualified")
    for field in ("source_pins", "independent_oracle", "library", "source_proof_campaign", "mapped_oracle"):
        checked_ref(qual[field])
    candidates = []
    for name in ("rom", "cmt"):
        item = qual["candidates"][name]
        for field in ("source_manifest", "graph_reference", "elaboration", "source_to_spec",
                      "source_to_mapped", "synthesis", "mapped_netlist", "timing_receipt", "mapped_oracle"):
            checked_ref(item[field])
        for source in item["rtl_source_hashes"]:
            checked_ref(source)
        synth = json.loads(checked_ref(item["synthesis"]).read_text())
        timing = json.loads(checked_ref(item["timing_receipt"]).read_text())
        spec = json.loads(checked_ref(item["source_to_spec"]).read_text())
        mapped = json.loads(checked_ref(item["source_to_mapped"]).read_text())
        if synth["status"] != "complete" or timing["measurement_status"] != "measured" or \
           spec["status"] != "pass" or mapped["status"] != "pass" or \
           synth["metrics"]["cell_area_library_units"] != item["cell_area_library_units"] or \
           timing["critical_path_ns"] != item["critical_path_ns"]:
            raise ValueError(f"Source/PPA evidence mismatch: {name}")
        candidates.append({
            "candidate_id": item["candidate_id"], "architecture_name": item["architecture_name"],
            "source_family": item["source_family"], "source_commit": item["source_commit"],
            "repository": item["repository"], "license_spdx": item["license_spdx"],
            "provenance_tier": TIER, "source_manifest": item["source_manifest"],
            "rtl_source_hashes": item["rtl_source_hashes"],
            "graph_reference": {"kind": "yosys_source_hardware_graph", **item["graph_reference"]},
            "architecture_fingerprint": item["architecture_fingerprint"],
            "outcome_artifact": ref(QUAL_PATH),
            "functional_contract_sha256": qual["functional_contract"]["sha256"],
            "technology": {"name": "Nangate45 typical", "library_artifact": qual["library"],
                           "library_sha256": qual["library"]["sha256"]},
            "verification": {
                "source_to_independent_spec": {"status": "pass", "receipt": item["source_to_spec"],
                    "scope": "Exact combinational arbitrary-32-bit AES S-box SAT against independent GF oracle."},
                "source_to_final_map": {"status": "pass", "receipt": item["source_to_mapped"],
                    "scope": "Exact combinational arbitrary-32-bit source-to-Nangate45-map SAT."},
                "source_and_mapped_simulation": {"status": "pass", "receipt": item["mapped_oracle"],
                    "scope": "256 finite patterns cover all 256 byte values on each lane."}},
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
    row = {"schema_version": "monolith-verified-combinational-architecture-comparison-v1",
           "comparison_id": qual["pair_id"], "comparison_status": "qualified_same_spec_comparison",
           "provenance_tier": TIER, "metric_cohort": qual["metric_cohort"],
           "source_family_identity": ["secworks_aes"],
           "family_split_group": "secworks_aes_sbox32", "functional_task_group": "aes_forward_sbox32",
           "data_split": "deferred_family_holdout", "label_eligible": True,
           "training_eligible": False,
           "training_exclusion_reason": "One authenticated pair is insufficient for leakage-free learning; combinational delay cannot be mixed with sequential minimum period or unsupported throughput labels.",
           "functional_contract": qual["functional_contract"],
           "technology": candidates[0]["technology"],
           "timing_comparison_policy": qual["common_timing_constraints"],
           "verification_scope": qual["claim_limits"],
           "candidates": candidates,
           "objective_preferences": qual["objective_preferences"],
           "pareto_front_area_delay": qual["pareto_front_area_delay"],
           "performance_is_not_scalarized": True}
    OUT.mkdir()
    records_path = OUT / "comparisons.jsonl"
    summary_path = OUT / "summary.json"
    save(records_path, json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
    summary = {"schema_version": "monolith-verified-combinational-comparison-summary-v1",
               "dataset_id": "verified-combinational-comparisons-v1", "status": "complete",
               "record_count": 1, "authentic_pair_count": 1, "candidate_count": 2,
               "source_family_count": 1, "source_families": ["secworks_aes"],
               "task_group_count": 1, "metric_cohort": qual["metric_cohort"],
               "training_ready": False,
               "training_readiness_reason": "Only one same-family AES S-box pair; area/delay labels are measured but held-out generalization cannot be tested. Latency, throughput and power are absent by design.",
               "separation_policy": "Keep this nonclocked area/propagation-delay cohort separate from the sequential architecture-comparison dataset. Do not invent clock period, latency, throughput, or power labels.",
               "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/build_verified_combinational_comparisons_v1.py && ./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/validate_verified_combinational_comparisons_v1.py"}
    save(summary_path, json_text(summary))
    manifest = {"schema_version": "monolith-verified-combinational-comparison-dataset-v1",
                "dataset_id": summary["dataset_id"],
                "builder_path": Path(__file__).resolve().relative_to(ROOT).as_posix(),
                "builder_sha256": sha(Path(__file__)),
                "records_path": records_path.relative_to(ROOT).as_posix(),
                "records_sha256": sha(records_path),
                "summary_path": summary_path.relative_to(ROOT).as_posix(),
                "summary_sha256": sha(summary_path),
                "qualification": ref(QUAL_PATH),
                "sequential_dataset_boundary": ref(RUN / "dataset/verified-architecture-comparisons-v15/manifest.json"),
                "record_count": 1}
    save(OUT / "manifest.json", json_text(manifest))
    print(json.dumps({"dataset_id": summary["dataset_id"], "authentic_pairs": 1,
                      "candidates": 2, "training_ready": False}, sort_keys=True))


if __name__ == "__main__":
    main()
