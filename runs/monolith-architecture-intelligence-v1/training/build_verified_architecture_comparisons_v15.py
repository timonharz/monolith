#!/usr/bin/env python3
"""Supersede the repaired-source MAC row with the qualified unedited-source row."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

from build_verified_architecture_comparisons_v10 import json_text, preference, ref, save, sha


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "runs/monolith-architecture-intelligence-v1"
PARENT = RUN / "dataset/verified-architecture-comparisons-v14"
OUT = RUN / "dataset/verified-architecture-comparisons-v15"
QUAL_PATH = RUN / "source-expansion/anthony-bgordeev-mac8-pair-v1/qualification-original-source-v1/result.json"
TIER = "A_authentic_open_source_same_spec_architecture_pair"


def checked_ref(reference: dict) -> Path:
    path = (ROOT / reference["path"]).resolve()
    path.relative_to(ROOT)
    if sha(path) != reference["sha256"]:
        raise ValueError(f"Changed qualification artifact: {path}")
    return path


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite dataset: {OUT}")
    qual = json.loads(QUAL_PATH.read_text())
    if qual["status"] != "qualified_original_source_observed_cone_bounded_mapping_and_finite" or \
       qual["provenance_tier"] != TIER:
        raise ValueError("Unedited-source MAC qualification is missing")
    old_rows = [json.loads(line) for line in (PARENT / "comparisons.jsonl").read_text().splitlines() if line.strip()]
    if len(old_rows) != 8 or old_rows[-1]["provenance_tier"] != "B_verified_nonarchitectural_source_repair" or \
       old_rows[-1]["comparison_id"] != qual["pair_id"]:
        raise ValueError("Frozen v14 MAC row changed")
    contract_path = checked_ref(qual["functional_contract"]["receipt"])
    contract = json.loads(contract_path.read_text())
    if contract["sha256"] != qual["functional_contract"]["sha256"]:
        raise ValueError("Functional contract changed")
    row = deepcopy(old_rows[-1])
    row["provenance_tier"] = TIER
    row["source_family_task_connected_component"] = "source_family_task_component_3"
    row["training_exclusion_reason"] = ("Seven pure authentic comparisons across only three leakage-free "
                                         "components remain below the ten-pair and generalization gates; "
                                         "all splits are deferred despite native MPS availability.")
    row["scope"] = ("Pinned unedited MIT Anthony MAC and Bgordeev PE MAC implement an 8-bit running sum "
                    "modulo 256 through separate handshake adapters. Anthony's upstream accum_valid_o is "
                    "undriven and unconnected in the pinned observed wrapper; the observed top passes "
                    "strict flattened check, but the whole module does not. Both original sources pass "
                    "16-cycle symbolic specification checks, final maps pass response-reaching SAT and "
                    "128 post-reset transaction tests, and unchanged Nangate45 timing checks pass. "
                    "No unbounded proof, power or routed PPA.")
    row["timing_comparison_policy"]["description"] = ("Identical Nangate45 library and mapping/timing "
        "constraints; candidate-specific equivalent electrical cell repairs; pre-layout wire-load model.")
    row["functional_contract"]["receipt"] = ref(contract_path)
    row["technology"]["library_artifact"] = qual["library"]
    row["technology"]["library_sha256"] = qual["library"]["sha256"]
    row["timing_comparison_policy"]["policy_sha256"] = qual["timing_policy_sha256"]
    for candidate in row["candidates"]:
        name = "anthony" if "anthony" in candidate["source_family"] else "bgordeev"
        item = qual["candidates"][name]
        for field in ("source_manifest", "graph_reference", "elaboration", "synthesis", "original_timing",
                      "repair", "mapped_repair_equivalence", "source_to_spec", "source_to_mapped",
                      "timing_receipt", "mapped_netlist"):
            checked_ref(item[field])
        for source in item["rtl_source_hashes"]:
            checked_ref(source)
        source_manifest = json.loads(checked_ref(item["source_manifest"]).read_text())
        if source_manifest["synthesis_source_repair"] is not None or \
           source_manifest["files"] != item["rtl_source_hashes"]:
            raise ValueError(f"Source modification or manifest mismatch: {name}")
        spec = json.loads(checked_ref(item["source_to_spec"]).read_text())
        proof = json.loads(checked_ref(item["source_to_mapped"]).read_text())
        repair_proof = json.loads(checked_ref(item["mapped_repair_equivalence"]).read_text())
        timing = json.loads(checked_ref(item["timing_receipt"]).read_text())
        if any(result["status"] != "pass" for result in (spec, proof, repair_proof)) or \
           proof["sequence_depth"] < item["latency_cycles"] + 1 or \
           timing["measurement_status"] != "measured" or \
           timing["constraints_digest"] != qual["timing_policy_sha256"]:
            raise ValueError(f"Verification, depth or timing failure: {name}")
        if any(value != 0 for value in item["electrical_violations"].values()) or \
           item["setup_slack_ns"] < 0 or item["hold_slack_ns"] < 0:
            raise ValueError(f"Final STA violation: {name}")
        candidate.update({
            "architecture_fingerprint": item["architecture_fingerprint"],
            "graph_reference": {"kind": "yosys_hierarchical_graph", **item["graph_reference"]},
            "provenance_tier": TIER, "source_manifest": item["source_manifest"],
            "rtl_source_hashes": item["rtl_source_hashes"], "outcome_artifact": ref(QUAL_PATH),
            "evaluation_runtime_seconds": item["evaluation_runtime_seconds"],
            "timing": {"qualification_status": "qualified", "timing_receipt": item["timing_receipt"],
                       "timing_policy": timing["constraints"],
                       "timing_policy_sha256": qual["timing_policy_sha256"],
                       "reference_clock_period_ns": 100.0,
                       "period_role": "reference_clock_used_to_derive_candidate_minimum_period",
                       "minimum_period_ns": item["minimum_period_ns"],
                       "operating_period_ns": item["operating_period_ns"],
                       "setup_slack_ns": item["setup_slack_ns"],
                       "hold_slack_ns": item["hold_slack_ns"],
                       "electrical_violations": item["electrical_violations"],
                       "physical_parasitics": False},
            "performance": {
                "mapped_area_library_units_after_buffer_repair": item["area_library_units"],
                "minimum_period_ns": item["minimum_period_ns"],
                "operating_period_ns": item["operating_period_ns"],
                "mean_latency_cycles": item["latency_cycles"],
                "mean_latency_ns": item["latency_ns"],
                "mean_initiation_interval_cycles": item["steady_ii_cycles"],
                "mean_sustained_operations_per_second": item["steady_items_per_second"],
                "power_watts": None, "transaction_count": 128},
            "verification": {
                "source_to_spec": {"status": "pass", "receipt": item["source_to_spec"],
                                   "scope": "16-cycle reset-initialized symbolic running-sum specification BMC."},
                "source_to_mapped": {"status": "pass", "receipt": item["source_to_mapped"],
                                     "scope": f"{proof['sequence_depth']}-cycle zero-initialized source-to-final-map SAT with async2sync; the depth can reach a response."},
                "functional_simulation": {"status": "passed", "receipt": qual["evidence"]["source_oracle"],
                                          "scope": "128 ordered transactions after in-flight reset per candidate, independent modulo-256 oracle."},
                "mapped_functional_simulation": {"status": "passed", "receipt": qual["evidence"]["mapped_oracle"]},
                "postmap_hold_repair": {"status": "pass", "repair_receipt": item["repair"],
                                        "equivalence_receipt": item["mapped_repair_equivalence"],
                                        "timing_constraints_modified": False},
                "original_timing": item["original_timing"]},
        })
        if name == "anthony":
            candidate["verification"]["observed_cone_elaboration"] = {
                "status": "complete", "receipt": item["elaboration"],
                "scope": "Unedited source hierarchy emitted before flatten; strict check passes only on the flattened observed stream top. Undriven accum_valid_o is unconnected."}
    row["objective_preferences"] = {
        "mapped_area_library_units": preference(row["candidates"], "mapped_area_library_units_after_buffer_repair", "lower_is_better"),
        "minimum_period_ns": preference(row["candidates"], "minimum_period_ns", "lower_is_better"),
        "mean_latency_ns": preference(row["candidates"], "mean_latency_ns", "lower_is_better"),
        "mean_initiation_interval_cycles": preference(row["candidates"], "mean_initiation_interval_cycles", "lower_is_better"),
        "mean_sustained_operations_per_second": preference(row["candidates"], "mean_sustained_operations_per_second", "higher_is_better"),
    }
    row["pareto_front_area_period_latency_throughput"] = qual["pareto_front"]
    rows = old_rows[:-1] + [row]
    if len({item["comparison_id"] for item in rows}) != 8:
        raise ValueError("Comparison duplicated during tier supersession")
    old_summary = json.loads((PARENT / "summary.json").read_text())
    summary = deepcopy(old_summary)
    summary.update({
        "dataset_id": "verified-architecture-comparisons-v15",
        "status": "complete_with_original_source_observed_cone_mac_tradeoff",
        "record_count": 8, "authentic_pair_count": 7, "repaired_source_pair_count": 0,
        "authentic_source_families": sorted(set(old_summary["authentic_source_families"]) |
                                            {item["source_family"] for item in row["candidates"]}),
        "authentic_source_family_count": 9,
        "authentic_functional_task_group_count": 5,
        "source_family_task_connected_component_count": 3,
        "source_family_task_connected_components": {
            **old_summary["source_family_task_connected_components"],
            "source_family_task_component_3": [row["comparison_id"]]},
        "training_ready": False,
        "training_readiness_reason": "Seven pure authentic comparisons form three leakage-free components. This still fails the ten-pair and held-out generalization gates; an observed-cone qualification of one original source does not establish a learned-policy advantage.",
        "training_split_policy": "Defer every row until independent source-family/task components can support leakage-free train, validation and test evaluation.",
        "qualification_note": "Unedited Anthony source is checked only through the pinned observed wrapper. Its undriven accum_valid_o is unconnected; the original hierarchy is preserved and the flattened observed top passes strict check. Original-source final map passes response-reaching SAT, 128 finite mapped transactions and clean Nangate45 STA.",
        "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/build_verified_architecture_comparisons_v15.py && ./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/validate_verified_architecture_comparisons_v15.py",
    })
    for stale in ("distinct_repaired_source_architectures",
                  "qualified_source_family_count_including_repaired_tier",
                  "qualified_functional_task_group_count_including_repaired_tier",
                  "qualified_source_family_task_component_count_including_repaired_tier"):
        summary.pop(stale, None)
    OUT.mkdir()
    records_path = OUT / "comparisons.jsonl"
    quarantine_path = OUT / "quarantined-comparisons.jsonl"
    summary_path = OUT / "summary.json"
    save(records_path, "".join(json.dumps(item, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n" for item in rows))
    save(quarantine_path, (PARENT / "quarantined-comparisons.jsonl").read_text())
    save(summary_path, json_text(summary))
    manifest = {
        "schema_version": "monolith-verified-architecture-comparison-dataset-v1",
        "dataset_id": summary["dataset_id"],
        "builder_path": Path(__file__).resolve().relative_to(ROOT).as_posix(),
        "builder_sha256": sha(Path(__file__)),
        "records_path": records_path.relative_to(ROOT).as_posix(), "records_sha256": sha(records_path),
        "summary_path": summary_path.relative_to(ROOT).as_posix(), "summary_sha256": sha(summary_path),
        "quarantine_path": quarantine_path.relative_to(ROOT).as_posix(), "quarantine_sha256": sha(quarantine_path),
        "record_count": len(rows),
        "parent_artifacts": [ref(PARENT / name) for name in
            ("manifest.json", "summary.json", "comparisons.jsonl", "quarantined-comparisons.jsonl", "quality-audit-v14.json")]
            + [ref(QUAL_PATH)],
        "superseded_comparison": {"comparison_id": row["comparison_id"],
                                  "previous_tier": old_rows[-1]["provenance_tier"],
                                  "new_tier": TIER, "previous_row_counted": False},
        "provenance_tier_rule": "Tier A requires unmodified pinned source RTL, an explicit observed interface, source-to-spec and response-reaching source-to-final-map proofs, finite source/final-map oracle tests, and valid unchanged-policy Nangate45 STA. The undriven unobserved Anthony port remains an explicit limitation.",
    }
    save(OUT / "manifest.json", json_text(manifest))
    print(json.dumps({"dataset_id": summary["dataset_id"], "records": len(rows),
                      "authentic_pairs": 7, "authentic_components": 3,
                      "training_ready": False}, sort_keys=True))


if __name__ == "__main__":
    main()
