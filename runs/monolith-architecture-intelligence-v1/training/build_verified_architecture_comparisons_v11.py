#!/usr/bin/env python3
"""Add the cross-family depth-one FIFO pair and group related FIFO tasks."""

from __future__ import annotations

import json
from pathlib import Path

from build_verified_architecture_comparisons_v10 import json_text, preference, ref, save, sha


ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "runs/monolith-architecture-intelligence-v1"
PARENT = BASE / "dataset/verified-architecture-comparisons-v10"
QUAL = BASE / "source-expansion/zprize-pulp-fifo-d1-v1/qualification-v1"
OUT = BASE / "dataset/verified-architecture-comparisons-v11"
BUILDER = Path(__file__).resolve()
TIER = "A_authentic_open_source_same_spec_architecture_pair"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    qual_path = QUAL / "result.json"
    qual = json.loads(qual_path.read_text())
    if qual["status"] != "qualified_compositional_induction_and_finite_mapping":
        raise ValueError("Pinned cross-family FIFO outcome is not qualified")
    tech = {"name": "Nangate45 typical", "library_artifact": qual["library"],
            "library_sha256": qual["library"]["sha256"]}
    candidates = []
    for name in ("zprize", "pulp"):
        item = qual["candidates"][name]
        for field in ("source_manifest", "graph_reference", "source_to_spec", "source_to_mapped",
                      "synthesis", "timing_receipt", "mapped_netlist"):
            link = item[field]
            if sha(ROOT / link["path"]) != link["sha256"]:
                raise ValueError(f"Changed cross-family FIFO artifact: {name}:{field}")
        timing = json.loads((ROOT / item["timing_receipt"]["path"]).read_text())
        if timing["constraints_digest"] != qual["timing_policy_sha256"]:
            raise ValueError("Timing policy changed")
        performance = {
            "mapped_area_library_units_after_buffer_repair": item["area_library_units"],
            "minimum_period_ns": item["minimum_period_ns"],
            "operating_period_ns": item["operating_period_ns"],
            "mean_latency_cycles": item["isolated_latency_cycles"],
            "mean_latency_ns": item["isolated_latency_ns"],
            "mean_initiation_interval_cycles": item["steady_ii_cycles"],
            "mean_sustained_operations_per_second": item["steady_items_per_second"],
            "power_watts": None, "transaction_count": 320,
        }
        candidates.append({
            "candidate_id": item["candidate_id"],
            "architecture_name": item["architecture_name"],
            "architecture_fingerprint": item["architecture_fingerprint"],
            "graph_reference": item["graph_reference"],
            "functional_contract_id": qual["functional_contract"]["contract_id"],
            "functional_contract_sha256": qual["functional_contract"]["sha256"],
            "source_family": item["source_family"],
            "source_commit": item["source_commit"],
            "repository": item["repository"],
            "license_spdx": item["license_spdx"],
            "provenance_tier": TIER,
            "source_manifest": item["source_manifest"],
            "rtl_source_hashes": item["rtl_source_hashes"],
            "outcome_artifact": ref(qual_path),
            "pair_result_eligible": True,
            "technology": tech,
            "timing": {
                "qualification_status": "qualified",
                "timing_receipt": item["timing_receipt"],
                "timing_policy": timing["constraints"],
                "timing_policy_sha256": qual["timing_policy_sha256"],
                "reference_clock_period_ns": 100.0,
                "period_role": "reference_clock_used_to_derive_candidate_minimum_period",
                "minimum_period_ns": item["minimum_period_ns"],
                "operating_period_ns": item["operating_period_ns"],
                "setup_slack_ns": item["setup_slack_ns"],
                "hold_slack_ns": item["hold_slack_ns"],
                "electrical_violations": item["electrical_violations"],
                "physical_parasitics": False,
            },
            "verification": {
                "source_to_mapped": {"status": "pass", "receipt": item["source_to_mapped"],
                                     "scope": "Three-cycle bounded source-to-original-mapped output miter with first-cycle reset asserted."},
                "source_to_queue_spec": {"status": "pass", "receipt": item["source_to_spec"],
                                         "scope": "Two-step temporal-induction proof against an independent one-entry ordered queue model under the synchronous-clock normalization."},
                "functional_simulation": {"status": "passed", "receipt": qual["evidence"]["source_stream"],
                                          "scope": "Two independent 256-word accepted streams, ordered outputs, reset and full-pop behavior; candidate readiness may differ."},
                "mapped_functional_simulation": {"status": "passed", "receipt": qual["evidence"]["mapped_stream"]},
                "isolated_and_steady_benchmark": {"status": "passed", "receipt": qual["evidence"]["throughput_benchmark"]},
                "original_timing": item["timing_receipt"],
            },
            "performance": performance,
        })
    objective_preferences = {
        "mapped_area_library_units": preference(candidates, "mapped_area_library_units_after_buffer_repair", "lower_is_better"),
        "minimum_period_ns": preference(candidates, "minimum_period_ns", "lower_is_better"),
        "mean_latency_ns": preference(candidates, "mean_latency_ns", "lower_is_better"),
        "mean_initiation_interval_cycles": preference(candidates, "mean_initiation_interval_cycles", "lower_is_better"),
        "mean_sustained_operations_per_second": preference(candidates, "mean_sustained_operations_per_second", "higher_is_better"),
    }
    new_row = {
        "schema_version": "monolith-verified-architecture-comparison-v1",
        "comparison_id": "zprize__pulp__fifo_32x1",
        "comparison_status": "qualified_same_spec_comparison",
        "provenance_tier": TIER,
        "source_family_identity": ["pulp_common_cells_in_cva6", "zprize_fpga_ntt"],
        "family_split_group": "fifo_ordered_ready_valid",
        "functional_task_group": "fifo_ordered_ready_valid",
        "data_split": "deferred_family_holdout",
        "label_eligible": True,
        "training_eligible": False,
        "training_exclusion_reason": "Five authentic pairs cover only three independent task families; related PULP FIFO configurations and the ZPrize comparison must stay in one task split.",
        "functional_contract": qual["functional_contract"],
        "technology": tech,
        "timing_comparison_policy": {
            "description": "Identical Nangate45 library, clock, IO delays, load, uncertainty, reset and wire-load model; independent candidate operating periods derived and checked by OpenSTA.",
            "candidate_operating_periods_are_derived_separately": True,
            "policy_sha256": qual["timing_policy_sha256"],
            "reference_clock_period_ns": 100.0,
        },
        "pair_formal_equivalence": {
            "status": "pass", "receipt": ref(qual_path),
            "scope": "Compositional transaction-level proof: each authentic source independently satisfies the same one-entry queue safety/order specification by two-step temporal induction. Ready schedules differ; no cycle-level pair miter claim.",
        },
        "scope": "Pinned Apache-2.0 OR MIT ZPrize and SHL-0.51 PULP sources implement a one-entry ordered ready/valid FIFO. Separate source-to-spec induction proofs establish queue safety/order for arbitrary sampled input sequences; each source-to-map three-cycle proof and finite 256-item source/mapped streams pass. Exact original Nangate45 maps have zero electrical violations. A 64-isolated/256-stream benchmark measures candidate-specific latency and II. Ready behavior differs at full simultaneous pop, so the pair is transaction-level rather than cycle-level equivalent.",
        "candidates": candidates,
        "objective_preferences": objective_preferences,
        "pareto_front_area_period_latency_throughput": qual["pareto_front"],
        "performance_is_not_scalarized": True,
    }
    parent_rows = [json.loads(line) for line in (PARENT / "comparisons.jsonl").read_text().splitlines() if line.strip()]
    if len(parent_rows) != 5 or sum(row["provenance_tier"].startswith("A_") for row in parent_rows) != 4:
        raise ValueError("Frozen v10 parent changed")
    rows = []
    for row in parent_rows:
        if row["comparison_id"] == "pulp_common_cells__generic_vs_fifo_v3__32x8":
            row = dict(row)
            row["functional_task_group"] = "fifo_ordered_ready_valid"
            row["family_split_group"] = "fifo_ordered_ready_valid"
        rows.append(row)
    rows.append(new_row)
    records_path = OUT / "comparisons.jsonl"
    save(records_path, "".join(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n" for row in rows))
    quarantine_path = OUT / "quarantined-comparisons.jsonl"
    save(quarantine_path, (PARENT / "quarantined-comparisons.jsonl").read_text())
    families = sorted({family for row in rows if row["provenance_tier"].startswith("A_") for family in row["source_family_identity"]})
    summary = {
        "schema_version": "monolith-verified-architecture-comparison-dataset-v1",
        "dataset_id": "verified-architecture-comparisons-v11",
        "status": "complete_with_compositional_fifo_proofs",
        "record_count": len(rows),
        "authentic_pair_count": 5,
        "generated_diagnostic_pair_count": 1,
        "quarantined_authentic_pair_count": 4,
        "authentic_source_families": families,
        "authentic_source_family_count": len(families),
        "distinct_authentic_architectures": 10,
        "authentic_functional_task_groups": ["fifo_ordered_ready_valid", "u32_addition", "u32_multiply_low_mod32"],
        "authentic_functional_task_group_count": 3,
        "training_ready": False,
        "training_readiness_reason": "Five authentic pairs across three independent task families and overlapping PULP/FIFO configurations cannot support a leakage-free held-out ranking evaluation.",
        "training_split_policy": "Defer all rows. Group jointly by functional task family and source family; both PULP FIFO depths and the ZPrize pair stay in one FIFO split, as do repeated Ibex/PicoRV32 sources.",
        "pareto_labels_preserve_objectives": True,
        "no_power_labels": True,
        "physical_or_silicon_ppa_claims": False,
        "qualification_note": "Depth-one FIFO source-to-spec safety/order properties pass temporal induction, but source-to-Nangate45 mapping remains three-cycle bounded and mapped stream tests finite. Related FIFO depths count as one independent task family.",
        "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/build_verified_architecture_comparisons_v11.py && ./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/validate_verified_architecture_comparisons_v1.py --dataset runs/monolith-architecture-intelligence-v1/dataset/verified-architecture-comparisons-v11",
    }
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
        + [ref(qual_path)],
        "functional_task_group_rule": "Depth-one and depth-eight FIFO configurations share the fifo_ordered_ready_valid independence group in v11; only this grouping metadata changes on the inherited v10 FIFO row.",
    }
    save(OUT / "manifest.json", json_text(manifest))
    print(json.dumps({key: summary[key] for key in ("dataset_id", "authentic_pair_count", "authentic_source_family_count", "authentic_functional_task_group_count", "training_ready")}, sort_keys=True))


if __name__ == "__main__":
    main()
