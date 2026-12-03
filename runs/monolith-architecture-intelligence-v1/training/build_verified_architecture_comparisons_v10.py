#!/usr/bin/env python3
"""Add the qualified PULP FIFO pair without changing frozen datasets v1-v9."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "runs/monolith-architecture-intelligence-v1"
PARENT = BASE / "dataset/verified-architecture-comparisons-v8"
QUAL = BASE / "source-expansion/pulp-fifo-pair-v1/qualification-v1"
OUT = BASE / "dataset/verified-architecture-comparisons-v10"
BUILDER = Path(__file__).resolve()
TIER = "A_authentic_open_source_same_spec_architecture_pair"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ref(path: Path) -> dict:
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)}


def save(path: Path, text: str) -> None:
    if path.exists():
        if path.read_text() != text:
            raise FileExistsError(f"Refusing to overwrite changed dataset artifact: {path}")
    else:
        path.write_text(text)


def json_text(value: dict) -> str:
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"


def preference(candidates: list[dict], field: str, direction: str) -> dict:
    values = {row["candidate_id"]: row["performance"][field] for row in candidates}
    first, second = candidates
    a, b = values[first["candidate_id"]], values[second["candidate_id"]]
    tie = math.isclose(a, b, rel_tol=0, abs_tol=1e-12)
    preferred = None if tie else (first if (a < b) == (direction == "lower_is_better") else second)
    return {"candidate_values": values, "direction": direction,
            "preferred_candidate_id": preferred["candidate_id"] if preferred else None, "tie": tie}


def main() -> None:
    OUT.mkdir(exist_ok=True)
    qual_path = QUAL / "result.json"
    qual = json.loads(qual_path.read_text())
    if qual["status"] != "qualified_bounded_and_finite" or len(qual["candidates"]) != 2:
        raise ValueError("Pinned FIFO comparison is not qualified")
    tech = {"name": "Nangate45 typical", "library_artifact": qual["library"],
            "library_sha256": qual["library"]["sha256"]}
    candidates = []
    for name in ("generic", "v3"):
        item = qual["candidates"][name]
        timing_path = ROOT / item["timing_receipt"]["path"]
        timing = json.loads(timing_path.read_text())
        if timing["constraints_digest"] != qual["timing_policy_sha256"]:
            raise ValueError("FIFO timing policy digest changed")
        for field in ("source_manifest", "graph_reference", "source_to_mapped", "synthesis",
                      "timing_receipt", "mapped_netlist"):
            value = item[field]
            if sha(ROOT / value["path"]) != value["sha256"]:
                raise ValueError(f"FIFO evidence hash mismatch: {name}:{field}")
        for file in item["rtl_source_hashes"]:
            if sha(ROOT / file["path"]) != file["sha256"]:
                raise ValueError(f"FIFO source hash mismatch: {file['path']}")
        if sha(ROOT / item["graph_reference"]["path"]) != item["architecture_fingerprint"]:
            raise ValueError(f"FIFO graph fingerprint mismatch: {name}")
        performance = {
            "mapped_area_library_units_after_buffer_repair": item["area_library_units"],
            "minimum_period_ns": item["minimum_period_ns"],
            "operating_period_ns": item["operating_period_ns"],
            "mean_latency_cycles": item["isolated_latency_cycles"],
            "mean_latency_ns": item["isolated_latency_ns"],
            "mean_initiation_interval_cycles": item["steady_ii_cycles"],
            "mean_sustained_operations_per_second": item["steady_items_per_second"],
            "power_watts": None, "transaction_count": 192,
        }
        candidates.append({
            "candidate_id": item["candidate_id"],
            "architecture_name": item["architecture_name"],
            "architecture_fingerprint": item["architecture_fingerprint"],
            "graph_reference": item["graph_reference"],
            "functional_contract_id": qual["functional_contract"]["contract_id"],
            "functional_contract_sha256": qual["functional_contract"]["sha256"],
            "source_family": qual["source_family"],
            "source_commit": qual["source_commit"],
            "repository": "https://github.com/openhwfoundation/cva6",
            "license_spdx": qual["license_spdx"],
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
                "functional_simulation": {"status": "passed", "receipt": qual["evidence"]["source_oracle"],
                                          "scope": "Independent queue oracle over 2,064 cycles with three resets, full/empty, and simultaneous transfers."},
                "mapped_functional_simulation": {"status": "passed", "receipt": qual["evidence"]["mapped_oracle"]},
                "isolated_and_steady_benchmark": {"status": "passed", "receipt": qual["evidence"]["steady_benchmark"]},
                "original_timing": item["timing_receipt"],
            },
            "performance": performance,
        })
    pref = {
        "mapped_area_library_units": preference(candidates, "mapped_area_library_units_after_buffer_repair", "lower_is_better"),
        "minimum_period_ns": preference(candidates, "minimum_period_ns", "lower_is_better"),
        "mean_latency_ns": preference(candidates, "mean_latency_ns", "lower_is_better"),
        "mean_initiation_interval_cycles": preference(candidates, "mean_initiation_interval_cycles", "lower_is_better"),
        "mean_sustained_operations_per_second": preference(candidates, "mean_sustained_operations_per_second", "higher_is_better"),
    }
    fifo_row = {
        "schema_version": "monolith-verified-architecture-comparison-v1",
        "comparison_id": "pulp_common_cells__generic_vs_fifo_v3__32x8",
        "comparison_status": "qualified_same_spec_comparison",
        "provenance_tier": TIER,
        "source_family_identity": [qual["source_family"]],
        "family_split_group": "pulp_fifo_32x8",
        "functional_task_group": "fifo_32x8",
        "data_split": "deferred_family_holdout",
        "label_eligible": True,
        "training_eligible": False,
        "training_exclusion_reason": "Four authentic pairs over three independent task groups remain insufficient for family-held-out ranking; both PULP variants must stay in one split.",
        "functional_contract": qual["functional_contract"],
        "technology": tech,
        "timing_comparison_policy": {
            "description": "Identical Nangate45 library, clock, IO delays, load, uncertainty, reset and wire-load model; independent candidate operating periods derived and checked by OpenSTA.",
            "candidate_operating_periods_are_derived_separately": True,
            "policy_sha256": qual["timing_policy_sha256"],
            "reference_clock_period_ns": 100.0,
        },
        "pair_formal_equivalence": {
            "status": "pass", "receipt": qual["evidence"]["pair_formal"],
            "scope": "Ten-cycle bounded SAT from empty initial state, legal push/pop assumptions and arbitrary reset; ready, valid and valid data compared. No unbounded claim.",
        },
        "scope": "Pinned SHL-0.51 PULP generic_fifo and fifo_v3 in CVA6 v5.3.0 are compared as 32x8 non-fall-through single-clock queues. A ten-cycle bounded pair proof and 2,064-cycle independent queue-oracle simulations cover legal traffic and reset; three-cycle source-to-map proofs and mapped oracle runs pass. Original mapped Nangate45 timing has zero electrical violations. Isolated one-edge latency and steady one-item-per-cycle throughput were measured explicitly. No physical parasitics or power.",
        "candidates": candidates,
        "objective_preferences": pref,
        "pareto_front_area_period_latency_throughput": qual["pareto_front"],
        "performance_is_not_scalarized": True,
    }
    parent_rows = [json.loads(line) for line in (PARENT / "comparisons.jsonl").read_text().splitlines() if line.strip()]
    if len(parent_rows) != 4 or sum(row["provenance_tier"].startswith("A_") for row in parent_rows) != 3:
        raise ValueError("Frozen v8 parent changed")
    rows = parent_rows + [fifo_row]
    records_path = OUT / "comparisons.jsonl"
    save(records_path, "".join(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n" for row in rows))
    quarantine_path = OUT / "quarantined-comparisons.jsonl"
    save(quarantine_path, (PARENT / "quarantined-comparisons.jsonl").read_text())
    families = sorted({family for row in rows if row["provenance_tier"].startswith("A_") for family in row["source_family_identity"]})
    summary = {
        "schema_version": "monolith-verified-architecture-comparison-dataset-v1",
        "dataset_id": "verified-architecture-comparisons-v10",
        "status": "complete_with_bounded_proof_scope",
        "record_count": len(rows),
        "authentic_pair_count": 4,
        "generated_diagnostic_pair_count": 1,
        "quarantined_authentic_pair_count": 4,
        "authentic_source_families": families,
        "authentic_source_family_count": len(families),
        "distinct_authentic_architectures": 8,
        "authentic_functional_task_groups": ["fifo_32x8", "u32_addition", "u32_multiply_low_mod32"],
        "authentic_functional_task_group_count": 3,
        "training_ready": False,
        "training_readiness_reason": "Four authentic pairs from three task groups cannot support an independent family-held-out train/validation/test evaluation. FIFO and other bounded proofs are correctly scoped; no neural generalization claim.",
        "training_split_policy": "Defer all rows. Group future splits jointly by functional task and source family; both PULP FIFO variants remain together, as do repeated Ibex/PicoRV32 sources.",
        "pareto_labels_preserve_objectives": True,
        "no_power_labels": True,
        "physical_or_silicon_ppa_claims": False,
        "qualification_note": "FIFO pair equality is ten-cycle bounded under legal operations and finite-oracle tested over 2,064 cycles; each source-to-map proof is three-cycle bounded after explicit startup reset. No unbounded equivalence claim.",
        "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/build_verified_architecture_comparisons_v10.py && ./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/validate_verified_architecture_comparisons_v1.py --dataset runs/monolith-architecture-intelligence-v1/dataset/verified-architecture-comparisons-v10",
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
        "functional_task_group_rule": "The PULP FIFO row adds a distinct FIFO task; prior v8 rows and their quarantines are unchanged.",
    }
    save(OUT / "manifest.json", json_text(manifest))
    print(json.dumps({key: summary[key] for key in ("dataset_id", "authentic_pair_count", "authentic_functional_task_group_count", "training_ready")}, sort_keys=True))


if __name__ == "__main__":
    main()
