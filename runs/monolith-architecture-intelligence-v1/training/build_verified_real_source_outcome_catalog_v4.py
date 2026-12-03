#!/usr/bin/env python3
"""Append newly qualified source outcomes to the frozen catalog v3 index."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TRACK = ROOT / "runs/monolith-architecture-intelligence-v1"
PARENT = TRACK / "source-expansion/verified-real-source-outcome-catalog-v3"
OUT = TRACK / "source-expansion/verified-real-source-outcome-catalog-v4"
ADDITIONS = (
    TRACK / "source-expansion/alexforencich-dsp-source-outcomes-v6/summary.json",
    TRACK / "source-expansion/tms-systolic-array-source-outcomes-v2/summary.json",
    TRACK / "source-expansion/tms-systolic-array-source-outcomes-v3/summary.json",
    TRACK / "source-expansion/tms-systolic-array-source-outcomes-v4/summary.json",
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def new_ref(summary_path: Path, row: dict) -> dict:
    record_path = ROOT / row["record_path"]
    if sha(record_path) != row["record_sha256"]:
        raise ValueError(f"Outcome record hash mismatch: {record_path}")
    record = json.loads(record_path.read_text())
    proof = (record.get("verification", {}).get("source_to_final_mapped_bounded_equivalence")
             or record.get("verification", {}).get("source_to_final_mapping_proof")
             or {})
    if proof.get("status") != "pass":
        raise ValueError(f"Source-to-final mapping proof did not pass: {record_path}")
    if record.get("status") != "timing_qualified" or record.get("timing", {}).get("status") != "measured":
        raise ValueError(f"Outcome is not timing qualified: {record_path}")
    src = record["source"]
    src_hash = src.get("source_sha256")
    if not src_hash and src.get("source_files"):
        src_hash = src["source_files"][0]["sha256"]
    ppa = record["ppa_outcome"]
    timing = record.get("timing", {})
    return {
        "architecture_graph_record_id": record["architecture_graph"]["sha256"],
        "configuration_parameters": src.get("parameters", {}),
        "design_id": record["record_id"],
        "mapped_area_library_units": ppa.get("mapped_cell_area_library_units_after_repair",
                                               ppa.get("mapped_cell_area_library_units")),
        "operating_period_ns": ppa.get("operating_period_ns"),
        "provenance_tier": record["provenance_tier"],
        "same_spec_architecture_alternative": False,
        "same_spec_architecture_ranker_admitted": False,
        "source_commit": src.get("commit"),
        "source_family": src.get("family"),
        "source_outcome_record": rel(record_path),
        "source_outcome_record_sha256": sha(record_path),
        "source_ranker_admission": "none_single_source_baseline",
        "source_sha256": src_hash,
        "source_split": {"group": src.get("split_group"), "split": src.get("split")},
        "source_to_mapped_proof_status": proof["status"],
        "timing_metric": "sequential_single_clock_prelayout",
        "timing_protocol": timing.get("constraints", {}).get("protocol"),
        "timing_status": timing.get("status"),
        "source_expansion_summary": rel(summary_path),
        "source_expansion_summary_sha256": sha(summary_path),
    }


def main() -> int:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite a catalog attempt: {OUT}")
    parent_summary = json.loads((PARENT / "summary.json").read_text())
    parent_refs_path = PARENT / "refs.jsonl"
    if sha(parent_refs_path) != parent_summary["records_sha256"]:
        raise ValueError("Parent catalog v3 hash mismatch")
    raw_parent_lines = parent_refs_path.read_text().splitlines()
    parent_refs = [json.loads(line) for line in raw_parent_lines if line.strip()]
    additions = []
    for summary_path in ADDITIONS:
        summary = json.loads(summary_path.read_text())
        if summary.get("status") != "complete":
            raise ValueError(f"Incomplete source-outcome addendum: {summary_path}")
        for row in summary.get("records", []):
            ref = new_ref(summary_path, row)
            if ref["design_id"] in {item["design_id"] for item in parent_refs + additions}:
                raise ValueError(f"Duplicate catalog design_id: {ref['design_id']}")
            additions.append(ref)
    if len(additions) != 5:
        raise ValueError(f"Expected five new qualified records, found {len(additions)}")

    refs = parent_refs + additions
    counts = dict(parent_summary["records_by_family"])
    timing_counts = dict(parent_summary["timing_status_counts"])
    proof_counts = dict(parent_summary["source_to_mapped_proof_status_counts"])
    for ref in additions:
        counts[ref["source_family"]] = counts.get(ref["source_family"], 0) + 1
        timing_counts[ref["timing_status"]] = timing_counts.get(ref["timing_status"], 0) + 1
        proof_counts[ref["source_to_mapped_proof_status"]] = proof_counts.get(ref["source_to_mapped_proof_status"], 0) + 1

    OUT.mkdir(parents=True)
    refs_path = OUT / "refs.jsonl"
    refs_path.write_text("".join(json.dumps(x, sort_keys=True, separators=(",", ":")) + "\n" for x in refs))
    summary = {
        "schema_version": "monolith-verified-real-source-outcome-catalog-v1",
        "dataset_id": "verified-real-source-outcome-catalog-v4",
        "status": "complete",
        "interpretation": (
            "Navigation index across the frozen four-family 41-row measured baseline dataset, "
            "the five additive authentic source outcomes from catalog v3, and five newly qualified "
            "outcomes: two CIC DSP modules and three N=4/6/8 configurations of one pinned systolic "
            "multiplier. These are source baselines and configuration-scaling points, not same-spec "
            "architecture alternatives or ranking labels."
        ),
        "record_count": len(refs),
        "authentic_source_family_count": len(counts),
        "records_by_family": counts,
        "additional_records_outside_frozen_41_row_dataset": 10,
        "additional_families": list(parent_summary["additional_families"]) + ["tms_systolic_array"],
        "architecture_alternative_count": 0,
        "ranker_admission_count_in_additive_records": 0,
        "source_to_mapped_proof_status_counts": proof_counts,
        "timing_status_counts": timing_counts,
        "additional_measurement_summary": {
            "new_area_records": 10,
            "new_clean_sequential_timing_records": 8,
            "new_fixed_target_timing_passes": 1,
            "new_sequential_timing_drc_failures": 1,
            "records_with_mapped_area": len(refs),
            "new_outcomes_since_catalog_v3": len(additions),
        },
        "new_outcomes": additions,
        "separation_policy": {
            "frozen_main_dataset": parent_summary["separation_policy"]["frozen_main_dataset"],
            "catalog_v3": rel(PARENT / "summary.json"),
            "catalog_v3_sha256": sha(PARENT / "summary.json"),
            "additive_measurements_not_merged": True,
            "reason": "The parent datasets have different source manifests and evaluation/verification protocols. TMS parameter rows are grouped by source family and are not independent specifications; none of the new rows is a same-spec architecture alternative.",
        },
        "limitations": list(parent_summary["limitations"]) + [
            "The two CIC RTL blocks have mapping-fidelity SAT proofs and Nangate45 timing, but their upstream MyHDL behavior tests were unavailable.",
            "The three TMS configurations pass 10 or 11 finite matrix checks and two-cycle mapping-fidelity SAT; they do not prove the full specification unboundedly.",
            "TMS timing holds its asynchronous reset inactive for steady-state timing and excludes reset transitions and recovery/removal.",
            "The TMS N=4/6/8 sweep is correlated configuration data, not three independent design families or pairwise ranking supervision.",
            "All new Nangate45 measurements are pre-layout estimates without parasitics, power, or silicon evidence.",
        ],
        "records_path": rel(refs_path),
        "records_sha256": sha(refs_path),
        "parent_catalog_records_sha256": parent_summary["records_sha256"],
        "reproduction_command": "python3 runs/monolith-architecture-intelligence-v1/training/build_verified_real_source_outcome_catalog_v4.py",
    }
    write_json(OUT / "summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("status", "record_count", "authentic_source_family_count", "records_by_family", "architecture_alternative_count", "ranker_admission_count_in_additive_records", "timing_status_counts", "source_to_mapped_proof_status_counts")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
