#!/usr/bin/env python3
"""Append newly qualified source outcomes to the frozen catalog v4 index."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TRACK = ROOT / "runs/monolith-architecture-intelligence-v1"
PARENT = TRACK / "source-expansion/verified-real-source-outcome-catalog-v4"
OUT = TRACK / "source-expansion/verified-real-source-outcome-catalog-v5"
ADDITIONS = (TRACK / "source-expansion/bgordeev-int8-matmul-source-outcomes-v2/summary.json",)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def new_ref(summary_path: Path, row: dict) -> dict:
    expansion = json.loads(summary_path.read_text())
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
    admission = record.get("dataset_admission", {})
    matched = admission.get("eligible_for_same_spec_architecture_ranking") is True
    pair_rel = expansion.get("matched_pair") if matched else None
    pair_path = ROOT / pair_rel if pair_rel else None
    if matched and (pair_path is None or not pair_path.is_file()):
        raise ValueError(f"Matched-pair receipt is missing: {pair_path}")
    return {
        "architecture_graph_record_id": record["architecture_graph"]["sha256"],
        "configuration_parameters": src.get("parameters", {}),
        "design_id": record["record_id"],
        "mapped_area_library_units": ppa.get("mapped_cell_area_library_units_after_repair",
                                               ppa.get("mapped_cell_area_library_units")),
        "operating_period_ns": ppa.get("operating_period_ns"),
        "provenance_tier": record["provenance_tier"],
        "same_spec_architecture_alternative": matched,
        "same_spec_architecture_ranker_admitted": matched,
        "same_spec_architecture_pair_id": admission.get("matched_pair_id"),
        "same_spec_architecture_pair_record": pair_rel,
        "same_spec_architecture_pair_record_sha256": sha(pair_path) if pair_path else None,
        "source_commit": src.get("commit"),
        "source_family": src.get("family"),
        "source_outcome_record": rel(record_path),
        "source_outcome_record_sha256": sha(record_path),
        "source_ranker_admission": "matched_same_spec_pair_label" if matched else "none_single_source_baseline",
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
    if len(additions) != 2:
        raise ValueError(f"Expected two new qualified matched-pair records, found {len(additions)}")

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
        "dataset_id": "verified-real-source-outcome-catalog-v5",
        "status": "complete",
        "interpretation": (
            "Navigation index across the frozen four-family 41-row measured baseline dataset and "
            "additive authentic source outcomes from earlier catalogs, plus a new pinned N=4 "
            "signed-INT8/INT32 matrix-multiply pair. The new pair contains a sequential shared-MAC "
            "baseline and an output-stationary systolic design for the same workload; both passed "
            "finite source tests, reset-initialized source-to-map SAT, and clean matched Nangate45 "
            "timing. It is one same-spec pair label, not evidence of cross-family generalization."
        ),
        "record_count": len(refs),
        "authentic_source_family_count": len(counts),
        "records_by_family": counts,
        "additional_records_outside_frozen_41_row_dataset": 12,
        "additional_families": list(parent_summary["additional_families"]) + ["bgordeev_int8_matmul"],
        "architecture_alternative_count": 1,
        "architecture_alternative_record_count": 2,
        "same_spec_architecture_pair_count": 1,
        "ranker_admission_count_in_additive_records": 1,
        "source_to_mapped_proof_status_counts": proof_counts,
        "timing_status_counts": timing_counts,
        "additional_measurement_summary": {
            "new_area_records": 12,
            "new_clean_sequential_timing_records": 10,
            "new_fixed_target_timing_passes": 1,
            "new_sequential_timing_drc_failures": 1,
            "records_with_mapped_area": len(refs),
            "new_outcomes_since_catalog_v3": 7,
            "new_outcomes_since_catalog_v4": len(additions),
            "new_same_spec_pair_labels": 1,
        },
        "new_outcomes": additions,
        "separation_policy": {
            "frozen_main_dataset": parent_summary["separation_policy"]["frozen_main_dataset"],
            "catalog_v4": rel(PARENT / "summary.json"),
            "catalog_v4_sha256": sha(PARENT / "summary.json"),
            "additive_measurements_not_merged": True,
            "reason": "The frozen and parent datasets retain their own source manifests and protocols. The TMS N=4/6/8 rows remain one family-level size sweep. Only the two new Bgordeev rows are alternatives for one exactly matched N=4 workload; they remain one family group and provide one pairwise label.",
        },
        "limitations": list(parent_summary["limitations"]) + [
            "The two CIC RTL blocks have mapping-fidelity SAT proofs and Nangate45 timing, but their upstream MyHDL behavior tests were unavailable.",
            "The three TMS configurations pass 10 or 11 finite matrix checks and two-cycle mapping-fidelity SAT; they do not prove the full specification unboundedly.",
            "TMS timing holds its asynchronous reset inactive for steady-state timing and excludes reset transitions and recovery/removal.",
            "The TMS N=4/6/8 sweep is correlated configuration data, not three independent design families or pairwise ranking supervision.",
            "The Bgordeev pair has one same-spec ranking label. Its finite test suite covers 14 result/cross-engine assertions over repeated transactions; mapping SAT is two cycles after an explicit reset pulse and release, not an unbounded design-specification proof.",
            "The Bgordeev sequential/systolic alternatives are from one author and one family; the pair does not support held-out-family generalization or justify starting model training.",
            "All new Nangate45 measurements are pre-layout estimates without parasitics, power, or silicon evidence.",
        ],
        "records_path": rel(refs_path),
        "records_sha256": sha(refs_path),
        "parent_catalog_records_sha256": parent_summary["records_sha256"],
        "reproduction_command": "python3 runs/monolith-architecture-intelligence-v1/training/build_verified_real_source_outcome_catalog_v5.py",
    }
    write_json(OUT / "summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("status", "record_count", "authentic_source_family_count", "records_by_family", "architecture_alternative_count", "ranker_admission_count_in_additive_records", "timing_status_counts", "source_to_mapped_proof_status_counts")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
