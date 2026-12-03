#!/usr/bin/env python3
"""Build a navigable catalog over frozen and additive authentic-source rows.

The catalog references immutable datasets and does not merge their source or
measurement protocols into a training table.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TRACK = ROOT / "runs/monolith-architecture-intelligence-v1"
OUT = TRACK / "source-expansion/verified-real-source-outcome-catalog-v2"
MAIN = TRACK / "dataset/multi-family-verified-source-outcomes-v2/records.jsonl"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def add_reference(row: dict, path: Path, tier: str) -> dict:
    source = row.get("source", {})
    ppa = row.get("ppa_outcome", {})
    timing_status = ppa.get("timing_status")
    if timing_status is None:
        timing_status = "measured" if ppa.get("timing_metric_value") is not None else "not_measured_or_unqualified"
    proof = row.get("verification", {})
    proof_status = proof.get("status")
    for key in ("source_to_mapped_bounded_equivalence",
                "source_to_final_mapped_bounded_equivalence",
                "source_to_final_mapping_proof"):
        if isinstance(proof.get(key), dict):
            proof_status = proof[key].get("status", proof_status)
            break
    proof_status = proof_status or "see_record"
    return {
        "design_id": row.get("record_id", row.get("design_id")),
        "source_family": source.get("family", row.get("source_family")),
        "source_commit": source.get("commit", row.get("source_commit")),
        "source_sha256": source.get("source_sha256"),
        "provenance_tier": tier,
        "source_outcome_record": rel(path),
        "source_outcome_record_sha256": sha(path),
        "architecture_graph_record_id": (row.get("architecture_graph", {}).get("record_id")
                                          or row.get("source_graph", {}).get("record_id")
                                          or row.get("graph_record_id")),
        "mapped_area_library_units": (ppa.get("mapped_cell_area_library_units_after_repair")
                                       or ppa.get("mapped_cell_area_library_units")
                                       or ppa.get("area_library_units_after_buffer_repair")
                                       or ppa.get("area_library_units")),
        "operating_period_ns": (ppa.get("operating_period_ns")
                                or ppa.get("timing_metric_value")),
        "timing_status": timing_status,
        "timing_metric": ppa.get("timing_metric"),
        "source_to_mapped_proof_status": proof_status,
        "same_spec_architecture_alternative": bool(row.get("architecture_alternative", False)),
        "source_ranker_admission": row.get("ranker_admission", row.get("dataset_admission", {}).get("eligible_for_same_spec_architecture_ranking", False)),
        "same_spec_architecture_ranker_admitted": bool(row.get("architecture_alternative", False)
                                                         and row.get("performance_improvement_established", False)),
    }


def main() -> None:
    records_path, summary_path = OUT / "refs.jsonl", OUT / "summary.json"
    if records_path.exists() or summary_path.exists():
        raise FileExistsError(f"Refusing to overwrite frozen catalog: {OUT}")
    rows = [json.loads(line) for line in MAIN.read_text().splitlines() if line.strip()]
    if len(rows) != 41:
        raise ValueError(f"Expected frozen 41-row source dataset, found {len(rows)}")
    refs = [add_reference(row, MAIN, "A_authentic_open_source_RTL_baseline") for row in rows]
    additional_paths = [
        TRACK / "source-expansion/nvdla-cmac-source-outcomes-v1/record.json",
        TRACK / "source-expansion/alexforencich-dsp-source-outcomes-v2/alexforencich_dsp__dsp_mult/record.json",
        TRACK / "source-expansion/alexforencich-dsp-source-outcomes-v2/alexforencich_dsp__dsp_iq_mult/record.json",
        TRACK / "source-expansion/voldemoriarty-pestream-source-outcomes-v2/record.json",
    ]
    for path in additional_paths:
        row = json.loads(path.read_text())
        refs.append(add_reference(row, path, row.get("provenance_tier", "A_authentic_open_source_RTL_baseline_additive")))
    ids = [row["design_id"] for row in refs]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate source design IDs in the 45-record catalog")
    OUT.mkdir(parents=True, exist_ok=True)
    records_payload = "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n"
                               for row in sorted(refs, key=lambda item: item["design_id"]))
    records_path.write_text(records_payload)
    families: dict[str, int] = {}
    for row in refs:
        families[row["source_family"]] = families.get(row["source_family"], 0) + 1
    summary = {
        "schema_version": "monolith-verified-real-source-outcome-catalog-v1",
        "dataset_id": "verified-real-source-outcome-catalog-v2",
        "status": "complete",
        "record_count": len(refs),
        "records_path": rel(records_path),
        "records_sha256": sha(records_path),
        "authentic_source_family_count": len(families),
        "records_by_family": dict(sorted(families.items())),
        "additional_records_outside_frozen_41_row_dataset": 4,
        "additional_families": ["alexforencich_dsp", "nvdla_cmac", "voldemoriarty_matmul"],
        "additional_measurement_summary": {
            "records_with_mapped_area": sum(r["mapped_area_library_units"] is not None for r in refs),
            "new_area_records": 4,
            "new_clean_sequential_timing_records": 3,
            "new_sequential_timing_drc_failures": 1,
            "new_bounded_source_to_mapped_proofs": 4,
        },
        "source_to_mapped_proof_status_counts": {
            status: sum(row["source_to_mapped_proof_status"] == status for row in refs)
            for status in sorted({row["source_to_mapped_proof_status"] for row in refs})
        },
        "timing_status_counts": {
            status: sum(row["timing_status"] == status for row in refs)
            for status in sorted({row["timing_status"] for row in refs})
        },
        "architecture_alternative_count": sum(r["same_spec_architecture_alternative"] for r in refs),
        "ranker_admission_count_in_additive_records": 0,
        "interpretation": "A navigation index across the frozen four-family measured baseline dataset and four additive source outcomes from three further authentic RTL families. The additive rows remain separate; baseline modules are not same-spec architecture alternatives.",
        "separation_policy": {
            "frozen_main_dataset": rel(MAIN),
            "additive_measurements_not_merged": True,
            "reason": "Different source manifests and measurement/verification protocols; source-level baselines do not establish architecture-search supervision.",
        },
        "limitations": [
            "Nangate45 results are pre-layout estimates without parasitics, power, or silicon evidence.",
            "DSP behavioral tests were not run; source-to-mapped proofs establish mapping fidelity only.",
            "PeStream has measured area and a bounded mapping proof, but its OpenSTA operating point is rejected for 568 max-capacitance and 773 max-slew violations.",
            "No verified same-spec architecture alternative has been added to the authentic source tier.",
        ],
    }
    summary_path.write_text(json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
