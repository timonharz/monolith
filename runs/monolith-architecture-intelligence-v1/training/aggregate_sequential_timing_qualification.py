#!/usr/bin/env python3
"""Combine the immutable sequential timing attempts into one qualification."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TRACK = ROOT / "runs/monolith-architecture-intelligence-v1"
BASELINE_RECORDS = TRACK / "measurements/source-baselines/records.jsonl"
ATTEMPTS = (
    TRACK / "measurements/source-sequential-timing/attempt-iterative-repair-v1",
    TRACK / "measurements/source-sequential-timing/attempt-remaining-v1",
    TRACK / "measurements/source-sequential-timing/attempt-structural-repair-v1",
)
OUTPUT = TRACK / "measurements/source-sequential-timing/qualification-v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_baselines() -> dict[str, dict]:
    rows = [json.loads(line) for line in BASELINE_RECORDS.read_text().splitlines() if line.strip()]
    result = {row["source"]["design_id"]: row for row in rows}
    if len(rows) != 41 or len(result) != 41:
        raise ValueError("Expected all 41 frozen source-baseline measurement rows")
    return result


def write_immutable(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text() != payload:
            raise FileExistsError(f"Refusing to overwrite a different qualification artifact: {path}")
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(payload)
    temporary.replace(path)


def main() -> int:
    baselines = load_baselines()
    expected = {key for key, row in baselines.items() if row.get("mapped_state_cell_types")}
    found: dict[str, tuple[Path, dict, dict]] = {}
    campaigns = []
    for attempt in ATTEMPTS:
        summary_path = attempt / "summary.json"
        campaign_path = attempt / "campaign.json"
        if not summary_path.is_file() or not campaign_path.is_file():
            raise FileNotFoundError(f"Timing attempt is incomplete: {attempt}")
        summary = json.loads(summary_path.read_text())
        campaign = json.loads(campaign_path.read_text())
        if not summary.get("status") == "complete":
            raise ValueError(f"Timing attempt is incomplete: {attempt}")
        if campaign.get("protocol") != "monolith-v1-real1-sequential-source-timing-v1":
            raise ValueError(f"Unexpected campaign protocol: {attempt}")
        if not campaign.get("postmap_electrical_repair"):
            raise ValueError(f"Electrical repair was not enabled for qualification: {attempt}")
        if campaign.get("source_measurement_records_sha256") != sha256(BASELINE_RECORDS):
            raise ValueError(f"Attempt was not measured against the current frozen source ledger: {attempt}")
        campaign_info = {"summary": str(summary_path.relative_to(ROOT)),
                         "summary_sha256": sha256(summary_path),
                         "campaign": str(campaign_path.relative_to(ROOT)),
                         "campaign_sha256": sha256(campaign_path),
                         "design_count": summary["design_count"]}
        campaigns.append(campaign_info)
        for record_path_text in summary["records"]:
            record_path = ROOT / record_path_text
            record = json.loads(record_path.read_text())
            design_id = record["design_id"]
            if design_id not in expected:
                raise ValueError(f"Timing result is outside sequential source scope: {design_id}")
            previous = found.get(design_id)
            if previous is None:
                found[design_id] = (record_path, record, campaign_info)
            else:
                # Prefer the later clean result; preserve the earlier clean
                # result if a later exploratory attempt regresses.
                previous_measured = previous[1].get("timing_status") == "measured"
                current_measured = record.get("timing_status") == "measured"
                if current_measured or not previous_measured:
                    found[design_id] = (record_path, record, campaign_info)
    if set(found) != expected:
        raise ValueError(f"Sequential coverage mismatch; missing={sorted(expected - found.keys())}, extra={sorted(found.keys() - expected)}")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "records").mkdir(exist_ok=True)
    qualification_rows = []
    status_counts: dict[str, int] = {}
    for design_id in sorted(expected):
        record_path, record, campaign_info = found[design_id]
        baseline = baselines[design_id]
        issues = []
        if record["source_measurement_id"] != baseline["measurement_id"]:
            issues.append("source_measurement_id_mismatch")
        if record["source_manifest_sha256"] != baseline["source"]["source_manifest_sha256"]:
            issues.append("source_manifest_hash_mismatch")
        if record["synthesis_receipt_sha256"] != baseline["synthesis_receipt_sha256"]:
            issues.append("synthesis_receipt_hash_mismatch")
        if record["mapped_verilog_sha256"] != json.loads((ROOT / baseline["synthesis_receipt"]).read_text())["output_sha256"]["mapped.v"]:
            issues.append("mapped_netlist_hash_mismatch")
        if record["timing_status"] != "measured":
            issues.append("timing_not_measured_cleanly")
        timing_path = Path(record["timing_receipt"])
        if not timing_path.is_absolute():
            timing_path = ROOT / timing_path
        if not timing_path.is_file() or sha256(timing_path) != record["timing_receipt_sha256"]:
            issues.append("timing_receipt_hash_mismatch")
            timing = {}
        else:
            timing = json.loads(timing_path.read_text())
        electrical = timing.get("reference", {}).get("timing_data", {})
        for key in ("max_capacitance_violation_count", "max_fanout_violation_count", "max_slew_violation_count"):
            if electrical.get(key) != 0:
                issues.append(f"nonzero_or_missing_{key}")
        min_period = record.get("timing_metrics", {}).get("estimated_min_period_ns")
        if min_period is None or not math.isfinite(float(min_period)) or float(min_period) <= 0:
            issues.append("missing_finite_estimated_min_period")
        repair = record.get("postmap_repair")
        repair_proofs = []
        if repair:
            for item in repair.get("passes", []):
                if "buffer_count" not in item:
                    continue
                proof = item.get("equivalence", {})
                repair_proofs.append(proof.get("status"))
                if proof.get("status") != "pass":
                    issues.append("postmap_repair_equivalence_not_proven")
            if repair.get("final_timing_status") != "measured":
                issues.append("repaired_timing_not_measured")
        original_timing = json.loads((ROOT / record["original_timing_receipt"]).read_text())
        original_electrical = original_timing.get("reference", {}).get("timing_data", {})
        status_counts[record["timing_status"]] = status_counts.get(record["timing_status"], 0) + 1
        qualified = not issues
        row = {
            "design_id": design_id,
            "source_family": baseline["source"]["source_family"],
            "split_group": baseline["source"]["split_group"],
            "qualification_status": "qualified" if qualified else "excluded",
            "exclusion_reasons": issues,
            "timing_status": record["timing_status"],
            "source_measurement_id": record["source_measurement_id"],
            "source_hashes": record["source_file_hashes"],
            "synthesis_receipt": record["synthesis_receipt"],
            "synthesis_receipt_sha256": record["synthesis_receipt_sha256"],
            "original_mapped_verilog": record["mapped_verilog"],
            "original_mapped_verilog_sha256": record["mapped_verilog_sha256"],
            "original_timing_status": record["original_timing_status"],
            "original_electrical_violations": {
                key: original_electrical.get(key)
                for key in ("max_capacitance_violation_count", "max_fanout_violation_count", "max_slew_violation_count")
            },
            "postmap_repair": repair,
            "timing_receipt": str(timing_path.relative_to(ROOT)) if timing_path.is_absolute() else str(timing_path),
            "timing_receipt_sha256": record["timing_receipt_sha256"],
            "final_mapped_verilog": (repair.get("final_netlist") if repair else record["mapped_verilog"]),
            "final_mapped_verilog_sha256": (repair.get("final_netlist_sha256") if repair else record["mapped_verilog_sha256"]),
            "timing_metrics": record["timing_metrics"],
            "electrical_violations_after_repair": {
                key: electrical.get(key)
                for key in ("max_capacitance_violation_count", "max_fanout_violation_count", "max_slew_violation_count")
            },
            "profile": record["profile"],
            "campaign": campaign_info["campaign"],
            "campaign_sha256": campaign_info["campaign_sha256"],
            "timing_attempt_record": str(record_path.relative_to(ROOT)),
            "timing_attempt_record_sha256": sha256(record_path),
            "postmap_equivalence_statuses": repair_proofs,
            "physical_parasitics": False,
            "prelayout_only": True,
            "training_admission": "eligible_as_verified_source_baseline_PPA_anchor_only" if qualified else "excluded",
        }
        row_path = OUTPUT / "records" / f"{design_id}.json"
        write_immutable(row_path, json.dumps(row, sort_keys=True, indent=2, allow_nan=False) + "\n")
        qualification_rows.append({"design_id": design_id, "source_family": row["source_family"],
                                   "status": row["qualification_status"],
                                   "record": str(row_path.relative_to(ROOT)),
                                   "record_sha256": sha256(row_path),
                                   "exclusion_reasons": issues})
    family_counts: dict[str, int] = {}
    for row in qualification_rows:
        if row["status"] == "qualified":
            family_counts[row["source_family"]] = family_counts.get(row["source_family"], 0) + 1
    summary = {
        "schema_version": "monolith-v1-real1-sequential-timing-qualification-v1",
        "status": "complete" if len(found) == len(expected) else "incomplete",
        "design_count": len(found),
        "qualified_design_count": sum(row["status"] == "qualified" for row in qualification_rows),
        "excluded_design_count": sum(row["status"] != "qualified" for row in qualification_rows),
        "status_counts": status_counts,
        "qualified_by_family": family_counts,
        "family_count": len(family_counts),
        "source_baseline_records": str(BASELINE_RECORDS.relative_to(ROOT)),
        "source_baseline_records_sha256": sha256(BASELINE_RECORDS),
        "timing_protocol": "monolith-v0.3-sequential-sta-v3",
        "timing_campaigns": campaigns,
        "records": qualification_rows,
        "claim": "Single-clock pre-layout Nangate45 estimates from exact mapped source tops. All qualified rows have zero max-cap, max-fanout, and max-slew violations after optional equivalence-checked BUF_X1 fanout repair. This campaign does not add source RTL functional verification, routed timing, parasitics, power, or silicon claims.",
        "historical_source_baseline_records_modified": False,
    }
    summary_path = OUTPUT / "summary.json"
    write_immutable(summary_path, json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: summary[key] for key in ("status", "design_count", "qualified_design_count",
                                                    "excluded_design_count", "status_counts", "qualified_by_family")},
                     indent=2, sort_keys=True))
    return 0 if summary["excluded_design_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
