#!/usr/bin/env python3
"""Integrity and qualification validator for comparison dataset v1."""
from __future__ import annotations

import hashlib
import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATASET = ROOT / "runs/monolith-architecture-intelligence-v1/dataset/verified-architecture-comparisons-v1"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_sha(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def rooted(reference: str) -> Path:
    path = Path(reference)
    if not path.is_absolute():
        path = ROOT / path
    resolved = path.resolve()
    resolved.relative_to(ROOT)
    return resolved


def check_artifact(ref: dict, label: str, checks: list[dict]) -> None:
    path = rooted(ref["path"])
    actual = sha(path)
    ok = actual == ref["sha256"]
    checks.append({"check": label, "path": str(path.relative_to(ROOT)), "expected_sha256": ref["sha256"], "actual_sha256": actual, "passed": ok})
    if not ok:
        raise ValueError(f"Artifact hash mismatch: {path}")


def better(a: float, b: float, direction: str) -> int | None:
    if math.isclose(a, b, rel_tol=0.0, abs_tol=1e-12):
        return None
    return 0 if ((a < b) == (direction == "min")) else 1


def expected_front(candidates: list[dict]) -> list[str]:
    fields = [
        ("mapped_area_library_units_after_buffer_repair", "min"),
        ("minimum_period_ns", "min"),
        ("mean_latency_ns", "min"),
        ("mean_sustained_operations_per_second", "max"),
    ]
    front = []
    for i, candidate in enumerate(candidates):
        is_dominated = False
        for j, other in enumerate(candidates):
            if i == j:
                continue
            at_least_as_good = []
            strictly_better = False
            for field, direction in fields:
                a = other["performance"][field]
                b = candidate["performance"][field]
                at_least_as_good.append(a <= b if direction == "min" else a >= b)
                strictly_better |= a < b if direction == "min" else a > b
            if all(at_least_as_good) and strictly_better:
                is_dominated = True
                break
        if not is_dominated:
            front.append(candidate["candidate_id"])
    return front


def validate_candidate(candidate: dict, tier: str, checks: list[dict], graph_map: dict) -> None:
    for ref_key in ("source_manifest", "outcome_artifact"):
        check_artifact(candidate[ref_key], f"{candidate['candidate_id']}:{ref_key}", checks)
    for source in candidate.get("rtl_source_hashes", []):
        check_artifact(source, f"{candidate['candidate_id']}:rtl:{source['path']}", checks)
    check_artifact(candidate["technology"]["library_artifact"],
                   f"{candidate['candidate_id']}:technology_library", checks)
    if candidate["technology"]["library_artifact"]["sha256"] != candidate["technology"]["library_sha256"]:
        raise ValueError(f"Library artifact fingerprint mismatch for {candidate['candidate_id']}")

    graph = candidate["graph_reference"]
    if graph["kind"] == "source_graph_corpus_record":
        corpus = rooted(graph["corpus_path"])
        actual = sha(corpus)
        if actual != graph["corpus_sha256"]:
            raise ValueError(f"Graph corpus hash mismatch for {candidate['candidate_id']}")
        if graph["record_id"] not in graph_map:
            raise ValueError(f"Unknown source graph record {graph['record_id']}")
        checks.append({"check": f"{candidate['candidate_id']}:graph_record", "path": graph["corpus_path"], "passed": True})
    elif graph["kind"] == "yosys_hierarchical_graph":
        check_artifact(graph, f"{candidate['candidate_id']}:hierarchical_graph", checks)
    elif graph["kind"] == "generated_architecture_graph_in_parent_dataset":
        check_artifact(graph["parent_dataset_path"] and {
            "path": graph["parent_dataset_path"], "sha256": graph["parent_dataset_sha256"]
        }, f"{candidate['candidate_id']}:parent_graph_dataset", checks)
        check_artifact(graph["graph_artifact"], f"{candidate['candidate_id']}:generated_graph", checks)
        candidate_artifact = rooted(graph["parent_dataset_path"])
        parent = json.loads(candidate_artifact.read_text())
        records = parent.get("records", [])
        if not graph["json_pointer"].startswith("/records/"):
            raise ValueError("Generated graph JSON pointer is outside the records array")
        pointer_index = int(graph["json_pointer"].split("/")[2])
        row = records[pointer_index]
        if row["candidate_fingerprint"] != candidate["candidate_id"]:
            raise ValueError("Generated graph pointer resolves to another candidate")
        referenced = next((item for item in row["evidence"] if item["path"] == graph["graph_artifact"]["path"]), None)
        if referenced is None or referenced["sha256"] != graph["graph_fingerprint"]:
            raise ValueError("Generated graph fingerprint differs from its pinned compile artifact")
        if candidate["provenance_tier"] != "D_verified_generated_descendant_diagnostic_only":
            raise ValueError("Generated candidate has an incorrect provenance tier")
        for ref in candidate["verification"].get("evidence_artifacts", []):
            check_artifact(ref, f"{candidate['candidate_id']}:evidence:{ref['path']}", checks)
    else:
        raise ValueError(f"Unknown graph reference kind {graph['kind']}")

    timing = candidate["timing"]
    if timing["qualification_status"] != "qualified":
        raise ValueError(f"Unqualified timing point for {candidate['candidate_id']}")
    if timing["physical_parasitics"]:
        raise ValueError("This dataset does not admit routed/parasitic timing claims")
    if any(value not in (0, 0.0, None) for value in timing["electrical_violations"].values()):
        raise ValueError(f"Electrical timing failure remains for {candidate['candidate_id']}")
    check_artifact(timing["timing_receipt"], f"{candidate['candidate_id']}:opensta", checks)

    verification = candidate["verification"]
    if "source_to_mapped" in verification:
        if verification["source_to_mapped"]["status"] != "pass":
            raise ValueError(f"Source-to-map verification failed for {candidate['candidate_id']}")
        check_artifact(verification["source_to_mapped"]["receipt"], f"{candidate['candidate_id']}:mapping_proof", checks)
        if verification["functional_simulation"]["status"] != "passed":
            raise ValueError(f"Functional simulation failed for {candidate['candidate_id']}")
        check_artifact(verification["functional_simulation"]["receipt"], f"{candidate['candidate_id']}:behavior", checks)
        repair = verification.get("postmap_hold_repair")
        if repair is not None:
            if repair.get("status") != "pass" or repair.get("timing_constraints_modified") is not False:
                raise ValueError(f"Unqualified post-map repair for {candidate['candidate_id']}")
            check_artifact(repair["repair_receipt"], f"{candidate['candidate_id']}:hold_repair", checks)
            check_artifact(repair["equivalence_receipt"], f"{candidate['candidate_id']}:hold_repair_equivalence", checks)
        if "original_timing" in verification:
            check_artifact(verification["original_timing"], f"{candidate['candidate_id']}:original_timing", checks)
    else:
        if verification["bounded_multi_transaction_formal"] != "pass" or verification["finite_simulation"] != "pass":
            raise ValueError(f"Generated candidate verification failed for {candidate['candidate_id']}")

    performance = candidate["performance"]
    for name in ("mapped_area_library_units_after_buffer_repair", "minimum_period_ns", "operating_period_ns",
                 "mean_latency_cycles", "mean_latency_ns", "mean_initiation_interval_cycles",
                 "mean_sustained_operations_per_second"):
        value = performance.get(name)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid performance measurement {name} for {candidate['candidate_id']}")
    expected_latency_ns = performance["mean_latency_cycles"] * performance["operating_period_ns"]
    if not math.isclose(expected_latency_ns, performance["mean_latency_ns"], rel_tol=1e-9):
        raise ValueError(f"Latency derivation mismatch for {candidate['candidate_id']}")
    expected_rate = 1e9 / (performance["mean_initiation_interval_cycles"] * performance["operating_period_ns"])
    if not math.isclose(expected_rate, performance["mean_sustained_operations_per_second"], rel_tol=1e-8):
        raise ValueError(f"Throughput derivation mismatch for {candidate['candidate_id']}")
    if candidate["provenance_tier"] != tier:
        raise ValueError(f"Candidate provenance tier mismatches comparison {candidate['candidate_id']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        default=str(DATASET.relative_to(ROOT)),
        help="Dataset directory relative to the repository root (default: v1).",
    )
    dataset_dir = (ROOT / parser.parse_args().dataset).resolve()
    dataset_dir.relative_to(ROOT)
    checks: list[dict] = []
    manifest_path = dataset_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    records_path = rooted(manifest["records_path"])
    summary_path = rooted(manifest["summary_path"])
    if sha(records_path) != manifest["records_sha256"]:
        raise ValueError("Comparison JSONL hash differs from manifest")
    if sha(summary_path) != manifest["summary_sha256"]:
        raise ValueError("Comparison summary hash differs from manifest")
    if sha(rooted(manifest["builder_path"])) != manifest["builder_sha256"]:
        raise ValueError("Builder source hash differs from manifest")
    for parent in manifest["parent_artifacts"]:
        check_artifact(parent, f"parent:{parent['path']}", checks)
    source_graphs = [json.loads(line) for line in rooted("runs/monolith-architecture-intelligence-v1/dataset/source-architecture/graphs.jsonl").read_text().splitlines() if line.strip()]
    graph_map = {graph["record_id"]: graph for graph in source_graphs}
    rows = [json.loads(line) for line in records_path.read_text().splitlines() if line.strip()]
    if len(rows) != manifest["record_count"]:
        raise ValueError("Comparison record count differs from manifest")
    if len({row["comparison_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate comparison IDs")

    authentic_families = set()
    for row in rows:
        if row["data_split"] != "deferred_family_holdout":
            raise ValueError("Small comparison set must remain deferred from train/validation/test splits")
        if row["training_eligible"]:
            raise ValueError("No comparison is eligible for supervised fitting at this data size")
        if row["performance_is_not_scalarized"] is not True:
            raise ValueError("Area/timing/latency/throughput tradeoffs must remain separate")
        tier = row["provenance_tier"]
        if tier not in ("A_authentic_open_source_same_spec_architecture_pair", "D_verified_generated_descendant_diagnostic_only"):
            raise ValueError(f"Unrecognized provenance tier {tier}")
        if len(row["candidates"]) != 2:
            raise ValueError(f"Comparison must contain exactly two architecture alternatives: {row['comparison_id']}")
        if row["functional_contract"]["sha256"] != canonical_sha(row["functional_contract"]["definition"]):
            raise ValueError(f"Functional-contract hash mismatch: {row['comparison_id']}")
        if "pair_formal_equivalence" in row:
            if row["pair_formal_equivalence"]["status"] != "pass":
                raise ValueError(f"Pair-level arithmetic equivalence failed: {row['comparison_id']}")
            check_artifact(row["pair_formal_equivalence"]["receipt"],
                           f"{row['comparison_id']}:pair_formal_equivalence", checks)
        if len({candidate["functional_contract_sha256"] for candidate in row["candidates"]}) != 1:
            raise ValueError(f"Candidate contract mismatch: {row['comparison_id']}")
        if len({candidate["technology"]["library_sha256"] for candidate in row["candidates"]}) != 1:
            raise ValueError(f"Technology library mismatch: {row['comparison_id']}")
        if len({candidate["timing"]["timing_policy_sha256"] for candidate in row["candidates"]}) != 1:
            raise ValueError(f"Timing policy mismatch: {row['comparison_id']}")
        if len({candidate["timing"]["reference_clock_period_ns"] for candidate in row["candidates"]}) != 1:
            raise ValueError(f"Reference clock-policy mismatch: {row['comparison_id']}")
        for candidate in row["candidates"]:
            validate_candidate(candidate, tier, checks, graph_map)
        expected_preferences = {}
        objective_map = {
            "mapped_area_library_units": ("mapped_area_library_units_after_buffer_repair", "min"),
            "minimum_period_ns": ("minimum_period_ns", "min"),
            "mean_latency_ns": ("mean_latency_ns", "min"),
            "mean_initiation_interval_cycles": ("mean_initiation_interval_cycles", "min"),
            "mean_sustained_operations_per_second": ("mean_sustained_operations_per_second", "max"),
        }
        for objective, (field, direction) in objective_map.items():
            idx = better(row["candidates"][0]["performance"][field], row["candidates"][1]["performance"][field], direction)
            preferred = None if idx is None else row["candidates"][idx]["candidate_id"]
            expected_preferences[objective] = preferred
            if row["objective_preferences"][objective]["preferred_candidate_id"] != preferred:
                raise ValueError(f"Preference label mismatch for {row['comparison_id']} objective {objective}")
        if expected_front(row["candidates"]) != row["pareto_front_area_period_latency_throughput"]:
            raise ValueError(f"Pareto-front label mismatch for {row['comparison_id']}")
        if tier.startswith("A_"):
            authentic_families.update(row["source_family_identity"])
        elif any(candidate["license_spdx"] is not None for candidate in row["candidates"]):
            raise ValueError("Generated descendants must not be relabeled as upstream licensed source")

    summary = json.loads(summary_path.read_text())
    if summary["record_count"] != len(rows):
        raise ValueError("Summary count differs from dataset rows")
    if summary["authentic_source_family_count"] != len(authentic_families):
        raise ValueError("Summary authentic family count differs from qualified pairs")
    if summary["training_ready"] is not False:
        raise ValueError("Dataset falsely claims to be training-ready")

    report = {
        "schema_version": "monolith-verified-architecture-comparison-quality-audit-v1",
        "status": "passed",
        "comparison_count": len(rows),
        "authentic_pair_count": sum(row["provenance_tier"].startswith("A_") for row in rows),
        "generated_pair_count": sum(row["provenance_tier"].startswith("D_") for row in rows),
        "authentic_source_families": sorted(authentic_families),
        "training_ready": False,
        "checks_passed": len(checks),
        "checks_failed": 0,
        "checks": checks,
        "claim_limit": "All admitted pair records satisfy the recorded same-spec, verification, source/graph hash, Nangate45 timing-policy, electrical-closure, and metric-derivation gates. The records are too few and too family-concentrated for a learned ranker or generalization claim.",
    }
    report_path = dataset_dir / "quality-audit.json"
    report_path.write_text(json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: report[key] for key in ("status", "comparison_count", "authentic_pair_count", "generated_pair_count", "authentic_source_families", "training_ready", "checks_passed", "checks_failed")}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
