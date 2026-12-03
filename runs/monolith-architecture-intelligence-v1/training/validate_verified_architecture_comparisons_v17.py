#!/usr/bin/env python3
"""Audit the CVA6/Ibex addition and leakage grouping beyond generic schema checks."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess

from build_verified_architecture_comparisons_v10 import save
from validate_verified_architecture_comparisons_v1 import check_artifact, rooted, sha


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "runs/monolith-architecture-intelligence-v1"
PARENT = RUN / "dataset/verified-architecture-comparisons-v16"
DATASET = RUN / "dataset/verified-architecture-comparisons-v17"
PAIR = RUN / "source-expansion/cva6-ibex-register-file-pair-v1"
TIER = "A_authentic_open_source_same_spec_architecture_pair"


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def leakage_components(authentic: list[dict]) -> list[list[str]]:
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        parent.setdefault(node, node)
        if parent[node] != node:
            parent[node] = find(parent[node])
        return parent[node]

    def union(a: str, b: str) -> None:
        parent[find(a)] = find(b)

    for row in authentic:
        task = f"task:{row['functional_task_group']}"
        for family in row["source_family_identity"]:
            union(task, f"family:{family}")
    components: dict[str, list[str]] = {}
    for row in authentic:
        components.setdefault(find(f"task:{row['functional_task_group']}"), []).append(row["comparison_id"])
    return sorted(sorted(ids) for ids in components.values())


def main() -> None:
    checks: list[dict] = []
    manifest = load(DATASET / "manifest.json")
    if manifest["dataset_id"] != "verified-architecture-comparisons-v17":
        raise ValueError("Wrong dataset manifest")
    if sha(rooted(manifest["builder_path"])) != manifest["builder_sha256"]:
        raise ValueError("Builder source changed after dataset creation")
    for key in ("records", "summary", "quarantine"):
        if sha(rooted(manifest[f"{key}_path"])) != manifest[f"{key}_sha256"]:
            raise ValueError(f"Dataset {key} bytes changed")
    for reference in manifest["parent_artifacts"]:
        check_artifact(reference, f"parent:{reference['path']}", checks)
    check_artifact(manifest["new_qualification"], "new_qualification", checks)
    parent_records = (PARENT / "comparisons.jsonl").read_bytes()
    current_records = (DATASET / "comparisons.jsonl").read_bytes()
    if not current_records.startswith(parent_records):
        raise ValueError("Frozen v16 comparison rows changed")
    if (DATASET / "quarantined-comparisons.jsonl").read_bytes() != \
       (PARENT / "quarantined-comparisons.jsonl").read_bytes():
        raise ValueError("Frozen quarantine rows changed")
    all_rows = rows(DATASET / "comparisons.jsonl")
    new = all_rows[-1]
    qual = load(PAIR / "qualification-v2/result.json")
    pins = load(PAIR / "source-pins-v2.json")
    if (len(all_rows) != 9 or new["comparison_id"] != qual["pair_id"] or
            qual["quality_audit"]["passed_check_count"] != 52 or
            pins["cva6"]["repository"] != "https://github.com/openhwfoundation/cva6" or
            pins["provenance_correction"]["hardware_labels_changed"] is not False):
        raise ValueError("New pair or corrected source provenance changed")
    origin = subprocess.run(["git", "-C", str(PAIR.parent / "upstream/cva6-v5.3.0"),
                             "remote", "get-url", "origin"], check=True,
                            capture_output=True, text=True).stdout.strip()
    if origin != pins["provenance_correction"]["authoritative_pinned_git_remote"]:
        raise ValueError("CVA6 pinned checkout origin changed")
    for name in ("cva6", "ibex"):
        base = PAIR / "candidates" / name
        candidate = next(c for c in new["candidates"] if c["source_family"] == name)
        item = qual["candidates"][name]
        graph = load(ROOT / item["graph"]["path"])
        prior_graph = load(base / "graph.json")
        if (graph["source_netlist_sha256"] != prior_graph["source_netlist_sha256"] or
                graph["modules"] != prior_graph["modules"] or
                graph["provenance"]["source_manifest"]["sha256"] != sha(PAIR / "source-pins-v2.json")):
            raise ValueError(f"{name} provenance correction altered graph structure")
        for evidence in (candidate["graph_reference"], candidate["source_manifest"],
                         candidate["outcome_artifact"], candidate["timing"]["timing_receipt"],
                         candidate["verification"]["source_to_mapped"]["receipt"],
                         candidate["verification"]["mutation_control"]["receipt"]):
            check_artifact(evidence, f"{name}:{evidence['path']}", checks)
        map_result = load(base / "source-map-miter-v1/result.json")
        mutant = load(base / "source-map-mutant-v1/result.json")
        synth = load(base / "synthesis/result.json")
        timing = load(base / "timing/result.json")
        if (map_result["status"] != "pass" or map_result["proof_status"] != "PASS" or
                map_result["mapped"]["sha256"] != sha(Path(synth["mapped_verilog"])) or
                mutant["status"] != "expected_counterexample" or mutant["proof_status"] != "FAIL" or
                (base / "source-map-miter-v1/proof/status").read_text().split()[0] != "PASS" or
                (base / "source-map-mutant-v1/proof/status").read_text().split()[0] != "FAIL"):
            raise ValueError(f"{name} final-map or negative-control proof changed")
        if (timing["measurement_status"] != "measured" or
                timing["constraints"] != qual["timing_constraints"] or
                any(timing["verification"]["timing_data"][key] != 0 for key in
                    ("max_capacitance_violation_count", "max_fanout_violation_count",
                     "max_slew_violation_count"))):
            raise ValueError(f"{name} timing policy or electrical closure changed")
        performance = candidate["performance"]
        if (not math.isclose(performance["mapped_area_library_units_after_buffer_repair"],
                             synth["metrics"]["cell_area_library_units"], rel_tol=0, abs_tol=1e-9) or
                performance["minimum_period_ns"] != timing["metrics"]["estimated_min_period_ns"] or
                performance["operating_period_ns"] != timing["metrics"]["operating_period_ns"] or
                performance["asynchronous_read_latency_cycles"] != 0 or
                performance["mean_latency_cycles"] != 1 or
                performance["mean_initiation_interval_cycles"] != 1 or
                performance["transaction_count"] != 1021 or
                performance["power_watts"] is not None):
            raise ValueError(f"{name} label differs from measured hardware/workload")
    if (PAIR / "source-proof-v2/status").read_text().split()[0] != "PASS" or \
       (PAIR / "oracle-proof-v1/status").read_text().split()[0] != "PASS":
        raise ValueError("Source pair or independent oracle proof changed")
    workload = load(PAIR / "mapped-workload-v1/result.json")
    if (workload["status"] != "pass" or workload["clocked_write_accepts"] != 1021 or
            workload["consecutive_write_pairs"] != 1018 or
            workload["read_check_events"] != 2047):
        raise ValueError("Repeated transaction workload changed")
    summary = load(DATASET / "summary.json")
    authentic = [row for row in all_rows if row["provenance_tier"] == TIER]
    actual_components = leakage_components(authentic)
    declared_components = sorted(sorted(ids) for ids in
                                 summary["source_family_task_connected_components"].values())
    if (len(authentic) != 8 or len(actual_components) != 3 or
            actual_components != declared_components or
            summary["authentic_pair_count"] != 8 or
            summary["authentic_functional_task_group_count"] != 6 or
            summary["authentic_source_family_count"] != 10 or
            summary["record_count"] != 9 or
            summary["training_ready"] is not False or
            any(row["training_eligible"] for row in all_rows)):
        raise ValueError("Population, leakage grouping or training gate inaccurate")
    generic = load(DATASET / "quality-audit.json")
    if generic["status"] != "passed" or generic["checks_failed"] != 0:
        raise ValueError("Generic comparison validator did not pass")
    report = {
        "schema_version": "monolith-verified-architecture-comparison-quality-audit-v17",
        "status": "passed",
        "comparison_count": 9,
        "authentic_pair_count": 8,
        "functional_task_group_count": 6,
        "source_family_count": 10,
        "leakage_free_component_count": 3,
        "generic_checks_passed": generic["checks_passed"],
        "new_artifact_checks_passed": len(checks),
        "checks_failed": 0,
        "training_ready": False,
        "artifact_checks": checks,
        "claim_limit": "One verified CVA6/Ibex register-file implementation pair was added. Formal read-output proofs and clean Nangate45 timing support its labels. The FF-bank structures are similar, the measured margin is small, and only three independent leakage components remain; no ranker training or learned-search claim follows.",
    }
    save(DATASET / "quality-audit-v17.json",
         json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: report[key] for key in
                      ("status", "comparison_count", "authentic_pair_count",
                       "functional_task_group_count", "source_family_count",
                       "leakage_free_component_count", "generic_checks_passed",
                       "new_artifact_checks_passed", "training_ready")}, sort_keys=True))


if __name__ == "__main__":
    main()
