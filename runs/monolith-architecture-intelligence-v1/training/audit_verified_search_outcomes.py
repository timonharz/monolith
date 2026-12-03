"""Reconcile exported edit labels, provenance and split groups with their physical and authentic evidence."""
import argparse
import copy
import json
from collections import Counter
from pathlib import Path

from build_verified_search_outcomes import checked, read, ref, require, save
from validate_verified_v20 import audit as audit_authentic


def verify_row(row, pair):
    require(row["provenance_tier"] == "generated_verified_held_out_search" and row["authentic_source"] is False
            and row["training_eligible"] is False and row["independent_family_increment"] == 0, "Generated tier")
    require((row["functional_contract"], row["split_group"], row["family_task_component"]) ==
            (pair["functional_contract"], pair["study_group"], pair["source_family_task_connected_component"]), "Split or contract")
    parent = pair["candidates"][0]
    require(row["technology"] == pair["technology"] and row["upstream_commit"] == parent["source_commit"]
            and row["upstream_repository"] == parent["repository"], "Upstream identity")
    graph = read(checked(row["graph"]))
    require(graph["provenance"]["authentic_source"] is False and graph["provenance"]["augmentation"] is True
            and graph["independent_architecture"] is False and graph["training_eligible"] is False, "Graph tier")
    refs = [*row["sources"], row["source_manifest"], row["hierarchy"], row["technology"]["library_artifact"],
            row["authentic_support"], *row["source_and_final_proofs"].values(), *row["functional_workloads"].values()]
    for r in refs:
        checked(r)
    require(read(checked(row["source_manifest"]))["commit"] == row["upstream_commit"], "Wrong source pin")
    require(sorted(r["sha256"] for r in graph["provenance"]["source_files"]) == sorted(r["sha256"] for r in row["sources"])
            and graph["provenance"]["hierarchical_json_sha256"] == row["hierarchy"]["sha256"], "Wrong graph inputs")
    sy = read(checked(row["synthesis"]))
    tm = read(checked(row["timing"]))
    case = read(checked(row["physical_receipt"]))
    require(case["status"] == "qualified" and row["verification_passed"] and row["operating_point_qualified"], "Qualification")
    require(ref(checked(row["final_netlist"]))["sha256"] == sy["output_sha256"]["mapped.v"]
            == tm["verification"]["specification"]["mapped_verilog_sha256"], "Measured netlist differs")
    m = row["metrics"]
    require((m["area"], m["cells"], m["flip_flops"]) == tuple(sy["metrics"][s] for s in ("cell_area_library_units", "cell_count", "ff_count")),
            "Measured area or resource count")
    for field, measured in (("operating_period_ns", "operating_period_ns"), ("estimated_min_period_ns", "estimated_min_period_ns"),
                            ("setup_slack_ns", "verified_setup_slack_ns"), ("hold_slack_ns", "verified_hold_slack_ns")):
        require(m[field] == tm["metrics"][measured], "Measured period or slack")
    require(case["program"] == row["program"] and case["elapsed_seconds"] == row["evaluation_runtime_seconds"]
            and m["power_watts"] is None, "Program, runtime or power label")
    uart = row["task"] == "uart_transmit_fixed_8n1"
    require(m["latency_cycles"] == case["metrics"]["frame_latency_cycles" if uart else "latency_cycles"]
            and m["initiation_interval_cycles"] == case["metrics"]["initiation_interval_cycles" if uart else "ii_cycles"]
            and m["latency_ns"] == case["metrics"]["latency_ns"]
            and m["bytes_per_second"] == case["metrics"]["sustained_bytes_per_second" if uart else "bytes_per_second"], "Service label")
    return refs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    path = a.dataset.resolve() / "summary.json"
    summary = read(path)
    frozen = checked(summary["authentic_dataset"])
    require(audit_authentic(frozen.parent) == read(checked(summary["authentic_quality_audit"])), "Authentic dataset changed")
    pairs = {r["comparison_id"]: r for r in map(json.loads, frozen.read_text().splitlines())}
    original_maps = {c["mapped_netlist"]["sha256"] for p in pairs.values() if p["label_eligible"]
                     for c in p["candidates"] if "mapped_netlist" in c}
    exported = list(map(json.loads, checked(summary["outcomes"]).read_text().splitlines()))
    require(len({r["id"] for r in exported}) == len(exported) == summary["generated_qualified_rows"]
            and not original_maps.intersection(r["final_netlist"]["sha256"] for r in exported), "Duplicated authentic or generated outcome")
    receipts = set()
    relations = Counter()
    for row in exported:
        for r in verify_row(row, pairs[row["authentic_comparison_id"]]):
            receipts.add(r["sha256"])
        for c in row["incumbent_comparisons"]:
            relations[(c["incumbent"], c["pareto_relation"])] += 1
    negatives = {}
    for field, value, reason in (("authentic_source", True, "Generated tier"), ("split_group", "new_component", "Split or contract"),
                                 ("metrics", {**exported[0]["metrics"], "area": 0.0}, "Measured area or resource count")):
        mutant = {**copy.deepcopy(exported[0]), field: value}
        try:
            verify_row(mutant, pairs[mutant["authentic_comparison_id"]])
        except ValueError as err:
            require(str(err) == reason, "Negative control failed for an unrelated reason")
            negatives[field] = reason
        else:
            raise ValueError(f"Corrupted row accepted: {field}")
    save(a.out, {"status": "passed", "driver": ref(Path(__file__)), "dataset": ref(path), "rows": len(exported),
                 "distinct_source_proof_workload_and_contract_artifacts_checked": len(receipts),
                 "rejected_mutations": negatives, "parent_relations": [{"parent": p, "relation": r, "count": n}
                 for (p,r), n in sorted(relations.items())]})
    print(len(exported), "qualified rows;", len(negatives), "incorrect exports rejected")


if __name__ == "__main__":
    main()
