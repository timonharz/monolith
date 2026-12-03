"""Create a compact, hash-bound comparison for the N=2 Transformer-prior pilot."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[3]
V1 = ROOT / "runs/monolith-architecture-intelligence-v1"
PILOT = V1 / "search/transformer-prior-rerank-pilot"
POLICIES = ("trained_vae_first", "uniform_from_shared_pool", "transformer_prior",
            "random_transformer_prior")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text())


def percent_change(value: float, baseline: float) -> float:
    return (value / baseline - 1.0) * 100.0


def main():
    campaign = read_json(PILOT / "campaign.json")
    summary_path = PILOT / "summary.json"
    reference_path = PILOT / "reference-baselines.json"
    summary = read_json(summary_path)
    reference = read_json(reference_path)
    if summary.get("status") != "complete" or reference.get("status") != "complete":
        raise ValueError("Both the search and same-flow reference baseline campaigns must be complete")
    if summary["campaign"]["candidate_generator_sha256"] != campaign["candidate_generator_sha256"]:
        raise ValueError("Search summary and campaign generator identities differ")
    if summary["campaign"]["candidate_pool_size_per_slot"] != 4 or summary["candidate_count"] != 32:
        raise ValueError("Unexpected candidate-pool budget in this comparison")

    detail = {policy: [] for policy in POLICIES}
    for policy in POLICIES:
        paths = sorted((PILOT / "selections" / policy).glob("slot-*.json"))
        if len(paths) != 8:
            raise ValueError(f"Expected eight selected designs for {policy}")
        for path in paths:
            row = read_json(path)
            evaluation = row["evaluation"]
            metrics = evaluation.get("metrics", {})
            if evaluation.get("functional_passed") is not True or evaluation.get("synthesized") is not True:
                raise ValueError(f"An included selected design failed verification or synthesis: {path}")
            detail[policy].append({
                "slot": row["slot"], "candidate_id": row["selected_candidate_id"],
                "architecture_fingerprint": row["selected_architecture_fingerprint"],
                "evaluation_id": evaluation["evaluation_id"], "formal_proof": evaluation.get("formal_proof", False),
                "area": metrics.get("cell_area_library_units"),
                "latency_cycles": metrics.get("latency_cycles"),
                "initiation_interval_cycles": metrics.get("initiation_interval_cycles"),
                "operating_period_ns": metrics.get("operating_period_ns"),
                "execution_ns": metrics.get("estimated_execution_time_ns"),
                "matrices_per_second": metrics.get("estimated_matrices_per_second"),
                "timing_usable": metrics.get("timing_usable"),
                "verification_status": evaluation.get("verification", {}).get("status"),
            })

    policy_summary = {}
    for policy, rows in detail.items():
        policy_summary[policy] = {"selected_designs": len(rows), "unique_selected_graphs": len({r["architecture_fingerprint"] for r in rows}),
                                  "all_finite_simulations_passed": all(r["verification_status"] == "pass" for r in rows),
                                  "formal_proofs": sum(r["formal_proof"] is True for r in rows),
                                  "timing_closed": sum(r["timing_usable"] is True for r in rows),
                                  "area_library_units": {"minimum": min(r["area"] for r in rows),
                                                         "median": statistics.median(r["area"] for r in rows)},
                                  "transaction_latency_cycles": {"minimum": min(r["latency_cycles"] for r in rows),
                                                                 "median": statistics.median(r["latency_cycles"] for r in rows)},
                                  "initiation_interval_cycles": {"minimum": min(r["initiation_interval_cycles"] for r in rows),
                                                                 "median": statistics.median(r["initiation_interval_cycles"] for r in rows)},
                                  "timed_candidate_metrics": [r for r in rows if r["timing_usable"] is True]}

    references = {}
    for row in reference["baselines"]:
        metrics = row["evaluation"].get("metrics", {})
        references[row["architecture"]] = {"repository": row["repository"], "source_commit": row["source_commit"],
            "reference_class": row["reference_class"], "functional_passed": row["evaluation"].get("functional_passed"),
            "synthesized": row["evaluation"].get("synthesized"), "formal_proof": row["evaluation"].get("formal_proof", False),
            "area": metrics.get("cell_area_library_units"), "latency_cycles": metrics.get("latency_cycles"),
            "initiation_interval_cycles": metrics.get("initiation_interval_cycles"),
            "period_ns": metrics.get("operating_period_ns"), "execution_ns": metrics.get("estimated_execution_time_ns"),
            "matrices_per_second": metrics.get("estimated_matrices_per_second"),
            "timing_usable": metrics.get("timing_usable"),
            "evaluation_id": row["evaluation"]["evaluation_id"]}

    # Keep two concrete candidates as reference points: the model-selected
    # lowest-area timing-closed sample and the strongest uniform-pool point.
    transformer_example = next(row for row in detail["transformer_prior"]
                               if row["slot"] == 6)
    uniform_example = next(row for row in detail["uniform_from_shared_pool"]
                           if row["slot"] == 1)
    examples = {"transformer_prior_slot_6": transformer_example,
                "uniform_pool_slot_1": uniform_example}
    sequential = references["sequential"]
    systolic = references["systolic"]
    examples["relative_to_public_reference"] = {
        "transformer_prior_slot_6_vs_sequential": {
            "area_change_percent": percent_change(transformer_example["area"], sequential["area"]),
            "execution_time_change_percent": percent_change(transformer_example["execution_ns"], sequential["execution_ns"]),
            "throughput_change_percent": percent_change(transformer_example["matrices_per_second"], sequential["matrices_per_second"]),
        },
        "transformer_prior_slot_6_vs_systolic": {
            "area_change_percent": percent_change(transformer_example["area"], systolic["area"]),
            "execution_time_change_percent": percent_change(transformer_example["execution_ns"], systolic["execution_ns"]),
            "throughput_change_percent": percent_change(transformer_example["matrices_per_second"], systolic["matrices_per_second"]),
        },
        "uniform_pool_slot_1_vs_sequential": {
            "area_change_percent": percent_change(uniform_example["area"], sequential["area"]),
            "execution_time_change_percent": percent_change(uniform_example["execution_ns"], sequential["execution_ns"]),
            "throughput_change_percent": percent_change(uniform_example["matrices_per_second"], sequential["matrices_per_second"]),
        },
        "uniform_pool_slot_1_vs_systolic": {
            "area_change_percent": percent_change(uniform_example["area"], systolic["area"]),
            "execution_time_change_percent": percent_change(uniform_example["execution_ns"], systolic["execution_ns"]),
            "throughput_change_percent": percent_change(uniform_example["matrices_per_second"], systolic["matrices_per_second"]),
        },
    }
    result = {
        "schema_version": "monolith-v1-transformer-prior-reference-comparison-v1",
        "status": "complete",
        "campaign_sha256": sha(PILOT / "campaign.json"),
        "search_summary_sha256": sha(summary_path),
        "reference_baseline_sha256": sha(reference_path),
        "candidate_pool_sha256": summary["candidate_pool_sha256"],
        "shared_candidate_count": summary["candidate_count"],
        "unique_selected_architectures_across_policies": len({row["architecture_fingerprint"] for rows in detail.values() for row in rows}),
        "selected_candidate_count_across_policies": sum(len(rows) for rows in detail.values()),
        "source_family_policy": "One seed, one N=2 signed 8-bit / wrap32 workload; all policies use the same trained-VAE candidate pool per slot.",
        "policy_summary": policy_summary,
        "public_reference_baselines": references,
        "illustrative_paired_candidates": examples,
        "limitations": [
            "Eight selected designs per policy and one workload/seed are too few to establish stable ranking or search quality.",
            "Transformer pseudo-likelihood scored source-like node-type reconstruction, not area, delay, throughput, or power.",
            "The public source baselines are external references with authorship unverified; they are not treated as human-expert ground truth or pretraining data.",
            "All evaluations use a finite independent transaction testbench and none is a formal equivalence proof.",
            "The public-reference architecture and generated candidates share workload, Nangate45 library hash, limits and current evaluator. The current source baselines were re-run in this campaign, not imported as legacy labels.",
            "Reported periods/execution estimates are generic-library pre-layout values without routing parasitics.",
        ],
    }
    output = PILOT / "reference-comparison.json"
    output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({key: result[key] for key in ("status", "shared_candidate_count",
        "unique_selected_architectures_across_policies", "policy_summary", "public_reference_baselines",
        "illustrative_paired_candidates")}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
