"""Budget-accounted discovery and model-free search over the same graph schema.

The online budget counts every call to ``evaluate``, including infeasible results.
Validation, duplicate lookup, predictor ranking and training are separate costs.
"""
from __future__ import annotations

import json
import hashlib
import math
from pathlib import Path
import random
from typing import Any

from .data import load_records, mutate, random_architecture
from .evaluator import EVALUATOR_VERSION, evaluate
from .graph import Architecture, GraphIndex, configuration_fingerprint, topology_fingerprint, validate_graph
from .reporting import (closest_training_example, metric_point, pareto_frontier, plot_benchmark,
                        plot_search, quality_curve, save_architecture_artifacts, write_json)
from .workload import ResourceBudget, Workload


METHODS = ("random", "evolutionary", "monolith")
CONCLUSIONS = {
    "new_parameter_configuration": "Different bounded attributes and/or typed wiring from every training graph, checked by attributed isomorphism.",
    "new_topology": "Typed directed graph absent from training, checked by typed graph isomorphism; renumbering does not qualify.",
    "better_under_this_evaluator": "A lower feasible objective under the same analytical assumptions and resource limits; requires a directly evaluated comparison.",
    "limits": "None of these establishes a new computational principle, physical correctness, or a manufacturable chip.",
}


def _training_records(run_dir: Path, provided: list[dict] | None) -> list[dict]:
    if provided is not None:
        # Unsplit inputs are treated as explicitly supplied training references.
        return [record for record in provided if record.get("split", "train") == "train"]
    path = run_dir / "data" / "dataset.jsonl"
    return load_records(path, split="train") if path.exists() else []


def _offline_cost(run_dir: Path, training: list[dict]) -> dict:
    path = run_dir / "data" / "summary.json"
    summary = json.loads(path.read_text()) if path.exists() else {}
    calls = summary.get("evaluator_calls")
    return {
        "training_reference_records": len(training),
        "dataset_evaluator_calls": calls,
        "dataset_evaluator_calls_known": calls is not None,
        "accounting_note": "Training-data evaluations are offline and excluded from each online search budget. Random and evolutionary methods do not use training records to generate candidates; records are used only for novelty reporting.",
    }


def _training_digest(training: list[dict]) -> str:
    payload = "\n".join(sorted(json.dumps(record, sort_keys=True) for record in training))
    return hashlib.sha256(payload.encode()).hexdigest()


def _checkpoint_digest(checkpoint: Path) -> str:
    return hashlib.sha256(checkpoint.read_bytes()).hexdigest()


def verify_training_reference(checkpoint: str | Path | dict, training_records: list[dict]) -> dict:
    """Require the novelty/holdout corpus to be the checkpoint's training corpus.

    A different corpus would make training-relative novelty and unseen-workload
    claims misleading. After feedback is appended, resume training before using
    its new corpus as the reference. Checkpoint dictionaries avoid a second load.
    """
    from .learning import _record_digest
    if isinstance(checkpoint, dict):
        saved = checkpoint
    else:
        import torch
        saved = torch.load(Path(checkpoint), map_location="cpu", weights_only=False)
    expected = saved.get("training_digest")
    actual = _record_digest(training_records)
    if not expected or expected != actual:
        raise ValueError("Checkpoint training corpus does not match the supplied training reference. "
                         "Use the checkpoint's original run directory, or resume training after dataset feedback "
                         "before claiming training-relative novelty or unseen workloads.")
    return {"verified": True, "training_digest": actual, "training_reference_records": len(training_records)}


def _refresh_training_reference(summary: dict, records: list[dict], training: list[dict],
                                run_dir: Path, output: Path) -> None:
    """Recompute reference-only novelty after resuming; never re-evaluate graphs."""
    topologies, configurations, novel = GraphIndex(), GraphIndex(attributed=True), GraphIndex()
    for example in training:
        graph = Architecture.from_dict(example["architecture"])
        topologies.add(graph)
        configurations.add(graph)
    for record in records:
        graph = Architecture.from_dict(record["architecture"])
        record["novelty"] = {"new_topology": not topologies.contains(graph),
                             "new_parameter_configuration": not configurations.contains(graph),
                             "training_reference_available": bool(training)}
        if metric_point(record) is not None and record["novelty"]["new_topology"]:
            novel.add(graph)
    feasible = sorted((r for r in records if metric_point(r) is not None),
                      key=lambda r: r["evaluation"][summary["objective"]])
    summary["best_candidate"] = feasible[0] if feasible else None
    summary["new_feasible_topologies_relative_to_training"] = len(novel)
    summary["training_reference_digest"] = _training_digest(training)
    summary["offline_cost"] = _offline_cost(run_dir, training)
    (output / "candidates.jsonl").write_text("".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in records))
    write_json(output / "pareto.json", pareto_frontier(records))
    for rank, record in enumerate(feasible[:3], 1):
        closest = closest_training_example(Architecture.from_dict(record["architecture"]), training)
        if closest is not None:
            write_json(output / "top" / f"rank_{rank}_comparison.json", closest)
            save_architecture_artifacts(Architecture.from_dict(closest["training_architecture"]), output / "top", f"rank_{rank}_closest_training")


def _score_prediction(prediction: dict, objective: str, budget: ResourceBudget) -> float:
    value = prediction.get(objective)
    if value is None or not math.isfinite(float(value)):
        return math.inf
    area = prediction.get("area", 0)
    penalty = max(1., float(area) / budget.max_area) if area is not None else 1.
    return max(0., float(value)) * penalty


def _reference(records: list[dict]) -> tuple[float, float, float]:
    points = [metric_point(record) for record in records]
    points = [point for point in points if point is not None]
    return tuple(max(1., max((p[i] for p in points), default=1.) * 1.1) for i in range(3))


def _prediction_error(records: list[dict]) -> dict:
    answer: dict[str, Any] = {"evaluated_prediction_pairs": 0}
    selected = [r for r in records if metric_point(r) is not None and r.get("prediction")]
    answer["evaluated_prediction_pairs"] = len(selected)
    for name in ("latency", "energy", "area"):
        pairs = [(float(r["prediction"][name]), float(r["evaluation"][name]))
                 for r in selected if r["prediction"].get(name) is not None
                 and math.isfinite(float(r["prediction"][name]))]
        answer[name] = {
            "mae": sum(abs(p - y) for p, y in pairs) / len(pairs) if pairs else None,
            "mean_absolute_relative_error": sum(abs(p - y) / max(abs(y), 1e-12)
                                                for p, y in pairs) / len(pairs) if pairs else None,
        }
    answer["scope"] = "Only evaluated shortlist; selection biased. Held-out predictor metrics from training are reported separately."
    return answer


def run_search(method: str, workload: Workload, budget: ResourceBudget, evaluator_budget: int,
               run_dir: str | Path, seed: int = 42, objective: str = "latency",
               checkpoint: str | Path | None = None, device: str = "auto",
               training_records: list[dict] | None = None, *, max_proposals: int | None = None,
               shortlist_factor: int = 4, output_dir: str | Path | None = None) -> dict:
    """Run one method. Returned summary and all evaluated candidates are durable.

    No repair is applied. The learned decoder may constrain its actions, and the
    common validator rejects any remaining illegal graph. Search retries are
    capped independently of the online evaluator-call cap.
    """
    if method not in METHODS:
        raise ValueError(f"unknown search method {method!r}; expected {METHODS}")
    if objective not in ("latency", "energy"):
        raise ValueError("objective must be latency or energy")
    if evaluator_budget <= 0 or shortlist_factor <= 0:
        raise ValueError("evaluator_budget and shortlist_factor must be positive")
    run_dir = Path(run_dir)
    output = Path(output_dir) if output_dir is not None else run_dir / "search" / f"{method}_{workload.kind}"
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(checkpoint) if checkpoint is not None else run_dir / "checkpoints" / "latest.pt"
    if method == "monolith" and not checkpoint.is_file():
        raise FileNotFoundError(f"Monolith checkpoint missing: {checkpoint}. Train the model first; no random fallback is permitted.")
    inference_device = None
    if method == "monolith":
        from .learning import resolve_device
        inference_device = str(resolve_device(device))
    training = _training_records(run_dir, training_records)
    provenance = verify_training_reference(checkpoint, training) if method == "monolith" else None
    train_topologies, train_configurations = GraphIndex(), GraphIndex(attributed=True)
    for record in training:
        graph = Architecture.from_dict(record["architecture"])
        train_topologies.add(graph)
        train_configurations.add(graph)
    rng = random.Random(seed)
    maximum = max_proposals if max_proposals is not None else max(100, evaluator_budget * 30)
    if maximum <= 0:
        raise ValueError("max_proposals must be positive")
    counts = {"raw_proposals": 0, "invalid_proposals": 0, "duplicate_proposals": 0,
              "unique_valid_proposals": 0, "predictor_screened_out": 0,
              "evaluator_calls": 0, "executable_designs": 0, "feasible_designs": 0}
    seen = GraphIndex(attributed=True)
    feasible_topologies = GraphIndex()
    novel_feasible_topologies = GraphIndex()
    records: list[dict] = []
    population: list[dict] = []
    batch_number = 0

    def accept(proposal: dict, log) -> dict | None:
        graph = proposal["architecture"]
        counts["raw_proposals"] += 1
        errors = validate_graph(graph, max_nodes=budget.max_nodes)
        event = {"proposal": counts["raw_proposals"], "validation_errors": errors}
        if errors:
            counts["invalid_proposals"] += 1
            event["status"] = "invalid"
            log.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
            return None
        event["configuration_fingerprint"] = configuration_fingerprint(graph)
        if not seen.add(graph):
            counts["duplicate_proposals"] += 1
            event["status"] = "duplicate"
            log.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
            return None
        counts["unique_valid_proposals"] += 1
        event["status"] = "valid_unique"
        log.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
        proposal["proposal"] = counts["raw_proposals"]
        return proposal

    with (output / "proposals.jsonl").open("w") as proposal_log, (output / "candidates.jsonl").open("w") as candidates:
        while counts["evaluator_calls"] < evaluator_budget and counts["raw_proposals"] < maximum:
            remaining = evaluator_budget - counts["evaluator_calls"]
            available = maximum - counts["raw_proposals"]
            if method == "monolith":
                from .learning import sample_candidates
                pool_size = min(available, max(16, min(remaining, 64) * shortlist_factor))
                raw = sample_candidates(checkpoint, workload, budget, pool_size, device=device,
                                        seed=seed + batch_number, objective=objective)
                batch_number += 1
                if len(raw) != pool_size:
                    raise RuntimeError(f"Model sampler returned {len(raw)} of {pool_size} requested raw proposals; cannot account for hidden filtering")
            else:
                if method == "evolutionary" and population and rng.random() < .85:
                    # Tournament selection over evaluator scores only.
                    contestants = rng.sample(population, min(3, len(population)))
                    parent = min(contestants, key=lambda p: p["evaluation"][objective])
                    graph = mutate(Architecture.from_dict(parent["architecture"]), rng, max_nodes=budget.max_nodes)
                else:
                    graph = random_architecture(rng, max_nodes=budget.max_nodes)
                raw = [{"architecture": graph, "prediction": None}]
            pool = [accepted for proposal in raw if (accepted := accept(proposal, proposal_log)) is not None]
            if method == "monolith":
                pool.sort(key=lambda p: _score_prediction(p.get("prediction") or {}, objective, budget))
                # Evaluate the best quarter of each pool (or all remaining calls),
                # never rank final output by these predictions.
                selection_size = min(remaining, max(1, math.ceil(len(pool) / shortlist_factor)))
                counts["predictor_screened_out"] += max(0, len(pool) - selection_size)
                pool = pool[:selection_size]
            for proposal in pool[:remaining]:
                graph = proposal["architecture"]
                result = evaluate(graph, workload, budget)
                counts["evaluator_calls"] += 1
                evaluation = result.to_dict()
                novel_topology = not train_topologies.contains(graph)
                novel_configuration = not train_configurations.contains(graph)
                record = {
                    "evaluator_call": counts["evaluator_calls"], "proposal": proposal["proposal"],
                    "method": method, "seed": seed, "architecture": graph.to_dict(),
                    "workload": workload.to_dict(), "budget": budget.to_dict(),
                    "objective": objective, "condition": {"objective": objective, "area_budget": budget.max_area},
                    "evaluator_version": EVALUATOR_VERSION, "evaluation": evaluation,
                    "prediction": proposal.get("prediction"),
                    "topology_fingerprint": topology_fingerprint(graph),
                    "configuration_fingerprint": configuration_fingerprint(graph),
                    "novelty": {"new_topology": novel_topology, "new_parameter_configuration": novel_configuration,
                                "training_reference_available": bool(training)},
                    "repair_applied": False,
                }
                candidates.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
                candidates.flush()
                records.append(record)
                counts["executable_designs"] += int(evaluation["executable"])
                if evaluation["feasible"]:
                    counts["feasible_designs"] += 1
                    feasible_topologies.add(graph)
                    if novel_topology:
                        novel_feasible_topologies.add(graph)
                    population.append(record)
                    population.sort(key=lambda p: p["evaluation"][objective])
                    population = population[:32]
    feasible = sorted((r for r in records if metric_point(r) is not None), key=lambda r: r["evaluation"][objective])
    best = feasible[0] if feasible else None
    frontier = pareto_frontier(records)
    reference = _reference(records)
    artifacts = []
    for rank, record in enumerate(feasible[:3], 1):
        graph = Architecture.from_dict(record["architecture"])
        saved = save_architecture_artifacts(graph, output / "top", f"rank_{rank}")
        closest = closest_training_example(graph, training)
        if closest is not None:
            comparison_path = output / "top" / f"rank_{rank}_comparison.json"
            write_json(comparison_path, closest)
            saved["closest_training_comparison"] = str(comparison_path)
            save_architecture_artifacts(Architecture.from_dict(closest["training_architecture"]),
                                        output / "top", f"rank_{rank}_closest_training")
        artifacts.append(saved)
    write_json(output / "pareto.json", frontier)
    plot_search(records, output / "pareto_and_objective.png", objective)
    summary = {
        "method": method, "workload": workload.to_dict(), "resource_budget": budget.to_dict(),
        "objective": objective, "seed": seed, "evaluator_version": EVALUATOR_VERSION,
        "inference_device": inference_device,
        "checkpoint_digest": _checkpoint_digest(checkpoint) if method == "monolith" else None,
        "training_reference_digest": _training_digest(training),
        "checkpoint_training_provenance": provenance,
        "online_evaluator_budget": evaluator_budget, "max_proposals": maximum, "counts": counts,
        "budget_exhausted": counts["evaluator_calls"] == evaluator_budget,
        "evaluator_call_shortfall": evaluator_budget - counts["evaluator_calls"],
        "shortfall_reason": "proposal cap reached" if counts["evaluator_calls"] < evaluator_budget else None,
        "unique_feasible_topologies": len(feasible_topologies),
        "new_feasible_topologies_relative_to_training": len(novel_feasible_topologies),
        "best_feasible_objective": best["evaluation"][objective] if best else None,
        "best_candidate": best, "pareto_size": len(frontier),
        "hypervolume_reference": list(reference),
        "hypervolume_reference_scope": "this search; benchmark replaces with shared workload reference",
        "quality_curve": quality_curve(records, reference, objective),
        "prediction_error": _prediction_error(records),
        "offline_cost": _offline_cost(run_dir, training), "repair_applied": False,
        "raw_validity_rate": (counts["raw_proposals"] - counts["invalid_proposals"]) / max(1, counts["raw_proposals"]),
        "post_repair_validity_rate": None,
        "design_space": "Common typed DAG schema, bounded attributes and max_nodes; proposal distributions differ. Random/evolutionary use mutated/composed seeds; Monolith uses learned constrained decoding. No model-free method reads training performance.",
        "conclusions": CONCLUSIONS,
        "artifacts": {"evaluated_candidates": str(output / "candidates.jsonl"),
                      "proposals": str(output / "proposals.jsonl"), "pareto": str(output / "pareto.json"),
                      "pareto_plot": str(output / "pareto_and_objective.png"), "top_candidates": artifacts},
    }
    write_json(output / "summary.json", summary)
    return summary


def run_benchmark(run_dir: str | Path, budget: int = 200, seed: int = 42,
                  device: str = "auto", objective: str = "latency",
                  resource_budget: ResourceBudget | None = None,
                  checkpoint: str | Path | None = None, *, workloads: list[Workload] | None = None,
                  max_proposals: int | None = None, resume: bool = False) -> dict:
    """One seed per method; repeated independent seeds are needed for evidence."""
    run_dir = Path(run_dir)
    resource_budget = resource_budget or ResourceBudget()
    workloads = workloads or [Workload(kind="matmul", m=96, n=96, k=96),
                             Workload(kind="elementwise", size=6144),
                             Workload(kind="reduction", size=12288)]
    training = _training_records(run_dir, None)
    # Use semantic features, not unused dimensions serialized by Workload.
    train_workloads = {tuple(Workload.from_dict(r["workload"]).features()) for r in training}
    overlap = [w.to_dict() for w in workloads if tuple(w.features()) in train_workloads]
    if overlap:
        raise ValueError(f"Benchmark workloads overlap training workloads: {overlap}. Choose unseen sizes.")
    checkpoint = Path(checkpoint) if checkpoint is not None else run_dir / "checkpoints" / "latest.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Benchmark requires all three methods; missing model checkpoint: {checkpoint}")
    from .learning import load_model
    model, saved_checkpoint = load_model(checkpoint, device=device)
    provenance = verify_training_reference(saved_checkpoint, training)
    if resource_budget.max_nodes > model.config.max_nodes:
        raise ValueError(f"Benchmark max_nodes={resource_budget.max_nodes} exceeds the trained decoder's "
                         f"capacity {model.config.max_nodes}. Use a common --max-nodes limit no larger "
                         "than the checkpoint or retrain a larger decoder.")
    del model
    summaries = []
    comparisons = []
    reused_calls = 0
    destination = run_dir / "benchmark"
    destination.mkdir(parents=True, exist_ok=True)
    for workload_index, workload in enumerate(workloads):
        local_summaries, pooled_records = [], []
        for method in METHODS:
            method_dir = destination / f"{workload_index}_{workload.kind}" / method
            summary_path = method_dir / "summary.json"
            if resume and summary_path.exists():
                summary = json.loads(summary_path.read_text())
                expected = {"method": method, "workload": workload.to_dict(), "resource_budget": resource_budget.to_dict(),
                            "seed": seed + workload_index, "objective": objective,
                            "online_evaluator_budget": budget, "evaluator_version": EVALUATOR_VERSION,
                            "max_proposals": max_proposals if max_proposals is not None else max(100, budget * 30)}
                if any(summary.get(key) != value for key, value in expected.items()):
                    raise ValueError(f"Cannot resume incompatible benchmark summary: {summary_path}")
                if method == "monolith" and summary.get("checkpoint_digest") != _checkpoint_digest(checkpoint):
                    raise ValueError("Cannot resume model search from a different checkpoint; use a new run directory")
                reused_calls += summary["counts"]["evaluator_calls"]
            else:
                journal = method_dir / "candidates.jsonl"
                if resume and journal.exists() and journal.read_text().strip():
                    raise ValueError(f"Unfinished search journal at {journal}; preserve and account for its calls "
                                     "before starting a separate experiment. Only completed method searches can resume.")
                summary = run_search(method, workload, resource_budget, budget, run_dir,
                                     seed=seed + workload_index, objective=objective, checkpoint=checkpoint,
                                     device=device, training_records=training, max_proposals=max_proposals,
                                     output_dir=method_dir)
            records = [json.loads(line) for line in Path(summary["artifacts"]["evaluated_candidates"]).read_text().splitlines()]
            if len(records) != summary["counts"]["evaluator_calls"]:
                raise ValueError(f"Candidate journal disagrees with recorded evaluator count: {method_dir}")
            if summary.get("training_reference_digest") != _training_digest(training):
                _refresh_training_reference(summary, records, training, run_dir, method_dir)
            local_summaries.append((summary, records, method_dir))
            pooled_records.extend(records)
        reference = _reference(pooled_records)
        values = {summary["method"]: summary["best_feasible_objective"] for summary, _, _ in local_summaries}
        finite_values = {key: value for key, value in values.items() if value is not None}
        winner = min(finite_values, key=finite_values.get) if finite_values else None
        comparisons.append({"workload": workload.to_dict(), "best_feasible_objectives": values,
                            "winner_under_this_evaluator": winner,
                            "monolith_better_than_both_baselines": (values["monolith"] is not None and
                              all(values[key] is not None and values["monolith"] < values[key]
                                  for key in ("random", "evolutionary"))),
                            "hypervolume_reference": list(reference)})
        for summary, records, method_dir in local_summaries:
            summary["hypervolume_reference"] = list(reference)
            summary["hypervolume_reference_scope"] = "fixed common reference from all methods on this workload"
            summary["quality_curve"] = quality_curve(records, reference, objective)
            write_json(method_dir / "summary.json", summary)
            summaries.append(summary)
    plot_benchmark(summaries, destination / "baseline_comparison.png")
    result = {"model_id": "monolith-v0", "objective": objective, "seed": seed,
              "online_evaluator_budget_per_method_per_workload": budget,
              "total_online_evaluator_calls": sum(s["counts"]["evaluator_calls"] for s in summaries),
              "reused_completed_evaluator_calls": reused_calls,
              "new_evaluator_calls_this_invocation": sum(s["counts"]["evaluator_calls"] for s in summaries) - reused_calls,
              "offline_cost": _offline_cost(run_dir, training),
              "checkpoint_training_provenance": provenance,
              "held_out_workload_sizes_checked": True,
              "resource_budget": resource_budget.to_dict(), "comparisons": comparisons,
              "runs": summaries, "conclusions": CONCLUSIONS,
              "evidence_limit": "Single-seed prototype benchmark. Repeat seeds and enlarge held-out tests before claiming learning helps.",
              "comparison_plot": str(destination / "baseline_comparison.png")}
    write_json(destination / "summary.json", result)
    return result
