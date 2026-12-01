"""Budgeted v0.3 architecture search using independent functional/EDA evidence.

Generated observations are inference records, never authentic training examples.
Every raw proposal is durable before an evaluator request. Cached evaluations
still spend a request slot; actual new tool invocations are accounted separately.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import time

from .architecture_graph import (SCHEMA_VERSION, architecture_fingerprint,
                                  architectures_isomorphic, build_architecture,
                                  matmul_workload, validate_architecture)

SEARCH_VERSION = "monolith-v0.3-architecture-search-v1"
METHODS = ("random", "evolutionary", "empirical", "untrained", "trained")
DEFAULT_SEEDS = (11, 23, 37)
DEFAULT_SIZES = (2, 4, 8)
COST_KEYS = ("synthesis_requests", "new_synthesis_calls", "verification_requests",
             "new_verification_calls", "timing_requests", "new_timing_calls",
             "new_tool_invocations", "recorded_tool_invocations")


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _event(path, event):
    with Path(path).open("a") as stream:
        stream.write(json.dumps({"wall_time_unix": time.time(), **event}, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


@contextmanager
def _lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".campaign.lock").open("a+") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"An architecture campaign already holds {directory}") from exc
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _freeze(path, value, resume):
    if path.exists():
        if not resume:
            raise FileExistsError(f"Campaign already exists: {path.parent}; use resume or a new campaign name")
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Campaign configuration changed: {path}; use a new campaign name")
    else:
        _write(path, value)


def architecture_constraints(matrix_size, supplied=None):
    result = {"max_compute_units": max(8, matrix_size * matrix_size),
              "max_register_bits": 65536, "max_cycles": 20000, "max_banks": 16}
    result.update(dict(supplied or {}))
    allowed = {"max_compute_units", "max_register_bits", "max_cycles", "max_units", "max_banks", "max_storage_bits"}
    if set(result) - allowed or any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in result.values()):
        raise ValueError("Architecture resource constraints must be known positive integer limits")
    return result


def candidate_body(graph):
    """Exact compiler-relevant body; conservative identity includes the schedule.

    This hash is not an architectural novelty test or a renaming-invariant proof.
    The shared backend may additionally reuse equivalent compiled inputs.
    """
    return {key: graph[key] for key in ("schema_version", "mode", "workload", "nodes", "edges", "hierarchy", "program")}


def _finite(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def measured_metrics(evaluation):
    """Only independently verified/synthesized outputs may enter any frontier."""
    verified = evaluation.get("functional_passed") is True
    synthesized = evaluation.get("synthesized") is True
    metrics = evaluation.get("metrics") or {}
    eligible = (verified and synthesized and evaluation.get("status") == "complete"
                and evaluation.get("mapped_resource_budget_passed") is not False)
    area = metrics.get("cell_area_library_units") if eligible else None
    cycles = metrics.get("latency_cycles") if eligible else None
    if isinstance(cycles, bool) or not isinstance(cycles, int) or cycles <= 0:
        cycles = None
    timing = evaluation.get("timing") or {}
    closed = eligible and timing.get("measurement_status") == "measured"
    period = metrics.get("operating_period_ns")
    execution = metrics.get("estimated_execution_time_ns")
    # Cross-check end-to-end execution rather than trusting a label or cycles.
    if not (closed and _finite(period) and period > 0 and _finite(cycles) and
            _finite(execution) and math.isclose(execution, period * cycles, rel_tol=1e-8, abs_tol=1e-8)):
        execution = None
        closed = False
    return {"eligible": eligible, "area": area if _finite(area) else None,
            "cycles": cycles if _finite(cycles) else None, "execution_ns": execution,
            "timing_closed": closed, "operating_period_ns": period if closed else None,
            "scope": "Liberty-mapped/pre-layout estimates and simulated transaction cycles; no silicon or energy claim"}


def _point(record, objectives):
    metrics = record.get("measured", {})
    values = tuple(metrics.get(name) for name in objectives)
    return values if metrics.get("eligible") and all(_finite(v) for v in values) else None


def pareto_architectures(records, objectives=("area", "execution_ns")):
    front = []
    for record in records:
        point = _point(record, objectives)
        if point is None:
            continue
        if any(all(x <= y for x, y in zip(_point(other, objectives), point)) for other in front):
            continue
        front = [other for other in front if not all(x <= y for x, y in zip(point, _point(other, objectives)))]
        front.append(record)
    return sorted(front, key=lambda row: _point(row, objectives))


def _identity(checkpoint):
    if checkpoint is None:
        return None
    path = Path(checkpoint).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Architecture generator checkpoint missing: {path}")
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _implementation_identity():
    names = ("architecture_search.py", "architecture_graph.py", "architecture_learning.py", "architecture_model.py",
             "architecture_compiler.py", "architecture_evaluation.py", "architecture_verification.py",
             "architecture_eda.py", "architecture_timing.py")
    return {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in names if Path(__file__).with_name(name).exists()}


def _offline_training_cost(root):
    path = root / "architecture-training" / "summary.json"
    saved = json.loads(path.read_text()) if path.exists() else {}
    return {"training_summary": str(path) if path.exists() else None,
            "training_total_seconds": saved.get("training_total_seconds"),
            "gradient_updates": saved.get("gradient_updates"), "parameter_count": saved.get("parameter_count"),
            "independent_training_families": saved.get("independent_training_families"),
            "supervised_measurement_targets": saved.get("supervised_measurement_targets"),
            "scope": "Offline corpus acquisition/extraction and EDA ledgers must additionally be counted; training seconds are not synthesis calls.",
            "authentic_corpus_unchanged_by_search": True}


def _sample(matrix_size, seed, method, checkpoint, constraints, device):
    from .architecture_learning import sample_architecture_decisions
    return sample_architecture_decisions(matrix_size, seed, method, checkpoint, constraints, device=device)


def mutate_decisions(decisions, matrix_size, rng, constraints):
    """One explicit local grammar edit; invalids/no-ops are retained and charged.

    Allocation edits can alter bank access, communication, hierarchy or schedule.
    Changes never regenerate a replacement graph after a failed composition.
    """
    plan = copy.deepcopy(decisions)
    fields = [name for name in ("k_orders", "unit_assignments", "bank_assignments", "reduction_trees",
                               "hierarchy_assignments")
              if name in plan]
    if not fields:
        return plan, {"action": "no_mutable_decisions", "changed": False}
    field = rng.choice(fields)
    detail = {"action": "mutate_decision", "field": field}
    if field == "k_orders":
        index = rng.randrange(len(plan[field]))
        if len(plan[field][index]) >= 2:
            a, b = rng.sample(range(len(plan[field][index])), 2)
            plan[field][index][a], plan[field][index][b] = plan[field][index][b], plan[field][index][a]
        detail["output"] = index
    elif field == "reduction_trees":
        index = rng.randrange(len(plan[field]))
        active = list(range(len(plan["chunk_sizes"][index])))
        while len(active) > 1:
            left, right = sorted(rng.sample(range(len(active)), 2))
            merged = [active[left], active[right]]
            active = [value for i, value in enumerate(active) if i not in (left, right)] + [merged]
        plan[field][index] = active[0]
        detail["output"] = index
    else:
        choices = [(key, values) for key, values in plan[field].items() if values]
        if choices:
            key, values = rng.choice(choices)
            position = rng.randrange(len(values))
            if field == "unit_assignments":
                limit = plan["unit_counts"].get(key, 0)
            elif field == "bank_assignments":
                limit = plan["bank_counts"].get(key, 0)
            else:
                limit = plan.get("hierarchy_groups", 1)
            if limit:
                # Match the shared composer's coverage mask: every allocated
                # bank/unit retains at least one address/task. A forced action
                # remains a charged no-op, never a hidden retry.
                options = list(range(limit))
                if field != "hierarchy_assignments" and values.count(values[position]) == 1:
                    options = [values[position]]
                values[position] = rng.choice(options)
            detail.update(kind=key, position=position)
    detail["changed"] = plan != decisions
    return plan, detail


def _propose(index, method, matrix_size, seed, constraints, checkpoint, device, prior, objective, proposer):
    proposal_seed = int(_digest({"seed": seed, "proposal": index})[:8], 16)
    rng = random.Random(proposal_seed)
    parents = [record for record in prior if _point(record, (objective,)) is not None and record.get("decisions")]
    if method == "evolutionary" and parents and rng.random() < .85:
        tournament = rng.sample(parents, min(3, len(parents)))
        parent = min(tournament, key=lambda row: row["measured"][objective])
        decisions, mutation = mutate_decisions(parent["decisions"], matrix_size, rng, constraints)
        result = {"decisions": decisions, "decision_trace": [mutation],
                  "provenance": {"proposal_method": method, "parent_proposal": parent["proposal_index"],
                                 "parent_body_digest": parent["body_digest"], "selection": "measured verified evaluator objective",
                                 "authentic_source": False, "inference_only": True},
                  "noop": not mutation["changed"]}
    else:
        source_method = "random" if method == "evolutionary" else method
        sampling_constraints = {**constraints, "objective": "area" if objective == "area" else "latency"}
        result = proposer(matrix_size, proposal_seed, source_method, checkpoint, sampling_constraints, device)
        result = {**result, "noop": False}
        if method == "evolutionary":
            result["provenance"] = {**result.get("provenance", {}), "proposal_method": method,
                                    "initialization": "fresh shared-grammar random proposal"}
    return proposal_seed, result


def _constraints_ok(report, constraints):
    fields = {"max_compute_units": "unit_count", "max_units": "unit_count", "max_register_bits": "storage_bits",
              "max_storage_bits": "storage_bits", "max_banks": "bank_count", "max_cycles": "cycles"}
    return [f"{key} exceeded" for key, limit in constraints.items() if report.get(fields[key], math.inf) > limit]


def _summary(config, records, directory, started):
    counts = {"raw_proposals": len(records), "invalid_proposals": 0, "noop_proposals": 0,
              "duplicate_proposals": 0, "valid_proposals": 0, "evaluation_requests": 0,
              "verified_candidates": 0, "synthesized_candidates": 0, "correctness_failures": 0,
              "timing_closed_candidates": 0, "budget_screened_proposals": 0,
              "resumed_reserved_requests": 0}
    costs = {key: 0 for key in COST_KEYS}
    active = {}
    unique_active, unique_whole = [], []
    curve, best = [], None
    for record in records:
        counts["noop_proposals"] += int(record.get("noop", False))
        counts["invalid_proposals"] += int(record.get("outcome") == "invalid")
        counts["duplicate_proposals"] += int(record.get("outcome") == "duplicate")
        counts["budget_screened_proposals"] += int(record.get("outcome") == "synthesis_cap")
        counts["valid_proposals"] += int(record.get("validation", {}).get("valid", False))
        requested = record.get("evaluation_requested", False)
        counts["evaluation_requests"] += int(requested)
        evaluation = record.get("evaluation") or {}
        counts["verified_candidates"] += int(evaluation.get("functional_passed") is True)
        counts["synthesized_candidates"] += int(evaluation.get("synthesized") is True)
        counts["correctness_failures"] += int(evaluation.get("status") == "verification_failed")
        counts["timing_closed_candidates"] += int(record.get("measured", {}).get("timing_closed", False))
        counts["resumed_reserved_requests"] += int(record.get("resumed_reserved_request", False))
        for key in COST_KEYS:
            value = evaluation.get("cost", {}).get(key, 0)
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                costs[key] += value
        if record.get("measured", {}).get("eligible"):
            graph = record["architecture"]
            for active_only, retained in ((False, unique_whole), (True, unique_active)):
                fingerprint = architecture_fingerprint(graph, active_only=active_only)
                matches = active.setdefault((active_only, fingerprint), [])
                if not any(architectures_isomorphic(graph, old, active_only=active_only) for old in matches):
                    matches.append(graph)
                    retained.append(record["proposal_index"])
        point = _point(record, (config["objective"],))
        if point is not None:
            best = point[0] if best is None else min(best, point[0])
        curve.append({"raw_proposals": record["proposal_index"] + 1,
                      "evaluation_requests": counts["evaluation_requests"],
                      "new_synthesis_calls": costs["new_synthesis_calls"], "best_objective": best})
    qualified = [r for r in records if _point(r, (config["objective"],)) is not None]
    best_record = min(qualified, key=lambda r: r["measured"][config["objective"]]) if qualified else None
    summary = {"search_version": SEARCH_VERSION, "config": config, "status": "complete",
               "counts": counts, "cost": costs,
               "raw_proposal_shortfall": config["proposal_budget"] - counts["raw_proposals"],
               "unused_evaluation_slots": config["synthesis_budget"] - counts["evaluation_requests"],
               "best_objective": best, "best_candidate": best_record,
               "unique_verified_whole_graphs": len(unique_whole), "unique_verified_active_graphs": len(unique_active),
               "active_graph_count_scope": "unique within this search; not novelty relative to authentic sources",
               "area_execution_pareto": [r["proposal_index"] for r in pareto_architectures(records)],
               "area_cycles_pareto": [r["proposal_index"] for r in pareto_architectures(records, ("area", "cycles"))],
               "quality_curve": curve, "elapsed_seconds_this_invocation": time.monotonic() - started,
               "generated_observations": str(directory / "observations.jsonl"),
               "ledger": str(directory / "ledger.jsonl"),
               "cost_accounting": {"request_slots_include_cache_hits": True,
                   "new_calls_after_interruption_may_be_lower_bound": counts["resumed_reserved_requests"] > 0,
                   "recorded_tool_invocations_scope": "Cumulative backend evidence per request, not deduplicated physical cost across shared cache hits.",
                   "interruption_note": "A resumed reservation may reuse a tool result completed before the interruption. Its recorded backend invocations remain evidence; new-call attribution must be reconciled with the global backend ledger."},
               "training_policy": "Generated search observations are inference-only and must never be ingested as authentic pretraining records.",
               "interpretation": "Area/cycles tradeoffs do not establish faster execution. Execution-time rank requires passed verification, complete mapping, measured closed timing and observed transaction cycles. No power/energy or new-computational-principle claim."}
    with (directory / "observations.jsonl").open("w") as stream:
        for record in records:
            stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
    _write(directory / "summary.json", summary)
    return summary


def run_architecture_search(run_dir, method="trained", matrix_size=4, seed=11, proposal_budget=100,
                            synthesis_budget=None, constraints=None, checkpoint=None, resume=True,
                            samples=8, timeout=180, objective="execution_ns", device="auto",
                            campaign_name="default", output_dir=None, evaluate_fn=None, proposer=None):
    """Run exactly the finite raw-proposal budget, preserving every rejection.

    ``synthesis_budget`` caps requests that could synthesize, not cache misses.
    An interrupted submitted proposal remains reserved; backend resume must
    return its completed cache entry or refuse the ambiguous job. No new graph
    replaces an interrupted one.
    """
    if method not in METHODS or objective not in ("execution_ns", "area", "cycles"):
        raise ValueError("Unknown architecture search method or objective")
    if matrix_size not in DEFAULT_SIZES or isinstance(matrix_size, bool):
        raise ValueError("The shared architecture grammar supports matrix sizes 2, 4 and 8")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("Search seed must be a nonnegative integer")
    synthesis_budget = proposal_budget if synthesis_budget is None else synthesis_budget
    for name, value in (("proposal_budget", proposal_budget), ("synthesis_budget", synthesis_budget), ("samples", samples)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", campaign_name):
        raise ValueError("campaign_name must use letters, digits, underscores or hyphens")
    workload = matmul_workload(matrix_size)
    constraints = architecture_constraints(matrix_size, constraints)
    run_dir = Path(run_dir).resolve()
    checkpoint = Path(checkpoint) if checkpoint else run_dir / "architecture-checkpoints" / "latest.pt"
    # Test injection is explicit. Production proposals always bind one concrete
    # checkpoint, including the random/empirical ablations' shared vocabulary.
    checkpoint_identity = _identity(checkpoint) if proposer is None else {"test_or_external_proposer": True}
    config = {"search_version": SEARCH_VERSION, "schema_version": SCHEMA_VERSION, "method": method,
              "workload": workload, "seed": seed, "proposal_budget": proposal_budget,
              "synthesis_budget": synthesis_budget, "constraints": constraints, "objective": objective,
              "checkpoint": checkpoint_identity, "implementation_sha256": _implementation_identity(),
              "samples": samples, "timeout": timeout, "device": device,
              "grammar": "shared architecture_learning decision composer", "campaign_name": campaign_name,
              "evaluator_policy": "shared evaluation-cache; identical library/settings/verification stimuli for paired seed",
              "training_observation_policy": "inference_only_not_authentic_training"}
    directory = Path(output_dir).resolve() if output_dir else run_dir / "architecture-search" / campaign_name / f"N{matrix_size}" / method / f"seed{seed}"
    proposer = proposer or _sample
    if evaluate_fn is None:
        from .architecture_evaluation import evaluate_architecture
        evaluate_fn = evaluate_architecture
    started = time.monotonic()
    with _lock(directory):
        _freeze(directory / "campaign.json", config, resume)
        prior, seen, requests = [], {}, 0
        for index in range(proposal_budget):
            record_path = directory / "proposals" / f"{index:05d}.json"
            if record_path.exists():
                record = json.loads(record_path.read_text())
                if record.get("proposal_index") != index or record.get("campaign_digest") != _digest(config):
                    raise ValueError(f"Proposal journal/configuration mismatch at {record_path}")
                if record.get("architecture") and _digest(candidate_body(record["architecture"])) != record.get("body_digest"):
                    raise ValueError(f"Proposal architecture changed at {record_path}")
            else:
                record = {"proposal_index": index, "campaign_digest": _digest(config), "method": method,
                          "seed": int(_digest({"seed": seed, "proposal": index})[:8], 16),
                          "phase": "planned", "authentic_training_record": False, "inference_only": True,
                          "evaluation_requested": False}
                try:
                    proposal_seed, proposed = _propose(index, method, matrix_size, seed, constraints, checkpoint,
                                                       device, prior, objective, proposer)
                    record.update(seed=proposal_seed, decisions=proposed.get("decisions"),
                                  decision_trace=proposed.get("decision_trace", []),
                                  provenance=proposed.get("provenance", {}), noop=proposed.get("noop", False))
                    if proposed.get("status") == "rejected" or proposed.get("decisions") is None:
                        raise ValueError(proposed.get("error") or "Proposer rejected its raw decision sequence")
                    graph = build_architecture(workload, proposed["decisions"], constraints=constraints)
                    validation = validate_architecture(graph)
                    validation["errors"] += _constraints_ok(validation, constraints) if validation["valid"] else []
                    validation["valid"] = validation["valid"] and not validation["errors"]
                    record.update(architecture=graph, validation=validation, body_digest=_digest(candidate_body(graph)))
                    if not validation["valid"]:
                        raise ValueError("; ".join(validation["errors"]))
                    if record["body_digest"] in seen:
                        record.update(outcome="duplicate", duplicate_of=seen[record["body_digest"]], phase="completed")
                    elif requests >= synthesis_budget:
                        record.update(outcome="synthesis_cap", phase="completed")
                    else:
                        record["outcome"] = "ready"
                except ValueError as exc:
                    record.update(outcome="invalid", error=str(exc), phase="completed")
                _write(record_path, record)
                _event(directory / "ledger.jsonl", {"event": "proposal_planned", "proposal_index": index,
                                                   "record": str(record_path), "outcome": record["outcome"]})
            if record.get("phase") != "completed":
                if not record.get("evaluation_requested"):
                    record.update(evaluation_requested=True, phase="requested", evaluation_request_id=_digest([_digest(config), index]))
                    _write(record_path, record)
                    _event(directory / "ledger.jsonl", {"event": "evaluation_requested", "proposal_index": index,
                                                        "request_id": record["evaluation_request_id"]})
                else:
                    record["resumed_reserved_request"] = True
                    _write(record_path, record)
                    _event(directory / "ledger.jsonl", {"event": "resume_reserved_request", "proposal_index": index,
                                                        "request_id": record["evaluation_request_id"]})
                try:
                    evaluation = evaluate_fn(record["architecture"], run_dir / "evaluation-cache", seed=seed,
                                             samples=samples, timeout=timeout, resume=True, constraints=constraints)
                except Exception as exc:
                    _event(directory / "ledger.jsonl", {"event": "evaluation_interrupted_or_error", "proposal_index": index,
                                                        "error": f"{type(exc).__name__}: {exc}",
                                                        "request_remains_reserved": True})
                    raise
                record.update(evaluation=evaluation, measured=measured_metrics(evaluation), phase="completed", outcome="evaluated")
                _write(record_path, record)
                _event(directory / "ledger.jsonl", {"event": "evaluation_completed", "proposal_index": index,
                                                    "backend_status": evaluation.get("status"), "cost": evaluation.get("cost", {})})
            if record.get("body_digest"):
                seen.setdefault(record["body_digest"], index)
            requests += int(record.get("evaluation_requested", False))
            prior.append(record)
            _write(directory / "progress.json", {"campaign_digest": _digest(config), "next_proposal": index + 1,
                                                 "evaluation_requests_reserved": requests})
        summary = _summary(config, prior, directory, started)
        summary["offline_training_cost"] = _offline_training_cost(run_dir)
        _write(directory / "summary.json", summary)
        _event(directory / "ledger.jsonl", {"event": "campaign_completed", "counts": summary["counts"], "cost": summary["cost"]})
        return summary


def run_architecture_benchmark(run_dir, matrix_sizes=DEFAULT_SIZES, seeds=DEFAULT_SEEDS, methods=METHODS,
                               proposal_budget=100, synthesis_budget=None, constraints=None, checkpoint=None,
                               resume=True, samples=8, timeout=180, objective="execution_ns", device="auto",
                               campaign_name="default", evaluate_fn=None, proposer=None):
    """Paired method/seed/workload campaign; human source baselines are separate."""
    matrix_sizes, seeds, methods = tuple(matrix_sizes), tuple(seeds), tuple(methods)
    if (not matrix_sizes or len(set(matrix_sizes)) != len(matrix_sizes)
            or any(isinstance(size, bool) or size not in DEFAULT_SIZES for size in matrix_sizes)):
        raise ValueError("Benchmark matrix sizes must be distinct members of 2, 4, 8")
    if (not seeds or len(set(seeds)) != len(seeds)
            or any(isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 for seed in seeds)):
        raise ValueError("Benchmark seeds must be distinct nonnegative integers")
    if not methods or len(set(methods)) != len(methods) or any(method not in METHODS for method in methods):
        raise ValueError("Benchmark methods must be distinct supported search methods")
    root = Path(run_dir).resolve()
    destination = root / "architecture-benchmarks" / campaign_name
    specification = {"search_version": SEARCH_VERSION, "matrix_sizes": list(matrix_sizes), "seeds": list(seeds),
                     "methods": list(methods), "proposal_budget_per_method_seed_size": proposal_budget,
                     "synthesis_budget_per_method_seed_size": proposal_budget if synthesis_budget is None else synthesis_budget,
                     "constraints_by_size": {str(n): architecture_constraints(n, constraints) for n in matrix_sizes},
                     "objective": objective, "samples": samples, "timeout": timeout, "device": device,
                     "implementation_sha256": _implementation_identity(),
                     "checkpoint": _identity(checkpoint or root / "architecture-checkpoints" / "latest.pt") if proposer is None else None}
    with _lock(destination):
        _freeze(destination / "campaign.json", specification, resume)
        runs = []
        for size in matrix_sizes:
            for seed in seeds:
                for method in methods:
                    summary = run_architecture_search(root, method, size, seed, proposal_budget, synthesis_budget,
                        constraints, checkpoint, resume, samples, timeout, objective, device, campaign_name,
                        output_dir=destination / f"N{size}" / f"seed{seed}" / method,
                        evaluate_fn=evaluate_fn, proposer=proposer)
                    runs.append(summary)
                    _write(destination / "progress.json", {"completed_runs": len(runs), "latest": summary["config"],
                                                           "planned_runs": len(matrix_sizes) * len(seeds) * len(methods)})
        comparisons = []
        for size in matrix_sizes:
            for seed in seeds:
                matched = [s for s in runs if s["config"]["workload"]["size"] == size and s["config"]["seed"] == seed]
                values = {s["config"]["method"]: s["best_objective"] for s in matched}
                known = {key: value for key, value in values.items() if value is not None}
                comparisons.append({"matrix_size": size, "seed": seed, "best_objectives": values,
                                    "winning_methods": [method for method, value in known.items() if value == min(known.values())] if known else [],
                                    "all_methods_have_eligible_measurement": len(known) == len(methods)})
        summary = {"search_version": SEARCH_VERSION, "status": "complete", "campaign": specification,
                   "runs": runs, "paired_comparisons": comparisons,
                   "total_cost": {key: sum(s["cost"][key] for s in runs) for key in COST_KEYS},
                   "total_raw_proposals": sum(s["counts"]["raw_proposals"] for s in runs),
                   "total_evaluation_requests": sum(s["counts"]["evaluation_requests"] for s in runs),
                   "offline_training_cost": _offline_training_cost(root),
                   "human_reference_scope": "Original human RTL baseline results must be joined from the common root evaluator; generated compiler designs are not human baselines.",
                   "interpretation": "Paired local EDA experiment. Novel hashes, reconstruction, functional verification and performance improvements are separate claims. No energy, routed-silicon or new-principle claim."}
        _write(destination / "summary.json", summary)
        return summary
