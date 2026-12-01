"""Fixed-candidate, fixed-mapping sensitivity analysis for Monolith research.

This independent harness rescales inspectable evaluator resource loads. It does
not mutate architectures, retrain models, or adapt routes to favor a method.
The identity scenario returns the original evaluator result exactly.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, fields
import copy
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import time

from .evaluator import EVALUATOR_VERSION, Evaluation, evaluate
from .graph import Architecture
from .reporting import _plotting
from .workload import ResourceBudget, Workload

SENSITIVITY_VERSION = "monolith-fixed-mapping-sensitivity-v0.2"
METHODS = ("random", "evolutionary", "monolith")


@dataclass(frozen=True)
class Assumptions:
    name: str = "baseline"
    memory_access: float = 1.0
    communication_latency: float = 1.0
    bandwidth: float = 1.0
    compute_throughput: float = 1.0
    contention: float = 1.0
    energy_arithmetic: float = 1.0
    energy_links: float = 1.0
    energy_memory: float = 1.0
    energy_offchip: float = 1.0
    energy_static: float = 1.0

    def __post_init__(self):
        for f in fields(self):
            if f.name == "name":
                continue
            value = getattr(self, f.name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{f.name} must be finite and positive")
        if self.contention < 1:
            raise ValueError("contention must be at least 1: baseline service already assumes ideal shared capacity")

    def is_identity(self) -> bool:
        return all(getattr(self, f.name) == 1.0 for f in fields(self) if f.name != "name")

    def maximum_change(self) -> float:
        return max(abs(getattr(self, f.name) - 1) for f in fields(self) if f.name != "name")

    def to_dict(self) -> dict:
        return asdict(self)


def default_scenarios() -> list[Assumptions]:
    """35 fixed scenarios; parameters apply identically to all methods."""
    result = [Assumptions()]
    for parameter in ("memory_access", "communication_latency", "bandwidth", "compute_throughput", "contention"):
        # Aggregate bytes / bandwidth is already the ideal shared-resource
        # service lower bound. Contention can add inefficiency, never grant
        # capacity above the unchanged bandwidth by reducing that service.
        values = (1.05, 1.1, 1.25, 1.5) if parameter == "contention" else (.75, .9, 1.1, 1.25)
        for value in values:
            result.append(Assumptions(name=f"{parameter}_{value:g}", **{parameter: value}))
    for parameter in ("energy_arithmetic", "energy_links", "energy_memory", "energy_offchip", "energy_static"):
        for value in (.75, 1.25):
            result.append(Assumptions(name=f"{parameter}_{value:g}", **{parameter: value}))
    for amount in (.1, .25):
        result.append(Assumptions(name=f"combined_adverse_{amount:g}", memory_access=1 + amount,
                                 communication_latency=1 + amount, bandwidth=1 - amount,
                                 compute_throughput=1 - amount, contention=1 + amount))
        result.append(Assumptions(name=f"combined_favorable_{amount:g}", memory_access=1 - amount,
                                 communication_latency=1 - amount, bandwidth=1 + amount,
                                 compute_throughput=1 + amount, contention=1.0))
    return result


def _flow_counts(details: dict) -> dict[str, Counter]:
    """Count independently mapped worker transfers using each shared resource.

    A transit node handles two byte services in the base model, but it counts as
    one contending flow per worker, avoiding an artificial second contender.
    """
    result = {phase: Counter() for phase in ("input", "partial", "output")}
    reduction = details.get("merge_node_id") is not None
    for assignment in details.get("assignments", []):
        paths = [("input", assignment.get("input_path", []), assignment.get("input_bytes", 0))]
        paths.append(("partial" if reduction else "output", assignment.get("output_path", []),
                      assignment.get("output_bytes", 0)))
        for phase, path, byte_count in paths:
            if byte_count <= 0 or len(path) < 2:
                continue
            result[phase].update(f"link:{a}->{b}" for a, b in zip(path, path[1:]))
            result[phase].update(f"node:{n}" for n in set(path))
            if phase in ("input", "output"):
                result[phase]["offchip"] += 1
    # A reduction has one final output stream. Its exact route need not be
    # reconstructed from assignment records: none of its resources is shared.
    if reduction:
        result["output"] = Counter({key: 1 for key in details.get("phases", {}).get("output", {}).get("resource_cycles", {})})
    return result


def rescore_evaluation(graph: Architecture, baseline: Evaluation | dict,
                       assumptions: Assumptions = Assumptions()) -> dict:
    """Rescore fixed placements/paths under alternative service assumptions.

    The graph and the baseline object are never modified. This is conditional
    sensitivity of the current mapping, not an independently optimizing compiler.
    """
    original = baseline.to_dict() if isinstance(baseline, Evaluation) else baseline
    result = copy.deepcopy(original)
    if assumptions.is_identity() or not result.get("executable") or result.get("latency") is None:
        return result
    details = result["details"]
    flows = _flow_counts(details)
    memory_ids = {str(node.id) for node in graph.nodes if node.kind in ("register", "scratchpad")}
    for phase_name, phase in details["phases"].items():
        resources = {}
        for resource_name, cycles in phase["resource_cycles"].items():
            value = cycles / assumptions.bandwidth
            if resource_name.startswith("node:") and resource_name[5:] in memory_ids:
                value *= assumptions.memory_access
            if flows.get(phase_name, {}).get(resource_name, 0) > 1:
                value *= assumptions.contention
            resources[resource_name] = value
        bottleneck = max(resources, key=lambda key: (resources[key], key)) if resources else "none"
        phase["resource_cycles"] = resources
        phase["service_cycles"] = resources.get(bottleneck, 0.0)
        phase["startup_cycles"] *= assumptions.communication_latency
        phase["cycles"] = phase["service_cycles"] + phase["startup_cycles"]
        phase["bottleneck"] = bottleneck
    details["compute_cycles"] /= assumptions.compute_throughput
    details["merge_cycles"] /= assumptions.compute_throughput
    for assignment in details.get("assignments", []):
        assignment["compute_cycles"] /= assumptions.compute_throughput
        assignment["ops_per_cycle"] *= assumptions.compute_throughput
    latency = max(1., sum(p["cycles"] for p in details["phases"].values()) +
                  details["compute_cycles"] + details["merge_cycles"])
    components = {f"{name}/{p['bottleneck']}": p["cycles"] for name, p in details["phases"].items()}
    components.update(compute=details["compute_cycles"], merge_compute=details["merge_cycles"])
    energy = details["energy_components"]
    for name in ("arithmetic", "links", "memory", "offchip", "static"):
        energy[name] *= getattr(assumptions, "energy_" + name)
    energy["static"] *= latency / original["latency"]
    result.update(latency=latency, energy=sum(energy.values()),
                  throughput=details["mapped_operations"] / latency,
                  utilization=min(1., original["utilization"] * original["latency"] /
                                  (latency * assumptions.compute_throughput)),
                  bottleneck=max(components, key=lambda key: (components[key], key)))
    details["sensitivity"] = {"version": SENSITIVITY_VERSION, "assumptions": assumptions.to_dict(),
                              "mapping": "fixed baseline placement and routes",
                              "contending_flow_counts": {k: dict(v) for k, v in flows.items()}}
    return result


def evaluate_sensitivity(graph: Architecture, workload: Workload, budget: ResourceBudget,
                         assumptions: Assumptions = Assumptions()) -> dict:
    return rescore_evaluation(graph, evaluate(graph, workload, budget), assumptions)


def _hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        handle.write(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def _cached_result(path: Path, digest: str) -> dict | None:
    if not path.exists():
        return None
    saved = json.loads(path.read_text())
    if saved.get("input_digest") != digest or _hash(saved["input"]) != digest:
        raise ValueError(f"Sensitivity cache input digest mismatch: {path}")
    if "result_digest" in saved and _hash(saved["evaluation"]) != saved["result_digest"]:
        raise ValueError(f"Sensitivity cache result digest mismatch: {path}")
    return saved


def _load_ledger(path: Path, cache: Path) -> dict:
    """Migrate old counts and recover commits from a durable result cache.

    Every v2 slot is reserved before evaluation. A result committed before the
    final ledger update is sufficient evidence to complete its reservation.
    A reservation without its own matching result remains outcome-unknown and
    must not trigger another evaluation automatically.
    """
    ledger = json.loads(path.read_text()) if path.exists() else {}
    if ledger.get("version") != 2:
        legacy_cached = len(list(cache.glob("*.json")))
        legacy_calls = int(ledger.get("baseline_evaluator_calls", 0))
        ledger = {"version": 2, "legacy_completed_evaluations": max(legacy_calls, legacy_cached),
                  "legacy_accounting_note": "Imported prior aggregate counts/cache evidence; reservations protect new calls only.",
                  "attempts": []}
    for attempt in ledger["attempts"]:
        if attempt["status"] == "complete":
            continue
        saved = _cached_result(cache / f"{attempt['input_digest']}.json", attempt["input_digest"])
        if saved is not None and saved.get("reservation_id") == attempt["reservation_id"]:
            attempt["status"] = "complete"
            attempt["result_digest"] = _hash(saved["evaluation"])
            attempt["recovered_from_committed_cache"] = True
    ledger["baseline_evaluator_calls"] = ledger["legacy_completed_evaluations"] + len(ledger["attempts"])
    _write_json(path, ledger)
    return ledger


def _workload_key(workload: dict) -> str:
    w = Workload.from_dict(workload)
    return _hash(w.features())[:12]


def _ranks(values: dict[str, float]) -> dict[str, float]:
    return {method: 1 + sum(v < value and not math.isclose(v, value, rel_tol=1e-12) for v in values.values())
            + .5 * (sum(math.isclose(v, value, rel_tol=1e-12) for v in values.values()) - 1)
            for method, value in values.items()}


def _winners(values: dict[str, float]) -> list[str]:
    if not values:
        return []
    best = min(values.values())
    return sorted(k for k, v in values.items() if math.isclose(v, best, rel_tol=1e-12))


def _kendall(base: dict[str, float], changed: dict[str, float]) -> float | None:
    concordant = discordant = 0
    for a, b in itertools.combinations(sorted(base.keys() & changed.keys()), 2):
        left, right = base[a] - base[b], changed[a] - changed[b]
        if math.isclose(left, 0., abs_tol=1e-12) or math.isclose(right, 0., abs_tol=1e-12):
            continue
        concordant += int(left * right > 0)
        discordant += int(left * right < 0)
    return (concordant - discordant) / (concordant + discordant) if concordant + discordant else None


def _advantage(values: dict[str, float]) -> float | None:
    conventional = [values[k] for k in ("random", "evolutionary") if k in values]
    if "monolith" not in values or not conventional:
        return None
    baseline = min(conventional)
    return 1. - values["monolith"] / baseline


def _plots(rows: list[dict], comparisons: list[dict], directory: Path) -> dict:
    plt = _plotting()
    scenario_names = list(dict.fromkeys(row["scenario"] for row in rows))
    width = max(10, len(scenario_names) * .25)
    figure, axis = plt.subplots(figsize=(width, 5))
    for method, offset in zip(METHODS, (-.2, 0., .2)):
        xs, ys = [], []
        for i, scenario in enumerate(scenario_names):
            values = [r["latency_ratio"] for r in rows if r["method"] == method and r["scenario"] == scenario
                      and r["latency_ratio"] is not None]
            if values:
                xs.append(i + offset)
                ys.append(sum(values) / len(values))
        axis.plot(xs, ys, ".-", label=method, linewidth=1)
    axis.axhline(1., color="black", linewidth=.7)
    axis.set_xticks(range(len(scenario_names)), scenario_names, rotation=90, fontsize=7)
    axis.set(ylabel="Mean latency / own baseline latency", title="Fixed-candidate sensitivity (same scenarios for every method)")
    axis.legend()
    figure.tight_layout()
    path = directory / "latency_sensitivity.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    figure, axis = plt.subplots(figsize=(width, 4))
    retention = []
    for scenario in scenario_names:
        observations = [s["ranking_unchanged"] for c in comparisons for s in c["scenarios"] if s["name"] == scenario]
        retention.append(sum(observations) / len(observations) if observations else 0.)
    axis.bar(range(len(scenario_names)), retention)
    axis.set_xticks(range(len(scenario_names)), scenario_names, rotation=90, fontsize=7)
    axis.set(ylabel="Fraction of seed/workload rankings unchanged", ylim=(0, 1.05), title="Latency ranking retention")
    figure.tight_layout()
    ranking_path = directory / "ranking_retention.png"
    figure.savefig(ranking_path, dpi=150)
    plt.close(figure)
    return {"latency_sensitivity_plot": str(path.resolve()), "ranking_retention_plot": str(ranking_path.resolve())}


def _run_sensitivity_locked(run_dir: str | Path, resume: bool = True,
                            scenarios: list[Assumptions] | None = None) -> dict:
    """Analyze current selected candidates; cache baseline evaluations durably."""
    started = time.monotonic()
    run_dir = Path(run_dir)
    index = json.loads((run_dir / "research_index.json").read_text())
    scenarios = scenarios if scenarios is not None else default_scenarios()
    if not scenarios or len({s.name for s in scenarios}) != len(scenarios):
        raise ValueError("Sensitivity needs uniquely named scenarios")
    if not any(s.is_identity() for s in scenarios):
        raise ValueError("Sensitivity needs an identity baseline scenario")
    destination = run_dir / "sensitivity"
    cache = destination / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    ledger_path = destination / "evaluation-ledger.json"
    ledger = _load_ledger(ledger_path, cache)
    selected, omissions = [], []
    for run in index.get("runs", []):
        for search in run.get("search_summaries", []):
            if search.get("method") not in METHODS:
                continue
            candidate = search.get("best_candidate")
            if not candidate:
                omissions.append({"seed": run["seed"], "mode": run.get("mode", "regenerated"),
                                  "method": search["method"], "workload": search["workload"],
                                  "reason": "No feasible candidate was found"})
                continue
            selected.append((run, search, candidate))
    new_calls = reused = 0
    invocation_results = {}
    rows, groups = [], defaultdict(dict)
    group_meta = {}
    for run, search, candidate in selected:
        graph = Architecture.from_dict(candidate["architecture"])
        workload = Workload.from_dict(search["workload"])
        budget = ResourceBudget.from_dict(candidate.get("budget", search.get("resource_budget", {})))
        payload = {"architecture": graph.to_dict(), "workload": workload.to_dict(), "budget": budget.to_dict(),
                   "evaluator_version": EVALUATOR_VERSION}
        digest = _hash(payload)
        path = cache / f"{digest}.json"
        saved = _cached_result(path, digest)
        unknown = [attempt for attempt in ledger["attempts"]
                   if attempt["input_digest"] == digest and attempt["status"] != "complete"]
        if digest in invocation_results:
            baseline = invocation_results[digest]
            reused += 1
        elif unknown and saved is None:
            omissions.append({"seed": run["seed"], "mode": run.get("mode", "regenerated"),
                              "method": search["method"], "workload": search["workload"],
                              "candidate_digest": digest,
                              "reserved_slots": [a["reservation_id"] for a in unknown],
                              "reason": "Interrupted diagnostic evaluation has an unknown outcome; its slot remains charged and is not repeated."})
            continue
        elif resume and saved is None and any(a["input_digest"] == digest and a["status"] == "complete" for a in ledger["attempts"]):
            raise RuntimeError(f"Completed sensitivity result is missing from {path}; refusing to repeat a completed diagnostic evaluation during resume")
        elif saved is not None and (resume or unknown):
            # An older committed result is reusable even when a later forced
            # repeat was interrupted. Its unknown charged slot remains visible.
            baseline = saved["evaluation"]
            reused += 1
        else:
            attempt = {"reservation_id": len(ledger["attempts"]) + 1,
                       "input_digest": digest, "evaluator_version": EVALUATOR_VERSION,
                       "status": "reserved", "reserved_at_unix_seconds": time.time()}
            ledger["attempts"].append(attempt)
            ledger["baseline_evaluator_calls"] = ledger["legacy_completed_evaluations"] + len(ledger["attempts"])
            # Write-ahead reservation is committed before the evaluator can run.
            # Exceptions deliberately leave it unresolved; an automatic retry
            # would otherwise hide an unknown amount of diagnostic work.
            _write_json(ledger_path, ledger)
            new_calls += 1
            baseline = evaluate(graph, workload, budget).to_dict()
            _write_json(path, {"input_digest": digest, "input": payload, "evaluation": baseline,
                               "reservation_id": attempt["reservation_id"], "result_digest": _hash(baseline)})
            attempt["status"] = "complete"
            attempt["result_digest"] = _hash(baseline)
            _write_json(ledger_path, ledger)
        invocation_results[digest] = baseline
        group = (run.get("mode", "regenerated"), run["seed"], _workload_key(workload.to_dict()))
        group_meta[group] = {"mode": group[0], "seed": group[1], "workload": workload.to_dict()}
        for scenario in scenarios:
            result = rescore_evaluation(graph, baseline, scenario)
            method = search["method"]
            groups[group].setdefault(scenario.name, {})[method] = result
            row = {**group_meta[group], "workload_kind": workload.kind, "method": method,
                   "scenario": scenario.name, "candidate_digest": digest,
                   "feasible": result["feasible"], "latency": result["latency"], "energy": result["energy"],
                   "bottleneck": result["bottleneck"],
                   "latency_ratio": result["latency"] / baseline["latency"] if baseline["latency"] else None,
                   "energy_ratio": result["energy"] / baseline["energy"] if baseline["energy"] else None}
            rows.append(row)
    comparisons = []
    baseline_name = next(s.name for s in scenarios if s.is_identity())
    scenario_lookup = {s.name: s for s in scenarios}
    for group, evaluations in groups.items():
        base = {method: result["latency"] for method, result in evaluations[baseline_name].items() if result["feasible"]}
        base_energy = {method: result["energy"] for method, result in evaluations[baseline_name].items() if result["feasible"]}
        comparison = {**group_meta[group], "complete_method_set": set(base) == set(METHODS),
                      "baseline_latency": base, "baseline_energy": base_energy,
                      "baseline_winners": _winners(base), "baseline_monolith_advantage": _advantage(base), "scenarios": []}
        for scenario_name, values in evaluations.items():
            latency = {method: result["latency"] for method, result in values.items() if result["feasible"]}
            energy = {method: result["energy"] for method, result in values.items() if result["feasible"]}
            comparison["scenarios"].append({"name": scenario_name,
                "maximum_parameter_change": scenario_lookup[scenario_name].maximum_change(),
                "latency_by_method": latency, "energy_by_method": energy,
                "latency_ranks": _ranks(latency), "energy_ranks": _ranks(energy),
                "winners": _winners(latency), "energy_winners": _winners(energy),
                "kendall_tau": _kendall(base, latency), "energy_kendall_tau": _kendall(base_energy, energy),
                "ranking_unchanged": _ranks(base) == _ranks(latency),
                "monolith_advantage": _advantage(latency)})
        variants = [s for s in comparison["scenarios"] if s["name"] != baseline_name]
        advantage = comparison["baseline_monolith_advantage"]
        winning = advantage is not None and advantage > 1e-12
        comparison["baseline_win_retention"] = (sum(s["monolith_advantage"] is not None and s["monolith_advantage"] > 1e-12
                                                     for s in variants) / len(variants)) if winning and variants else None
        comparison["small_change_fragile"] = bool(winning and any(s["maximum_parameter_change"] <= .100000001 and
            s["monolith_advantage"] is not None and s["monolith_advantage"] <= 0 for s in variants))
        comparison["all_scenario_fragile"] = bool(winning and any(s["monolith_advantage"] is not None and s["monolith_advantage"] <= 0 for s in variants))
        comparisons.append(comparison)
    comparison_variants = [s for c in comparisons for s in c["scenarios"] if s["name"] != baseline_name]
    paths = _plots(rows, comparisons, destination) if rows else {}
    csv_path = destination / "evaluations.csv"
    with csv_path.open("w", newline="") as handle:
        columns = ["mode", "seed", "workload_kind", "method", "scenario", "candidate_digest", "feasible", "latency", "energy", "bottleneck", "latency_ratio", "energy_ratio"]
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    _write_json(destination / "evaluations.json", rows)
    unknown_reservations = [a for a in ledger["attempts"] if a["status"] != "complete"]
    completed_evaluations = ledger["legacy_completed_evaluations"] + sum(a["status"] == "complete" for a in ledger["attempts"])
    result = {"protocol": SENSITIVITY_VERSION, "evaluator_version": EVALUATOR_VERSION,
              "status": "partial" if unknown_reservations else "complete",
              "candidate_count": len(selected), "omitted_candidates": omissions,
              "scenarios": [s.to_dict() for s in scenarios], "comparisons": comparisons,
              "latency_ranking_retention": (sum(s["ranking_unchanged"] for s in comparison_variants) / len(comparison_variants)
                                             if comparison_variants else None),
              "fragile_examples": [{k: c[k] for k in ("mode", "seed", "workload", "baseline_monolith_advantage", "baseline_win_retention", "small_change_fragile", "all_scenario_fragile")}
                                    for c in comparisons if c["all_scenario_fragile"]],
              "baseline_evaluator_calls": ledger["baseline_evaluator_calls"],
              "additional_evaluator_calls": ledger["baseline_evaluator_calls"],
              "reserved_evaluation_slots": ledger["baseline_evaluator_calls"],
              "completed_baseline_evaluations": completed_evaluations,
              "unknown_evaluation_reservations": unknown_reservations,
              "new_evaluator_calls_this_invocation": new_calls,
              "reused_baseline_evaluations_this_invocation": reused,
              "scenario_rescores": len(rows), "online_search_calls": 0,
              "elapsed_seconds": time.monotonic() - started,
              "methodology": "Fixed graphs, workload and placement/routes; rescale aggregate memory/link/node/off-chip service, compute phases and energy coefficients. Identity scenario exactly reproduces baseline. Contention only adds inefficiency (factor >=1) to resources with multiple mapped worker flows; baseline bandwidth service is already ideal.",
              "limitations": ["Sensitivity is conditional on the baseline mapping; an adaptive compiler might reroute or reassign operations.",
                               "The factors are plausible stress ranges, not calibrated hardware distributions or physical uncertainty intervals.",
                               "Rank retention does not prove hardware correctness or absence of other simulator artifacts.",
                               "Only each search method's best-latency candidate is examined; selection is explicit and energy ranking is secondary."],
              "cost_note": "Diagnostic slots are reserved durably before evaluator invocation. Interrupted unknown outcomes remain charged and are never automatically repeated; completed counts are separate. Scenarios are cheap deterministic rescoring operations, not additional mapping/evaluator calls. Diagnostic cost is separate from online search budgets.",
              "artifacts": {**paths, "csv": str(csv_path.resolve()), "evaluations": str((destination / "evaluations.json").resolve())}}
    _write_json(destination / "summary.json", result)
    return result


def run_sensitivity(run_dir: str | Path, resume: bool = True,
                    scenarios: list[Assumptions] | None = None) -> dict:
    """Run one diagnostic writer with durable pre-evaluation accounting.

    An interrupted reservation whose result cannot be recovered stays charged;
    its candidate is omitted and the returned summary is explicitly partial.
    ``resume=False`` does not override that unknown-outcome safeguard.
    """
    import fcntl
    destination = Path(run_dir) / "sensitivity"
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / ".writer.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another sensitivity analysis is writing {destination}") from exc
        try:
            return _run_sensitivity_locked(run_dir, resume=resume, scenarios=scenarios)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
