"""Five controlled searches with a durable, budget-accounted evaluation journal.

The v0 generator, evaluator and selection rules are reused.  The two additional
neural controls disable the predictor entirely.  SQLite commits each proposed
pool and each evaluation separately: completed results are reused after an
interruption, including pending model proposals and the evolutionary population.
An in-flight call with no durable result consumes a budget slot on recovery; it
is never silently evaluated twice or presented as a successful evaluation.
"""
from __future__ import annotations

import hashlib
import fcntl
import json
import math
from pathlib import Path
import random
import sqlite3
import time
from typing import Any

from .data import mutate, random_architecture
from .evaluator import EVALUATOR_VERSION, evaluate
from .graph import Architecture, GraphIndex, configuration_fingerprint, topology_fingerprint, validate_graph
from .reporting import (closest_training_example, metric_point, pareto_frontier,
                        plot_search, quality_curve, save_architecture_artifacts, write_json)
from .search import (CONCLUSIONS, _checkpoint_digest, _offline_cost,
                     _prediction_error, _reference, _score_prediction,
                     _training_records, verify_training_reference)
from .workload import ResourceBudget, Workload

METHODS = ("random", "evolutionary", "untrained", "monolith_unguided", "monolith")
NEURAL_METHODS = frozenset(("untrained", "monolith_unguided", "monolith"))
JOURNAL_VERSION = 1
_TRAIN_INDEX_CACHE: dict[str, tuple[GraphIndex, GraphIndex]] = {}


def create_untrained_checkpoint(trained_checkpoint: str | Path, output_path: str | Path,
                                seed: int) -> dict:
    from .research_controls import create_untrained_checkpoint as create
    return create(trained_checkpoint, output_path, seed)


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value: Any) -> str:
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _tuples(value: Any) -> Any:
    return tuple(_tuples(item) for item in value) if isinstance(value, list) else value


def _set_meta(connection: sqlite3.Connection, key: str, value: Any) -> None:
    connection.execute("INSERT OR REPLACE INTO metadata(key,value) VALUES (?,?)", (key, _json(value)))


def _get_meta(connection: sqlite3.Connection, key: str) -> Any:
    row = connection.execute("SELECT value FROM metadata WHERE key=?", (key,)).fetchone()
    return json.loads(row[0]) if row else None


def _open_journal(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=FULL")
    connection.executescript("""
        CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS proposals(
            id INTEGER PRIMARY KEY, batch INTEGER NOT NULL, status TEXT NOT NULL,
            graph TEXT, prediction TEXT, errors TEXT NOT NULL,
            configuration_fingerprint TEXT, selection_order INTEGER);
        CREATE TABLE IF NOT EXISTS evaluations(
            call INTEGER PRIMARY KEY, proposal INTEGER UNIQUE NOT NULL,
            status TEXT NOT NULL, record TEXT);
    """)
    return connection


def _training_indexes(training: list[dict], digest: str) -> tuple[GraphIndex, GraphIndex]:
    if digest not in _TRAIN_INDEX_CACHE:
        topology, configuration = GraphIndex(), GraphIndex(attributed=True)
        for record in training:
            graph = Architecture.from_dict(record["architecture"])
            topology.add(graph)
            configuration.add(graph)
        # Keep only one corpus; sequential five-seed training need not retain all
        # prior corpora in unified memory.
        _TRAIN_INDEX_CACHE.clear()
        _TRAIN_INDEX_CACHE[digest] = topology, configuration
    return _TRAIN_INDEX_CACHE[digest]


def _saved_records(connection: sqlite3.Connection) -> list[dict]:
    return [json.loads(row[0]) for row in connection.execute(
        "SELECT record FROM evaluations WHERE record IS NOT NULL ORDER BY call")]


def _export_journal(connection: sqlite3.Connection, output: Path) -> tuple[Path, Path]:
    candidates, proposals = output / "candidates.jsonl", output / "proposals.jsonl"
    temporary = candidates.with_suffix(".jsonl.tmp")
    with temporary.open("w") as handle:
        for record, in connection.execute("SELECT record FROM evaluations WHERE record IS NOT NULL ORDER BY call"):
            handle.write(record + "\n")
    temporary.replace(candidates)
    temporary = proposals.with_suffix(".jsonl.tmp")
    with temporary.open("w") as handle:
        for identifier, batch, status, errors, fingerprint in connection.execute(
                "SELECT id,batch,status,errors,configuration_fingerprint FROM proposals ORDER BY id"):
            handle.write(_json({"proposal": identifier, "batch": batch, "status": status,
                                "validation_errors": json.loads(errors),
                                "configuration_fingerprint": fingerprint}) + "\n")
    temporary.replace(proposals)
    return candidates, proposals


def _failed_record(graph: Architecture, workload: Workload, budget: ResourceBudget,
                   method: str, seed: int, call: int, proposal: int, reason: str) -> dict:
    return {"evaluator_call": call, "proposal": proposal, "method": method, "seed": seed,
            "architecture": graph.to_dict(), "workload": workload.to_dict(), "budget": budget.to_dict(),
            "evaluator_version": EVALUATOR_VERSION, "evaluation_status": "unavailable",
            "evaluation": {"valid": True, "executable": None, "feasible": None,
                           "latency": None, "energy": None, "area": None,
                           "throughput": None, "utilization": None, "bottleneck": None,
                           "reasons": [reason], "details": {}},
            "prediction": None, "repair_applied": False,
            "novelty": {"new_topology": None, "new_parameter_configuration": None,
                        "training_reference_available": False}}


def run_control_search(method: str, workload: Workload, budget: ResourceBudget,
                       evaluator_budget: int, run_dir: str | Path, seed: int = 42,
                       objective: str = "latency", checkpoint: str | Path | None = None,
                       device: str = "auto", training_records: list[dict] | None = None,
                       output_dir: str | Path | None = None, resume: bool = True,
                       max_proposals: int | None = None, shortlist_factor: int = 4,
                       artifacts: bool = True) -> dict:
    """Run one controlled arm; completed and interrupted runs can be resumed.

    Every reserved simulator invocation consumes one slot, including infeasible
    outcomes and interrupted calls whose result was not durably saved. Resume
    validates the full request and corpus/checkpoint identity. The model-free
    methods do not use training examples to propose or select architectures.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown controlled-search method {method!r}; choose {METHODS}")
    if objective not in ("latency", "energy"):
        raise ValueError("objective must be latency or energy")
    if evaluator_budget < 1 or shortlist_factor < 1:
        raise ValueError("evaluator_budget and shortlist_factor must be positive")
    maximum = max_proposals if max_proposals is not None else max(100, evaluator_budget * 30)
    if maximum < 1:
        raise ValueError("max_proposals must be positive")
    run_dir = Path(run_dir).resolve()
    output = Path(output_dir).resolve() if output_dir else run_dir / "search" / f"{method}_{workload.kind}"
    protected = Path(__file__).resolve().parents[1] / "runs" / "monolith-v0"
    if output == protected or protected in output.parents:
        raise ValueError("v0 artifacts are preserved: choose a separate v0.1 output directory")
    training = _training_records(run_dir, training_records)
    from .learning import _record_digest
    training_digest = _record_digest(training)
    checkpoint_path = Path(checkpoint).resolve() if checkpoint else run_dir / "checkpoints" / "latest.pt"
    inference_device, checkpoint_digest, provenance = None, None, None
    if method in NEURAL_METHODS:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Missing neural checkpoint {checkpoint_path}; no random fallback is permitted")
        import torch
        from .learning import resolve_device
        inference_device = str(resolve_device(device))
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if saved.get("evaluator_version") != EVALUATOR_VERSION:
            raise ValueError("Checkpoint evaluator version differs from the current evaluator; regenerate labels and retrain before controlled comparisons")
        provenance = verify_training_reference(saved, training)
        if budget.max_nodes > saved.get("model_config", {}).get("max_nodes", 0):
            raise ValueError("Common graph space exceeds the trained decoder capacity")
        is_untrained = saved.get("control") == "untrained"
        if (method == "untrained") != is_untrained:
            raise ValueError("The untrained arm requires an explicitly initialized untrained checkpoint; trained arms require trained weights")
        checkpoint_digest = _checkpoint_digest(checkpoint_path)
    request = {"journal_version": JOURNAL_VERSION, "method": method,
               "workload": workload.to_dict(), "resource_budget": budget.to_dict(),
               "evaluator_budget": evaluator_budget, "seed": seed, "objective": objective,
               "max_proposals": maximum, "shortlist_factor": shortlist_factor,
               "evaluator_version": EVALUATOR_VERSION, "training_digest": training_digest,
               "checkpoint_digest": checkpoint_digest, "inference_device": inference_device}
    output.mkdir(parents=True, exist_ok=True)
    journal_path = output / "journal.sqlite3"
    if journal_path.exists() and not resume:
        raise ValueError("Search journal already exists; resume it or select a fresh output directory")
    if not journal_path.exists() and (output / "candidates.jsonl").exists():
        raise ValueError("Candidate results exist without a research journal; refusing to overwrite or silently rerun them")
    lock = (output / "search.lock").open("a+")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError("This search is already running; wait for that process before resuming its journal") from None
    connection = None
    started = time.monotonic()
    try:
        connection = _open_journal(journal_path)
        previous_request = _get_meta(connection, "request")
        rng = random.Random(seed)
        if previous_request is not None and previous_request != request:
            raise ValueError("Incompatible search resume: request, training corpus, checkpoint or device changed")
        if previous_request is None:
            state = {"counts": {"raw_proposals": 0, "invalid_proposals": 0, "repaired_proposals": 0,
                                "duplicate_proposals": 0, "unique_valid_proposals": 0,
                                "predictor_screened_out": 0, "evaluator_calls": 0,
                                "executable_designs": 0, "feasible_designs": 0,
                                "unavailable_evaluator_results": 0},
                     "rng_state": rng.getstate(), "batch_number": 0, "selection_order": 0,
                     "population_calls": [], "elapsed_seconds": 0., "finished": False}
            with connection:
                _set_meta(connection, "request", request)
                _set_meta(connection, "state", state)
        else:
            state = _get_meta(connection, "state")
            if state is None:
                raise RuntimeError("Search journal has no state; refusing unaccounted rerun")
            rng.setstate(_tuples(state["rng_state"]))
        previous_calls = state["counts"]["evaluator_calls"]
        previous_elapsed = state["elapsed_seconds"]
        summary_path = output / "summary.json"
        if state["finished"] and summary_path.is_file():
            completed = json.loads(summary_path.read_text())
            ready = (not artifacts or bool(completed.get("artifacts", {}).get("pareto_plot")))
            if ready:
                completed["reused_evaluator_calls"] = previous_calls
                completed["new_evaluator_calls_this_invocation"] = 0
                return completed

        def save_state() -> None:
            state["rng_state"] = rng.getstate()
            state["elapsed_seconds"] = previous_elapsed + time.monotonic() - started
            _set_meta(connection, "state", state)

        # A crash can leave a reserved call without a result. Consume its slot,
        # report it explicitly, and never re-run an uncertain completed call.
        for call, proposal, graph_json in connection.execute(
                "SELECT e.call,e.proposal,p.graph FROM evaluations e JOIN proposals p ON p.id=e.proposal WHERE e.status='running'").fetchall():
            record = _failed_record(Architecture.from_dict(json.loads(graph_json)), workload, budget,
                                    method, seed, call, proposal,
                                    "Interrupted evaluator invocation: result was not durably saved; budget slot retained, not rerun")
            with connection:
                connection.execute("UPDATE evaluations SET status='unavailable',record=? WHERE call=?", (_json(record), call))
                connection.execute("UPDATE proposals SET status='evaluated' WHERE id=?", (proposal,))
                state["counts"]["unavailable_evaluator_results"] += 1
                save_state()
        topology_index, configuration_index = _training_indexes(training, training_digest)
        seen = GraphIndex(attributed=True)
        for graph_json, in connection.execute("SELECT graph FROM proposals WHERE configuration_fingerprint IS NOT NULL AND status!='duplicate'"):
            seen.add(Architecture.from_dict(json.loads(graph_json)))
        population = []
        for call in state["population_calls"]:
            row = connection.execute("SELECT record FROM evaluations WHERE call=?", (call,)).fetchone()
            if row and row[0]:
                population.append(json.loads(row[0]))
        counts = state["counts"]
        while counts["evaluator_calls"] < evaluator_budget:
            pending = connection.execute(
                "SELECT id,graph,prediction FROM proposals WHERE status='selected' ORDER BY selection_order LIMIT 1").fetchone()
            if pending is None:
                if counts["raw_proposals"] >= maximum:
                    break
                remaining = evaluator_budget - counts["evaluator_calls"]
                available = maximum - counts["raw_proposals"]
                if method in NEURAL_METHODS:
                    from .learning import sample_candidates
                    pool_size = (min(available, max(16, min(remaining, 64) * shortlist_factor))
                                 if method == "monolith" else min(available, remaining, 32))
                    raw = sample_candidates(checkpoint_path, workload, budget, pool_size,
                                            device=inference_device, seed=seed + state["batch_number"],
                                            objective=objective, predict=method == "monolith")
                    if len(raw) != pool_size:
                        raise RuntimeError("Sampler hid or replaced raw proposals; search accounting cannot continue")
                else:
                    if method == "evolutionary" and population and rng.random() < .85:
                        contestants = rng.sample(population, min(3, len(population)))
                        parent = min(contestants, key=lambda record: record["evaluation"][objective])
                        graph = mutate(Architecture.from_dict(parent["architecture"]), rng, max_nodes=budget.max_nodes)
                    else:
                        graph = random_architecture(rng, max_nodes=budget.max_nodes)
                    raw = [{"architecture": graph, "prediction": None}]
                batch = state["batch_number"]
                state["batch_number"] += 1
                accepted = []
                with connection:
                    for proposal in raw:
                        graph = proposal["architecture"]
                        counts["raw_proposals"] += 1
                        identifier = counts["raw_proposals"]
                        errors = validate_graph(graph, max_nodes=budget.max_nodes)
                        fingerprint, status = None, "invalid"
                        if errors:
                            counts["invalid_proposals"] += 1
                        else:
                            fingerprint = configuration_fingerprint(graph)
                            if not seen.add(graph):
                                counts["duplicate_proposals"] += 1
                                status = "duplicate"
                            else:
                                counts["unique_valid_proposals"] += 1
                                status = "accepted"
                                accepted.append((identifier, proposal))
                        connection.execute("INSERT INTO proposals(id,batch,status,graph,prediction,errors,configuration_fingerprint) VALUES (?,?,?,?,?,?,?)",
                                           (identifier, batch, status, _json(graph.to_dict()),
                                            _json(proposal.get("prediction")), _json(errors), fingerprint))
                    if method == "monolith":
                        accepted.sort(key=lambda pair: _score_prediction(pair[1].get("prediction") or {}, objective, budget))
                        take = min(remaining, max(1, math.ceil(len(accepted) / shortlist_factor)))
                    else:
                        take = min(remaining, len(accepted))
                    counts["predictor_screened_out"] += len(accepted) - take if method == "monolith" else 0
                    for index, (identifier, _) in enumerate(accepted):
                        status = "selected" if index < take else "screened_out"
                        order = state["selection_order"] if index < take else None
                        if index < take:
                            state["selection_order"] += 1
                        connection.execute("UPDATE proposals SET status=?,selection_order=? WHERE id=?", (status, order, identifier))
                    save_state()
                continue
            identifier, graph_json, prediction_json = pending
            graph = Architecture.from_dict(json.loads(graph_json))
            call = counts["evaluator_calls"] + 1
            with connection:
                counts["evaluator_calls"] = call
                connection.execute("INSERT INTO evaluations(call,proposal,status) VALUES (?,?,'running')", (call, identifier))
                connection.execute("UPDATE proposals SET status='evaluating' WHERE id=?", (identifier,))
                save_state()
            try:
                evaluation = evaluate(graph, workload, budget).to_dict()
            except BaseException:
                # Keep the durable reservation. A caller sees the failure and
                # recovery marks it unavailable instead of invoking it again.
                _export_journal(connection, output)
                raise
            record = {"evaluator_call": call, "proposal": identifier, "method": method,
                      "seed": seed, "architecture": graph.to_dict(), "workload": workload.to_dict(),
                      "budget": budget.to_dict(), "objective": objective,
                      "condition": {"objective": objective, "area_budget": budget.max_area},
                      "evaluator_version": EVALUATOR_VERSION, "evaluation": evaluation,
                      "evaluation_status": "complete", "prediction": json.loads(prediction_json),
                      "topology_fingerprint": topology_fingerprint(graph),
                      "configuration_fingerprint": configuration_fingerprint(graph),
                      "novelty": {"new_topology": not topology_index.contains(graph) if training else None,
                                  "new_parameter_configuration": not configuration_index.contains(graph) if training else None,
                                  "training_reference_available": bool(training)},
                      "repair_applied": False}
            counts["executable_designs"] += int(evaluation["executable"])
            if evaluation["feasible"]:
                counts["feasible_designs"] += 1
                population.append(record)
                population.sort(key=lambda item: item["evaluation"][objective])
                population = population[:32]
                state["population_calls"] = [item["evaluator_call"] for item in population]
            with connection:
                connection.execute("UPDATE evaluations SET status='complete',record=? WHERE call=?", (_json(record), call))
                connection.execute("UPDATE proposals SET status='evaluated' WHERE id=?", (identifier,))
                save_state()
        records = _saved_records(connection)
        candidates_path, proposals_path = _export_journal(connection, output)
        feasible = sorted((record for record in records if metric_point(record) is not None),
                          key=lambda record: record["evaluation"][objective])
        feasible_topologies, novel_topologies = GraphIndex(), GraphIndex()
        for record in feasible:
            graph = Architecture.from_dict(record["architecture"])
            feasible_topologies.add(graph)
            if record["novelty"]["new_topology"]:
                novel_topologies.add(graph)
        frontier, reference = pareto_frontier(records), _reference(records)
        write_json(output / "pareto.json", frontier)
        saved_artifacts = []
        if artifacts:
            plot_search(records, output / "pareto_and_objective.png", objective)
            for rank, record in enumerate(feasible[:3], 1):
                graph = Architecture.from_dict(record["architecture"])
                paths = save_architecture_artifacts(graph, output / "top", f"rank_{rank}")
                closest = closest_training_example(graph, training)
                if closest:
                    comparison = output / "top" / f"rank_{rank}_comparison.json"
                    write_json(comparison, closest)
                    paths["closest_training_comparison"] = str(comparison)
                    save_architecture_artifacts(Architecture.from_dict(closest["training_architecture"]),
                                                output / "top", f"rank_{rank}_closest_training")
                saved_artifacts.append(paths)
        state["finished"] = True
        with connection:
            save_state()
        summary = {"method": method, "workload": workload.to_dict(), "resource_budget": budget.to_dict(),
                   "objective": objective, "seed": seed, "evaluator_version": EVALUATOR_VERSION,
                   "online_evaluator_budget": evaluator_budget, "max_proposals": maximum,
                   "counts": dict(counts), "budget_exhausted": counts["evaluator_calls"] == evaluator_budget,
                   "completed_evaluator_calls": counts["evaluator_calls"] - counts["unavailable_evaluator_results"],
                   "evaluator_call_shortfall": evaluator_budget - counts["evaluator_calls"],
                   "shortfall_reason": "proposal cap reached" if counts["evaluator_calls"] < evaluator_budget else None,
                   "unique_feasible_topologies": len(feasible_topologies),
                   "new_feasible_topologies_relative_to_training": len(novel_topologies) if training else None,
                   "best_feasible_objective": feasible[0]["evaluation"][objective] if feasible else None,
                   "best_candidate": feasible[0] if feasible else None, "pareto_size": len(frontier),
                   "hypervolume_reference": list(reference),
                   "hypervolume_reference_scope": "individual search; multi-method report recomputes a shared reference",
                   "quality_curve": quality_curve(records, reference, objective),
                   "prediction_error": _prediction_error(records), "offline_cost": _offline_cost(run_dir, training),
                   "repair_applied": False, "raw_validity_rate": (counts["raw_proposals"] - counts["invalid_proposals"]) / max(1, counts["raw_proposals"]),
                   "post_repair_validity_rate": None, "inference_device": inference_device,
                   "checkpoint_digest": checkpoint_digest, "training_reference_digest": training_digest,
                   "checkpoint_training_provenance": provenance,
                   "predictor_enabled": method == "monolith", "trained_decoder": method in ("monolith", "monolith_unguided"),
                   "elapsed_seconds": state["elapsed_seconds"], "search_seconds": state["elapsed_seconds"],
                   "new_evaluator_calls_this_invocation": counts["evaluator_calls"] - previous_calls,
                   "reused_evaluator_calls": previous_calls,
                   "seed_metadata": {"search_seed": seed, "decoder_batch_seed_rule": "search_seed + batch_number",
                                     "local_python_rng": True, "cross_device_bitwise_determinism": False},
                   "resume_policy": "Durable SQLite results are reused; uncertain in-flight calls retain a budget slot without rerunning.",
                   "design_space": "Shared v0 typed DAG vocabulary, bounds, workload and evaluator; proposal distributions differ by method.",
                   "conclusions": CONCLUSIONS,
                   "artifacts": {"evaluated_candidates": str(candidates_path), "proposals": str(proposals_path),
                                 "journal": str(journal_path), "pareto": str(output / "pareto.json"),
                                 "pareto_plot": str(output / "pareto_and_objective.png") if artifacts else None,
                                 "top_candidates": saved_artifacts}}
        write_json(output / "summary.json", summary)
        return summary
    finally:
        if connection is not None:
            connection.close()
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()
