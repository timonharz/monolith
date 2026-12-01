"""Auditable structural case studies and counterfactual architecture ablations.

This module does not tune the generator or the evaluator. It reuses measured
search records, selects explicitly labelled best-case studies, and evaluates
only diagnostics under the same workload and resource envelope. Diagnostic calls
are cached and charged separately from online search.
"""
from __future__ import annotations

from collections import Counter
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any
import uuid

import numpy as np

from .data import load_records
from .evaluator import EVALUATOR_VERSION, evaluate
from .graph import (ATTR_VALUES, COMPUTE_TYPES, MEMORY_TYPES, NODE_TYPES,
                    Architecture, Edge, GraphIndex, Node, canonical_order,
                    configuration_fingerprint, topology_fingerprint, validate_graph)
from .reporting import _plotting, save_architecture_artifacts, write_json
from .workload import ResourceBudget, Workload

INSPECTION_VERSION = "monolith-inspection-v0.1"


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _resolve(path: str | Path, root: Path) -> Path:
    path = Path(path)
    if path.is_absolute() or path.exists():
        return path.resolve()
    return (root / path).resolve()


def _workload_key(workload: dict | Workload) -> str:
    w = workload if isinstance(workload, Workload) else Workload.from_dict(workload)
    return f"matmul_{w.m}x{w.n}x{w.k}_{w.precision}b" if w.kind == "matmul" else f"{w.kind}_{w.size}_{w.precision}b"


class DiagnosticCache:
    """A durable one-file-per-evaluation cache; metadata is not hardware."""

    def __init__(self, directory: str | Path, resume: bool = True):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.reservations = self.directory / "reservations"
        self.reservations.mkdir(exist_ok=True)
        self.resume = resume
        self.new_calls = 0
        self.reused_calls = 0
        self.used_keys: set[str] = set()

    def evaluate(self, graph: Architecture, workload: Workload, budget: ResourceBudget) -> dict:
        # A structurally broken ablation still deserves a recorded rejection.
        # Its canonical ordering may not exist (e.g. a branch rewire cycle).
        try:
            canonical = canonical_order(graph)
        except (ValueError, KeyError):
            canonical = graph
        architecture = canonical.to_dict()
        architecture["metadata"] = {}
        payload = {"evaluator_version": EVALUATOR_VERSION, "architecture": architecture,
                   "workload": workload.to_dict(), "budget": budget.to_dict()}
        key = _digest(payload)
        path = self.directory / f"{key}.json"
        reservation = self.reservations / f"{key}.json"
        self.used_keys.add(key)
        if reservation.exists():
            # A crash after committing a result but before removing its
            # reservation is recoverable without another evaluator call.
            try:
                pending = json.loads(reservation.read_text())
                complete = json.loads(path.read_text()) if path.exists() else {}
            except (ValueError, OSError):
                pending, complete = {}, {}
            if pending.get("reservation_id") and pending.get("reservation_id") == complete.get("reservation_id"):
                reservation.unlink()
            else:
                raise RuntimeError(f"Unconfirmed diagnostic evaluation reservation: {reservation}. "
                                   "The previous process may have evaluated this candidate; refusing automatic re-evaluation. "
                                   "Preserve the reservation and audit it before explicit recovery in another output directory.")
        if self.resume and path.exists():
            saved = json.loads(path.read_text())
            if saved.get("input_digest") != key:
                raise ValueError(f"Corrupted diagnostic cache entry {path}")
            self.reused_calls += 1
            return saved["evaluation"]
        previous = json.loads(path.read_text()).get("evaluations_performed", 1) if path.exists() else 0
        reservation_id = uuid.uuid4().hex
        # Exclusive creation prevents two inspectors from evaluating the same
        # uncached candidate concurrently. Flush before entering the simulator.
        try:
            fd = os.open(reservation, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError as exc:
            raise RuntimeError(f"Concurrent or interrupted diagnostic reservation: {reservation}; refusing duplicate evaluation") from exc
        with os.fdopen(fd, "w") as stream:
            json.dump({"reservation_id": reservation_id, "input_digest": key,
                       "previous_completed_calls": previous, "status": "reserved_unconfirmed",
                       **payload}, stream, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        self.new_calls += 1
        result = evaluate(canonical, workload, budget).to_dict()
        _atomic_json(path, {"input_digest": key, **payload, "evaluation": result,
                            "evaluations_performed": previous + 1, "reservation_id": reservation_id})
        reservation.unlink()
        return result

    def cost(self) -> dict:
        completed = {p.stem: json.loads(p.read_text()) for p in self.directory.glob("*.json")}
        unknown = 0
        for path in self.reservations.glob("*.json"):
            try:
                pending = json.loads(path.read_text())
            except (ValueError, OSError):
                pending = {}
            if not pending.get("reservation_id") or pending.get("reservation_id") != completed.get(path.stem, {}).get("reservation_id"):
                unknown += 1
        calls = sum(value.get("evaluations_performed", 1) for value in completed.values())
        return {"diagnostic_evaluator_calls": calls,
                "unconfirmed_or_lost_evaluator_slots": unknown,
                "diagnostic_cost_upper_bound_including_unconfirmed_slots": calls + unknown,
                "unique_evaluations_used_in_report": len(self.used_keys),
                "new_evaluator_calls_this_invocation": self.new_calls,
                "reused_evaluator_results_this_invocation": self.reused_calls,
                "scope": "Confirmed additional structural/ablation diagnostic calls, excluded from online search budgets. Unconfirmed reservations are separate conservative lost slots, never silently re-evaluated."}


def routed_active_graph(graph: Architecture, result: dict) -> Architecture | None:
    """Extract mapped numeric routes and assigned resources, excluding dormant hardware.

    This is workload/mapping dependent. Readiness traffic is ignored by the
    baseline evaluator and consequently is not claimed to be active here.
    """
    if not result.get("executable"):
        return None
    details = result.get("details", {})
    edges: set[tuple[int, int]] = set()
    nodes: set[int] = set()
    for phase in details.get("phases", {}).values():
        for name, amount in phase.get("edge_bytes", {}).items():
            if amount > 0:
                src, dst = map(int, name.split("->"))
                edges.add((src, dst))
                nodes.update((src, dst))
    for assignment in details.get("assignments", []):
        if assignment.get("tasks", 0) > 0 or assignment.get("operations", 0) > 0:
            nodes.update((assignment["node_id"], assignment["memory_id"]))
    if details.get("merge_node_id") is not None:
        nodes.add(details["merge_node_id"])
    if not nodes:
        return None
    return Architecture([copy.deepcopy(node) for node in graph.nodes if node.id in nodes],
                        [copy.deepcopy(edge) for edge in graph.edges if edge.kind == "data" and (edge.src, edge.dst) in edges],
                        {"scope": "mapped numeric data routes and assigned compute/storage; dormant/readiness-only resources omitted"})


def explain_dataflow(graph: Architecture, result: dict) -> dict:
    """Explain only the mapper's recorded operations, routes and resource loads."""
    if not result.get("executable"):
        return {"summary": "The evaluator could not construct an executable workload mapping.",
                "flows": [], "bottlenecks": [], "unused_compute": [],
                "reasons": result.get("reasons", [])}
    details = result.get("details", {})
    nodes = {node.id: node for node in graph.nodes}
    flows = []
    for item in details.get("assignments", []):
        memory = nodes.get(item["memory_id"])
        flows.append({
            "compute_node": item["node_id"], "compute_type": item["kind"],
            "operations": item["operations"], "tasks": item["tasks"],
            "memory_node": item["memory_id"],
            "memory_capacity_bytes": memory.attrs["capacity"] if memory else None,
            "input_path": item["input_path"], "output_or_partial_path": item["output_path"],
            "input_bytes": item["input_bytes"], "output_bytes": item["output_bytes"],
            "storage_bytes_per_worker": item["storage_bytes_per_worker"],
            "tile_dimension": item["tile_dimension"], "compute_cycles": item["compute_cycles"],
            "explanation": (f"Node {item['node_id']} ({item['kind']}) executes {item['operations']:,} operations "
                            f"using storage node {item['memory_id']}; {item['input_bytes']:g} input bytes "
                            f"follow {' → '.join(map(str, item['input_path']))}."),
        })
    bottlenecks = []
    for name, phase in details.get("phases", {}).items():
        resources = phase.get("resource_cycles", {})
        bottlenecks.append({"phase": name, "cycles": phase["cycles"],
                            "resource": phase["bottleneck"],
                            "largest_resource_service_cycles": sorted(resources.items(), key=lambda item: (-item[1], item[0]))[:5],
                            "edge_bytes": phase.get("edge_bytes", {}),
                            "node_bytes": phase.get("node_bytes", {})})
    active = len(details.get("active_compute_nodes", []))
    summary = (f"The mapper uses {active} compute node(s). Estimated latency is {result['latency']:g} cycles; "
               f"the dominant phase/resource is {result['bottleneck']}. Input, compute, partial merging "
               "and output phases are summed under the evaluator's bulk-synchronous schedule.")
    if details.get("merge_node_id") is not None:
        summary += f" Reduction partials are combined at node {details['merge_node_id']}."
    return {"summary": summary, "flows": flows, "bottlenecks": bottlenecks,
            "compute_cycles": details.get("compute_cycles"), "merge_cycles": details.get("merge_cycles"),
            "unused_compute": details.get("unused_compute_nodes", []),
            "offchip_bytes": details.get("offchip_bytes"),
            "energy_components": details.get("energy_components", {}),
            "interpretation": "Low predicted latency follows from these mapped capacities/routes; causal importance is tested by the saved ablations, not inferred from graph novelty."}


def _lower(value: int, vocabulary: tuple | list) -> int | None:
    options = [item for item in vocabulary if 0 < item < value]
    return max(options) if options else None


def architecture_ablations(graph: Architecture, result: dict) -> list[dict]:
    """Predeclared local interventions, with no repair of resulting designs."""
    by_id = {node.id: node for node in graph.nodes}
    details = result.get("details", {})
    edge_cycles: Counter = Counter()
    for phase in details.get("phases", {}).values():
        for resource, cycles in phase.get("resource_cycles", {}).items():
            if resource.startswith("link:"):
                src, dst = map(int, resource[5:].split("->"))
                edge_cycles[src, dst] += cycles
    active_edges = [edge for edge in graph.edges if (edge.src, edge.dst) in edge_cycles]
    critical = max(active_edges, key=lambda edge: (edge_cycles[edge.src, edge.dst], -edge.src, -edge.dst), default=None)
    assignments = details.get("assignments", [])
    main = max(assignments, key=lambda item: (item["operations"], -item["node_id"]), default=None)
    memory_id = main["memory_id"] if main else next((n.id for n in graph.nodes if n.kind in MEMORY_TYPES), None)
    variants: list[dict] = []

    def add(name: str, description: str, nodes: list[Node], edges: list[Edge]) -> None:
        variant = Architecture(copy.deepcopy(nodes), copy.deepcopy(edges), {"ablation": name,
                              "source_configuration": configuration_fingerprint(graph), "repair": False})
        variants.append({"name": name, "description": description, "architecture": variant})

    if critical is not None:
        add("remove_critical_connection", f"Remove data edge {critical.src}→{critical.dst}, the used link with largest accumulated service cycles.",
            graph.nodes, [edge for edge in graph.edges if edge is not critical])
        lower = _lower(critical.bandwidth, ATTR_VALUES["bandwidth"])
        if lower is not None:
            add("reduce_critical_bandwidth", f"Reduce edge {critical.src}→{critical.dst} from {critical.bandwidth} to {lower} bytes/cycle.",
                graph.nodes, [Edge(e.src, e.dst, lower if e is critical else e.bandwidth, e.kind) for e in graph.edges])
    if memory_id is not None:
        memory = by_id[memory_id]
        lower = _lower(memory.attrs["capacity"], ATTR_VALUES["capacity"])
        if lower is not None:
            nodes = [Node(n.id, n.kind, {**n.attrs, "capacity": lower} if n.id == memory_id else dict(n.attrs)) for n in graph.nodes]
            add("reduce_local_memory", f"Reduce used storage node {memory_id} capacity from {memory.attrs['capacity']} to {lower} bytes.", nodes, graph.edges)
        # Moving storage is an explicit type/attribute swap with a transport
        # node. This preserves inventory but can make the workload impossible.
        target = next((n for n in graph.nodes if n.kind in ("router", "transfer") and n.id != memory_id), None)
        if target is not None:
            nodes = [Node(n.id, target.kind, dict(target.attrs)) if n.id == memory_id else
                     Node(n.id, memory.kind, dict(memory.attrs)) if n.id == target.id else copy.deepcopy(n) for n in graph.nodes]
            add("relocate_memory", f"Swap storage node {memory_id} and {target.kind} node {target.id}; preserve inventory and wiring.", nodes, graph.edges)
    if main is not None:
        compute_id = main["node_id"]
        selected = by_id[compute_id]
        add("remove_primary_compute", f"Remove node {compute_id} ({selected.kind}), assigned the most workload operations, and its incident edges.",
            [node for node in graph.nodes if node.id != compute_id],
            [edge for edge in graph.edges if compute_id not in (edge.src, edge.dst)])
        replacement = "scalar" if selected.kind != "scalar" else "vector"
        nodes = [Node(n.id, replacement, {**n.attrs, "lanes": 1}) if n.id == compute_id else copy.deepcopy(n) for n in graph.nodes]
        add("replace_primary_compute", f"Replace node {compute_id} ({selected.kind}) by a one-lane {replacement}; preserve precision, ports and wiring.", nodes, graph.edges)
        lower = _lower(selected.attrs["lanes"], ATTR_VALUES["lanes"])
        if lower is not None:
            nodes = [Node(n.id, n.kind, {**n.attrs, "lanes": lower}) if n.id == compute_id else copy.deepcopy(n) for n in graph.nodes]
            add("reduce_compute_lanes", f"Reduce primary compute node {compute_id} from {selected.attrs['lanes']} to {lower} lanes.", nodes, graph.edges)
    # Exchange two branch inputs without silently removing an existing edge.
    # If a duplicate/cycle is created it is a genuine invalid intervention.
    compute_ids = {n.id for n in graph.nodes if n.kind in COMPUTE_TYPES}
    inputs = [e for e in graph.edges if e.kind == "data" and e.dst in compute_ids and e.src not in compute_ids]
    pair = next(((left, right) for i, left in enumerate(inputs) for right in inputs[i + 1:]
                 if left.src != right.src and left.dst != right.dst), None)
    if pair:
        left, right = pair
        edges = [Edge(e.src, right.dst if e is left else left.dst if e is right else e.dst, e.bandwidth, e.kind) for e in graph.edges]
        add("reorganize_branches", f"Exchange destinations of input edges {left.src}→{left.dst} and {right.src}→{right.dst}.", graph.nodes, edges)
    inactive = set(details.get("unused_compute_nodes", []))
    if inactive:
        node_id = min(inactive)
        add("remove_unused_compute", f"Remove unused compute node {node_id} and incident edges; tests whether dormant resources matter only through area/static energy.",
            [node for node in graph.nodes if node.id != node_id],
            [edge for edge in graph.edges if node_id not in (edge.src, edge.dst)])
    return variants


def _relative_improvement(candidate: dict, reference: dict) -> float | None:
    if not candidate.get("feasible") or not reference.get("feasible") or not reference.get("latency"):
        return None
    return 1 - candidate["latency"] / reference["latency"]


def _plot_ablations(rows: list[dict], baseline: float, path: Path) -> None:
    plt = _plotting()
    fig, ax = plt.subplots(figsize=(9, max(3.5, .45 * (len(rows) + 1))))
    labels = ["Original"] + [r["name"].replace("_", " ") for r in rows]
    values = [1.] + [r["latency_ratio"] for r in rows]
    for i, (label, value) in enumerate(zip(labels, values)):
        if value is None:
            ax.text(.02, i, "invalid / non-executable / infeasible", va="center", color="#a33")
        else:
            ax.barh(i, value, color="#417e6a" if i == 0 else "#6c859b")
            ax.text(value, i, f" {value:.3g}×", va="center", fontsize=8)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.axvline(1, color="#333", linewidth=.8, linestyle="--")
    ax.set(xlabel="Latency / original latency (lower is better)", title=f"Architectural interventions; original {baseline:g} cycles")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _scatter_features(graph: Architecture) -> np.ndarray:
    """Renumber-invariant count vector; not an optimal graph-edit distance."""
    types = {n.id: NODE_TYPES.index(n.kind) for n in graph.nodes}
    width = len(NODE_TYPES)
    counts = np.zeros(width + 2 * width * width + 18, dtype=np.float32)
    indegree, outdegree = Counter(), Counter()
    for n in graph.nodes:
        counts[types[n.id]] += 1
    for edge in graph.edges:
        category = 0 if edge.kind == "data" else 1
        counts[width + category * width * width + types[edge.src] * width + types[edge.dst]] += 1
        indegree[edge.dst] += 1
        outdegree[edge.src] += 1
    offset = width + 2 * width * width
    for n in graph.nodes:
        counts[offset + min(indegree[n.id], 8)] += 1
        counts[offset + 9 + min(outdegree[n.id], 8)] += 1
    return counts


def _scatter_rows(runs: list[dict], root: Path, directory: Path, resume: bool) -> tuple[list[dict], dict]:
    """All feasible full-model evaluations; distances use precomputed signatures."""
    rows, cache_hits = [], 0
    for run in runs:
        if run.get("mode", "regenerated") not in ("regenerated", "fixed"):
            continue
        corpus_path = _resolve(run["run_dir"], root) / "data" / "dataset.jsonl"
        if not corpus_path.exists():
            continue
        training = load_records(corpus_path, split="train")
        matrix = None
        for summary in run.get("search_summaries", []):
            if summary.get("method") != "monolith":
                continue
            source = summary.get("artifacts", {}).get("evaluated_candidates")
            if not source:
                continue
            path = _resolve(source, root)
            if not path.exists():
                continue
            key = _digest({"source": hashlib.sha256(path.read_bytes()).hexdigest(),
                           "training": hashlib.sha256(corpus_path.read_bytes()).hexdigest(),
                           "version": INSPECTION_VERSION})
            cache = directory / "scatter-cache" / f"{key}.json"
            if resume and cache.exists():
                rows.extend(json.loads(cache.read_text())["rows"])
                cache_hits += 1
                continue
            if matrix is None:
                matrix = np.stack([_scatter_features(Architecture.from_dict(r["architecture"])) for r in training]) if training else None
            local = []
            for record in [json.loads(line) for line in path.read_text().splitlines() if line.strip()]:
                evaluation = record.get("evaluation", {})
                if not evaluation.get("feasible"):
                    continue
                graph = Architecture.from_dict(record["architecture"])
                vector = _scatter_features(graph)
                distance = float(np.abs(matrix - vector).sum(1).min()) if matrix is not None else None
                local.append({"seed": run["seed"], "mode": run.get("mode", "regenerated"),
                              "workload": _workload_key(summary["workload"]),
                              "method": "monolith", "evaluator_call": record.get("evaluator_call"),
                              "latency": evaluation["latency"], "energy": evaluation["energy"],
                              "area": evaluation["area"], "nearest_structural_signature_distance": distance,
                              "new_topology": record.get("novelty", {}).get("new_topology"),
                              "new_configuration": record.get("novelty", {}).get("new_parameter_configuration"),
                              "topology_fingerprint": record.get("topology_fingerprint", topology_fingerprint(graph))})
            _atomic_json(cache, {"rows": local})
            rows.extend(local)
    return rows, {"scatter_cache_hits": cache_hits,
                  "distance_definition": "Minimum training L1 distance of node-type, directed typed-edge, and clipped in/out degree histograms; renumber-invariant structural proxy, not optimal GED. Exact topology novelty is independently resolved by graph isomorphism in search."}


def _plot_novelty(rows: list[dict], path: Path) -> None:
    plt = _plotting()
    kinds = sorted({r["workload"] for r in rows})
    fig, axes = plt.subplots(max(1, len(kinds)), 1, figsize=(8, max(4, 3.3 * len(kinds))), squeeze=False)
    for ax, kind in zip(axes[:, 0], kinds):
        selected = [r for r in rows if r["workload"] == kind and r["nearest_structural_signature_distance"] is not None]
        for novel in (False, True):
            part = [r for r in selected if bool(r["new_topology"]) == novel]
            ax.scatter([r["nearest_structural_signature_distance"] for r in part], [r["latency"] for r in part],
                       label="new typed topology" if novel else "known typed topology", alpha=.45, s=12,
                       color="#247a65" if novel else "#99743d")
        ax.set(xlabel="Nearest training structural-signature distance", ylabel="Estimated latency (cycles)", title=kind)
        if selected:
            ax.set_yscale("log")
            ax.legend(fontsize=8)
        ax.grid(alpha=.15)
    if not kinds:
        axes[0, 0].text(.5, .5, "No feasible model candidates yet", ha="center")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def inspect_best(run_dir: str | Path, resume: bool = True) -> dict:
    """Build full-model case studies, matched edits and targeted interventions."""
    from .structural import TrainingStructureIndex, nearest_training, structural_comparison, structural_features
    root = Path(run_dir).resolve()
    index_path = root / "research_index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"Research index missing: {index_path}; run validate-v0 first")
    index = json.loads(index_path.read_text())
    runs = index.get("runs", [])
    destination = root / "inspection"
    destination.mkdir(parents=True, exist_ok=True)
    cache = DiagnosticCache(destination / "evaluation-cache", resume=resume)
    selected: dict[tuple[str, str], tuple[dict, dict]] = {}
    global_conventional: dict[tuple[str, str], list[tuple[dict, dict]]] = {}
    for run in runs:
        if run.get("mode", "regenerated") not in ("regenerated", "fixed"):
            continue
        for summary in run.get("search_summaries", []):
            record = summary.get("best_candidate")
            if not record or not record.get("evaluation", {}).get("feasible"):
                continue
            key = (run.get("mode", "regenerated"), _workload_key(summary["workload"]))
            if summary.get("method") in ("random", "evolutionary"):
                global_conventional.setdefault(key, []).append((run, summary))
            if summary.get("method") != "monolith":
                continue
            if key not in selected or record["evaluation"]["latency"] < selected[key][1]["best_candidate"]["evaluation"]["latency"]:
                selected[key] = run, summary
    cases = []
    training_indices: dict[str, tuple[list[dict], Any]] = {}
    active_training_indices: dict[tuple[str, str], tuple[GraphIndex, int]] = {}
    for (mode, key), (run, summary) in sorted(selected.items()):
        folder = destination / mode / key
        folder.mkdir(parents=True, exist_ok=True)
        record = summary["best_candidate"]
        recorded_version = record.get("evaluator_version", summary.get("evaluator_version"))
        if recorded_version is not None and recorded_version != EVALUATOR_VERSION:
            raise ValueError(f"Case {key} was selected by evaluator {recorded_version}, but inspection uses {EVALUATOR_VERSION}. "
                             "Re-run the affected comparisons on the corrected evaluator before interpreting winners.")
        graph = canonical_order(Architecture.from_dict(record["architecture"]))
        workload = Workload.from_dict(summary["workload"])
        budget = ResourceBudget.from_dict(summary.get("resource_budget", record.get("budget", {})))
        evaluation = cache.evaluate(graph, workload, budget)
        active_graph = routed_active_graph(graph, evaluation)
        case: dict = {"workload_key": key, "workload": workload.to_dict(), "budget": budget.to_dict(),
                      "seed": run["seed"], "mode": run.get("mode", "regenerated"),
                      "evaluation": evaluation, "source_evaluation": record["evaluation"],
                      "source_record": record, "route_explanation": explain_dataflow(graph, evaluation),
                      "artifacts": {"winner": save_architecture_artifacts(graph, folder, "monolith")},
                      "case_selection": "Lowest feasible full-model latency across available primary seeds for this workload; a selected case study, not an unbiased estimate of expected performance."}
        conventional = [s for s in run.get("search_summaries", [])
                        if s.get("method") in ("random", "evolutionary") and _workload_key(s["workload"]) == key
                        and s.get("best_candidate") and s["best_candidate"]["evaluation"].get("feasible")]
        baseline = min(conventional, key=lambda s: s["best_candidate"]["evaluation"]["latency"], default=None)
        if baseline:
            baseline_record = baseline["best_candidate"]
            known = canonical_order(Architecture.from_dict(baseline_record["architecture"]))
            known_evaluation = cache.evaluate(known, workload, budget)
            case["baseline"] = {"method": baseline["method"], "evaluation": known_evaluation,
                                "relative_latency_improvement": _relative_improvement(evaluation, known_evaluation),
                                "record": baseline_record, "scope": "strongest conventional search on the SAME seed and workload"}
            case["conventional_comparison"] = structural_comparison(known, graph)
            case["artifacts"]["baseline"] = save_architecture_artifacts(known, folder, "conventional")
            write_json(folder / "conventional_comparison.json", case["conventional_comparison"])
        else:
            case["baseline"] = None
        global_pool = []
        for other_run, other_summary in global_conventional.get((mode, key), []):
            other_record = other_summary["best_candidate"]
            other_budget = ResourceBudget.from_dict(other_summary.get("resource_budget", other_record.get("budget", {})))
            if other_budget != budget:
                continue
            other_version = other_record.get("evaluator_version", other_summary.get("evaluator_version"))
            if other_version is not None and other_version != EVALUATOR_VERSION:
                raise ValueError(f"Global conventional case {key} used evaluator {other_version}; re-run the affected comparisons before inspecting winners")
            global_pool.append((other_run, other_summary))
        global_best = min(global_pool, key=lambda item: (item[1]["best_candidate"]["evaluation"]["latency"],
                                                        item[0]["seed"], item[1]["method"]), default=None)
        if global_best:
            other_run, other_summary = global_best
            other_record = other_summary["best_candidate"]
            other_graph = canonical_order(Architecture.from_dict(other_record["architecture"]))
            # Scores were already measured under the exact workload, budget and
            # corrected evaluator. Exporting/comparing requires no new calls.
            other_eval = copy.deepcopy(other_record["evaluation"])
            case["global_baseline"] = {
                "method": other_summary["method"], "seed": other_run["seed"], "mode": mode,
                "evaluation": other_eval, "relative_latency_improvement": _relative_improvement(evaluation, other_eval),
                "record": other_record, "evaluation_reused": True,
                "scope": "strongest conventional architecture across ALL available primary online-budget seeds in the SAME dataset mode, workload and resource envelope; larger total-cost searches are reported separately; selected-best comparison, not paired statistical inference"}
            case["global_conventional_comparison"] = structural_comparison(other_graph, graph)
            case["artifacts"]["global_baseline"] = save_architecture_artifacts(other_graph, folder, "global_conventional")
            write_json(folder / "global_conventional_comparison.json", case["global_conventional_comparison"])
        else:
            case["global_baseline"] = None
        source_dir = _resolve(run["run_dir"], root)
        corpus_key = str(source_dir)
        if corpus_key not in training_indices:
            records = load_records(source_dir / "data" / "dataset.jsonl", split="train")
            training_indices[corpus_key] = records, TrainingStructureIndex(records)
        training, structure_index = training_indices[corpus_key]
        active_key = corpus_key, workload.kind
        if active_key not in active_training_indices:
            active_index, active_reference_count = GraphIndex(), 0
            for example in training:
                if example.get("workload", {}).get("kind") != workload.kind:
                    continue
                mapped = routed_active_graph(Architecture.from_dict(example["architecture"]), example.get("evaluation", {}))
                if mapped is not None:
                    active_index.add(mapped)
                    active_reference_count += 1
            active_training_indices[active_key] = active_index, active_reference_count
        active_index, active_reference_count = active_training_indices[active_key]
        active_novel = not active_index.contains(active_graph) if active_graph is not None and active_reference_count else None
        case["routed_active_novelty"] = {
            "whole_graph_new_topology": record.get("novelty", {}).get("new_topology"),
            "routed_active_new_topology": active_novel,
            "active_node_count": len(active_graph.nodes) if active_graph else 0,
            "active_edge_count": len(active_graph.edges) if active_graph else 0,
            "excluded_node_count": len(graph.nodes) - len(active_graph.nodes) if active_graph else len(graph.nodes),
            "unused_compute_count": len(evaluation.get("details", {}).get("unused_compute_nodes", [])),
            "reference_workload_kind": workload.kind, "reference_records": active_reference_count,
            "distinct_training_active_topologies": len(active_index),
            "matching": "order-independent fingerprints followed by exact typed directed graph isomorphism",
            "scope": "Positive-byte numeric paths plus assigned compute/storage/merge resources. Compared with stored training evaluations of the same workload kind; sizes and resource envelopes may differ. Readiness-only and unused resources are excluded; no new evaluator calls."}
        if active_graph is not None:
            case["artifacts"]["routed_active"] = save_architecture_artifacts(active_graph, folder, "routed_active")
        nearest = nearest_training(graph, structure_index, limit=3, shortlist=12)
        neighbors = []
        for rank, item in enumerate(nearest, 1):
            known = canonical_order(Architecture.from_dict(item["training_architecture"]))
            known_eval = cache.evaluate(known, workload, budget)
            # Match diagrams and edit IDs in the same canonical coordinate frame.
            comparison = structural_comparison(known, graph)
            neighbor = {"rank": rank, "training_index": item["training_index"],
                        "comparison": comparison, "evaluation": known_eval,
                        "relative_latency_improvement": _relative_improvement(evaluation, known_eval),
                        "artifacts": save_architecture_artifacts(known, folder, f"nearest_training_{rank}")}
            known_active = routed_active_graph(known, known_eval)
            neighbor["routed_active_comparison"] = structural_comparison(known_active, active_graph) if known_active is not None and active_graph is not None else None
            neighbor["routed_active_comparison_scope"] = "Both graphs re-evaluated under the exact target workload and resource envelope; no additional calls beyond nearest-alternative diagnostics."
            write_json(folder / f"nearest_training_{rank}_comparison.json", comparison)
            neighbors.append(neighbor)
        case["nearest_training"] = neighbors
        features = structural_features(graph)
        training_motifs = set()
        for example in training:
            training_motifs.update(structural_features(Architecture.from_dict(example["architecture"])).get("functional_subgraph_motifs", {}))
        motifs = features.get("functional_subgraph_motifs", {})
        # Search exact novelty flags were evaluated against this checkpoint's
        # verified training corpus. Nearest-neighbor matching provides structure.
        case["structural_novelty"] = {**record.get("novelty", {}), "features": features,
                                     "nearest_matched_edit_upper_bound": neighbors[0]["comparison"].get("structural_edit_distance") if neighbors else None,
                                     "novel_functional_path_motifs": sorted(set(motifs) - training_motifs),
                                     "motif_interpretation": "Typed data-path combinations of primitive components; these are structural motifs, not proof of new algorithms or computing principles."}
        ablations = []
        for intervention in architecture_ablations(graph, evaluation):
            modified = intervention["architecture"]
            result = cache.evaluate(modified, workload, budget)
            path = folder / "ablations" / f"{intervention['name']}.json"
            write_json(path, modified.to_dict())
            ablations.append({"name": intervention["name"], "description": intervention["description"],
                              "evaluation": result, "latency_ratio": result["latency"] / evaluation["latency"] if result.get("feasible") else None,
                              "architecture_path": str(path), "repair_applied": False,
                              "structural_errors": validate_graph(modified, max_nodes=budget.max_nodes)})
        case["ablations"] = ablations
        _plot_ablations(ablations, evaluation["latency"], folder / "ablations.png")
        case["artifacts"]["ablation_plot"] = str(folder / "ablations.png")
        case["promising_discovery"] = {
            "novel_typed_topology": record.get("novelty", {}).get("new_topology"),
            "valid_for_workload": evaluation["valid"] and evaluation["executable"],
            "within_resources": evaluation["feasible"],
            "beats_or_matches_paired_conventional": bool(case["baseline"] and evaluation["latency"] <= case["baseline"]["evaluation"]["latency"]),
            "beats_or_matches_global_conventional": bool(case["global_baseline"] and evaluation["latency"] <= case["global_baseline"]["evaluation"]["latency"]),
            "routed_active_new_topology": active_novel,
            "robustness": "unassessed here; consult sensitivity report for the same candidate",
            "established_promising_discovery": None,
            "interpretation": "A novel feasible candidate is not labelled a promising discovery until assumption sensitivity is also assessed."}
        write_json(folder / "summary.json", case)
        cases.append(case)
    rows, distance_definition = _scatter_rows(runs, root, destination, resume)
    scatter_path = destination / "novelty_performance.csv"
    with scatter_path.open("w", newline="") as stream:
        columns = list(rows[0]) if rows else ["seed", "workload", "latency", "nearest_structural_signature_distance"]
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    _plot_novelty(rows, destination / "novelty_performance.png")
    result = {"protocol": INSPECTION_VERSION, "evaluator_version": EVALUATOR_VERSION,
              "status": "complete" if cases else "no_feasible_full_model_candidates",
              "cases": cases, "case_count": len(cases), "scatter_records": len(rows),
              "selected_case_novelty_counts": {
                  "whole_graph_new_topology": sum(c["routed_active_novelty"]["whole_graph_new_topology"] is True for c in cases),
                  "routed_active_new_topology": sum(c["routed_active_novelty"]["routed_active_new_topology"] is True for c in cases),
                  "active_novelty_unavailable": sum(c["routed_active_novelty"]["routed_active_new_topology"] is None for c in cases),
                  "scope": "Selected best cases, not all search proposals."},
              "cost": cache.cost(), "scatter_methodology": distance_definition,
              "artifacts": {"novelty_plot": str(destination / "novelty_performance.png"),
                            "scatter_csv": str(scatter_path)},
              "interpretation": "Selected architecture case studies and local interventions under one analytical evaluator; topology novelty, useful mapping, paired performance and assumption robustness are distinct questions. All additional evaluator calls are diagnostic."}
    write_json(destination / "summary.json", result)
    return result
