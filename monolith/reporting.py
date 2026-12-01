"""Inspectable, local reports for analytical (not physical) architecture results."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import json
import math
import os
import tempfile
from typing import Iterable

from .graph import Architecture, canonical_order, topology_fingerprint


METRICS = ("latency", "energy", "area")


def write_json(path: str | Path, value: dict | list) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def metric_point(record: dict) -> tuple[float, float, float] | None:
    """Only feasible finite evaluator outputs belong in a frontier."""
    evaluation = record.get("evaluation", record)
    if not evaluation.get("feasible", False):
        return None
    values = tuple(evaluation.get(key) for key in METRICS)
    if any(v is None or not math.isfinite(float(v)) for v in values):
        return None
    return tuple(float(v) for v in values)


def pareto_frontier(records: Iterable[dict]) -> list[dict]:
    front: list[dict] = []
    for record in records:
        point = metric_point(record)
        if point is None:
            continue
        points = [metric_point(item) for item in front]
        if any(all(x <= y for x, y in zip(other, point)) for other in points):
            continue
        front = [item for item, other in zip(front, points)
                 if not all(x <= y for x, y in zip(point, other))]
        front.append(record)
    return sorted(front, key=lambda item: metric_point(item))


def hypervolume(points: Iterable[tuple[float, float, float]], reference: tuple[float, float, float]) -> float:
    """Exact union volume for three minimizing objectives and a fixed reference.

    Slicing x leaves a union of rectangles in y/z. This implementation is
    deliberately small and auditable; search populations are at most hundreds.
    """
    points = sorted(set(tuple(float(v) for v in p) for p in points
                        if all(0 <= x < r for x, r in zip(p, reference))))
    if not points:
        return 0.0
    total = 0.0
    xs = sorted(set(p[0] for p in points)) + [reference[0]]
    active: list[tuple[float, float]] = []
    for left, right in zip(xs, xs[1:]):
        active.extend((p[1], p[2]) for p in points if p[0] == left)
        rectangles = sorted(active)
        area = 0.0
        best_z = reference[2]
        for index, (y, z) in enumerate(rectangles):
            best_z = min(best_z, z)
            next_y = rectangles[index + 1][0] if index + 1 < len(rectangles) else reference[1]
            area += (next_y - y) * (reference[2] - best_z)
        total += (right - left) * area
    return total


def quality_curve(records: list[dict], reference: tuple[float, float, float], objective: str) -> list[dict]:
    front: list[dict] = []
    best: float | None = None
    curve = []
    normalizer = math.prod(reference)
    for calls, record in enumerate(records, 1):
        point = metric_point(record)
        if point is not None:
            front = pareto_frontier(front + [record])
            value = float(record["evaluation"][objective])
            best = value if best is None else min(best, value)
        curve.append({"evaluator_calls": calls, "best_feasible_objective": best,
                      "pareto_size": len(front),
                      "normalized_hypervolume": hypervolume(
                          [metric_point(item) for item in front], reference) / normalizer})
    return curve


def _signature(graph: Architecture) -> tuple[Counter, Counter]:
    nodes = {node.id: node.kind for node in graph.nodes}
    return Counter(nodes.values()), Counter((nodes[edge.src], nodes[edge.dst], edge.kind)
                                           for edge in graph.edges)


def closest_training_example(graph: Architecture, training: list[dict]) -> dict | None:
    """Nearest interpretable typed-inventory/edge histogram, not graph edit distance."""
    if not training:
        return None
    node_counts, edge_counts = _signature(graph)
    best = None
    best_distance = math.inf
    for index, record in enumerate(training):
        other = Architecture.from_dict(record["architecture"])
        other_nodes, other_edges = _signature(other)
        distance = sum(abs(node_counts[k] - other_nodes[k]) for k in node_counts.keys() | other_nodes.keys())
        distance += sum(abs(edge_counts[k] - other_edges[k]) for k in edge_counts.keys() | other_edges.keys())
        if distance < best_distance:
            best = index, other, other_nodes, other_edges
            best_distance = distance
    index, other, other_nodes, other_edges = best
    return {
        "training_record_index": index,
        "distance": best_distance,
        "distance_definition": "L1 node-type counts plus directed typed-edge counts; not an optimal graph edit distance",
        "training_topology_fingerprint": topology_fingerprint(other),
        "node_type_count_changes": {k: node_counts[k] - other_nodes[k]
                                    for k in sorted(node_counts.keys() | other_nodes.keys())
                                    if node_counts[k] != other_nodes[k]},
        "typed_edge_count_changes": {" -> ".join(k): edge_counts[k] - other_edges[k]
                                     for k in sorted(edge_counts.keys() | other_edges.keys())
                                     if edge_counts[k] != other_edges[k]},
        "training_architecture": other.to_dict(),
        "candidate_architecture": graph.to_dict(),
        "attribute_note": "Inspect node/edge attributes in the two saved architecture JSONs; node IDs are not a matched edit mapping.",
    }


def _plotting():
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "monolith-matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_architecture(graph: Architecture, path: str | Path, title: str = "Architecture") -> None:
    import networkx as nx
    plt = _plotting()
    from matplotlib.patches import FancyArrowPatch
    from matplotlib.lines import Line2D
    graph = canonical_order(graph)
    network = graph.to_networkx()
    layers = [sorted(layer) for layer in nx.topological_generations(network)]
    positions, depths = {}, {}
    for depth, layer in enumerate(layers):
        for index, node in enumerate(layer):
            y = (index - (len(layer) - 1) / 2) * 1.5
            if len(layer) == 1:
                y += .28 if depth % 2 else -.28
            positions[node] = (float(depth), y)
            depths[node] = depth
    max_layer = max(map(len, layers), default=1)
    max_skip = max((depths[e.dst] - depths[e.src] for e in graph.edges), default=1)
    arc_margin = max(1., max_skip * .14)
    fig, axis = plt.subplots(figsize=(max(8, len(layers) * 1.6), max(5, max_layer * 1.1 + arc_margin)))
    for edge in graph.edges:
        source, target = positions[edge.src], positions[edge.dst]
        distance = depths[edge.dst] - depths[edge.src]
        bend = (min(.22, .10 + distance * .01) * (1 if (edge.src + edge.dst) % 2 else -1)) if distance > 1 else 0.
        color = "#7c4e9d" if edge.kind == "control" else "#556b7a"
        axis.add_patch(FancyArrowPatch(source, target, arrowstyle="-|>", mutation_scale=12,
                                     shrinkA=38, shrinkB=38, linewidth=.85, color=color,
                                     linestyle="--" if edge.kind == "control" else "-",
                                     connectionstyle=f"arc3,rad={bend}", zorder=1))
        dx, dy = target[0] - source[0], target[1] - source[1]
        x = (source[0] + target[0]) / 2 + bend * dy / 2
        y = (source[1] + target[1]) / 2 - bend * dx / 2
        axis.text(x, y, str(edge.bandwidth), fontsize=6, ha="center", va="center", color=color,
                  bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85, "pad": .5}, zorder=2)
    for node in graph.nodes:
        if node.kind in ("register", "scratchpad"):
            capacity = node.attrs["capacity"]
            storage = f"{capacity / 1024:g} KiB" if capacity >= 1024 else f"{capacity} B"
            detail = f"{storage}\n{node.attrs['bandwidth']} B/cycle"
            color = "#e5f0da"
        elif node.kind in ("scalar", "vector", "mac", "matrix", "reduction"):
            detail = f"{node.attrs['lanes']} lanes · {node.attrs['precision']}-bit\n{node.attrs['bandwidth']} B/cycle"
            color = "#dce8f2"
        else:
            detail = "readiness" if node.kind == "control" else f"{node.attrs['bandwidth']} B/cycle"
            color = "#eee3f2" if node.kind == "control" else "#eeeeee"
        axis.text(*positions[node.id], f"{node.id}: {node.kind}\n{detail}", ha="center", va="center",
                  fontsize=8, zorder=3, bbox={"boxstyle": "round,pad=.5", "facecolor": color,
                                             "edgecolor": "#71808a", "linewidth": .8})
    ys = [position[1] for position in positions.values()]
    axis.set_xlim(-.65, max(positions[n][0] for n in positions) + .65)
    axis.set_ylim(min(ys) - arc_margin, max(ys) + arc_margin)
    axis.legend(handles=[Line2D([0], [0], color="#556b7a", label="numeric data"),
                         Line2D([0], [0], color="#7c4e9d", linestyle="--", label="readiness/control")],
                loc="lower center", ncol=2, frameon=False, fontsize=8)
    axis.set_title(title + "\nEdge labels: bytes/cycle; analytical architecture (SVG available for zoom)")
    axis.axis("off")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    if path.suffix.lower() != ".svg":
        fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)


def save_architecture_artifacts(graph: Architecture, directory: str | Path, name: str = "architecture") -> dict:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    json_path, plot_path = directory / f"{name}.json", directory / f"{name}.png"
    write_json(json_path, graph.to_dict())
    plot_architecture(graph, plot_path, name)
    return {"architecture_json": str(json_path), "topology_diagram": str(plot_path),
            "topology_svg": str(plot_path.with_suffix(".svg"))}


def plot_search(records: list[dict], path: str | Path, objective: str) -> None:
    plt = _plotting()
    feasible = [record for record in records if metric_point(record) is not None]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    if feasible:
        scatter = axes[0].scatter([r["evaluation"]["latency"] for r in feasible],
                                  [r["evaluation"]["energy"] for r in feasible],
                                  c=[r["evaluation"]["area"] for r in feasible], cmap="viridis")
        fig.colorbar(scatter, ax=axes[0], label="Normalized area")
        front = pareto_frontier(feasible)
        axes[0].scatter([r["evaluation"]["latency"] for r in front],
                        [r["evaluation"]["energy"] for r in front],
                        facecolors="none", edgecolors="black", s=100, label="3-objective Pareto")
        axes[0].legend(fontsize=8)
    else:
        axes[0].text(.5, .5, "No feasible evaluated candidates", ha="center", transform=axes[0].transAxes)
    axes[0].set(xlabel="Estimated latency (cycles)", ylabel="Normalized energy")
    best = None
    xs, ys = [], []
    for i, record in enumerate(records, 1):
        if metric_point(record) is not None:
            value = record["evaluation"][objective]
            best = value if best is None else min(best, value)
        if best is not None:
            xs.append(i)
            ys.append(best)
    axes[1].plot(xs, ys)
    axes[1].set(xlabel="Online evaluator calls", ylabel=f"Best feasible {objective}")
    if ys and all(y > 0 for y in ys):
        axes[1].set_yscale("log")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_benchmark(summaries: list[dict], path: str | Path) -> None:
    plt = _plotting()
    kinds = list(dict.fromkeys(s["workload"]["kind"] for s in summaries))
    fig, axes = plt.subplots(len(kinds), 2, figsize=(11, 3.5 * len(kinds)), squeeze=False)
    for row, kind in enumerate(kinds):
        for summary in [s for s in summaries if s["workload"]["kind"] == kind]:
            curve = summary["quality_curve"]
            xs = [p["evaluator_calls"] for p in curve]
            axes[row, 0].plot(xs, [p["best_feasible_objective"] for p in curve], label=summary["method"])
            axes[row, 1].plot(xs, [p["normalized_hypervolume"] for p in curve], label=summary["method"])
        axes[row, 0].set(title=kind, xlabel="Online evaluator calls", ylabel="Best feasible objective")
        objective = next(s["objective"] for s in summaries if s["workload"]["kind"] == kind)
        unit = "cycles" if objective == "latency" else "normalized"
        axes[row, 0].set_ylabel(f"Best feasible {objective} ({unit})")
        values = [p["best_feasible_objective"] for s in summaries if s["workload"]["kind"] == kind
                  for p in s["quality_curve"] if p["best_feasible_objective"] is not None]
        if values and all(value > 0 for value in values):
            axes[row, 0].set_yscale("log")
            axes[row, 0].set_ylabel(f"Best feasible {objective} ({unit}; log scale)")
        axes[row, 1].set(title=kind, xlabel="Online evaluator calls", ylabel="Normalized Pareto hypervolume")
        for axis in axes[row]:
            axis.legend(fontsize=8)
            axis.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
