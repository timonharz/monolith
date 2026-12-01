"""Offline, source-backed reports for Monolith Real-1.

Reporting is read-only with respect to experiments: no model, synthesis,
simulation, or formal-verification work is started here. Missing measurements
stay missing. A circuit's timing estimate is never relabeled workload latency.
"""
from __future__ import annotations

import base64
from collections import Counter
import csv
import hashlib
import html
import json
import math
from pathlib import Path
import textwrap
from typing import Any

from .reporting import _plotting


PROTOCOL = "monolith-real-1-report-v1"
METHODS = ("trained", "untrained", "frequency", "random")
COLORS = {"trained": "#167559", "untrained": "#a36d91", "frequency": "#697786", "random": "#bd7b37"}
EVIDENCE_BOUNDARIES = (
    "Authentic upstream RTL is human-engineered source evidence. Extracted graph regions are views of those designs, not independent architectures.",
    "Synthesis and formal/simulation outputs are EDA-derived evidence tied to the recorded tools, libraries, and constraints. Generic cell count is not physical area.",
    "Critical-path delay is not program execution time. No workload throughput follows from a combinational timing estimate alone.",
    "Model-generated local edits remain generated candidates, including when they pass verification. Functional equivalence does not establish a new processor architecture.",
    "Physical-silicon measurements require separate measurement records; none are inferred from open-source RTL or synthesis.",
)


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _num(value: Any, digits: int = 3) -> str:
    if not _finite(value):
        return "—"
    if isinstance(value, int):
        return f"{value:,}"
    return f"{value:,.{digits}f}".rstrip("0").rstrip(".")


def _path(value: str | Path, root: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _read(path: Path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def _stage(value: Any, root: Path) -> dict:
    """Accept either the saved stage object or a reference to its summary."""
    if isinstance(value, (str, Path)):
        result = _read(_path(value, root), {})
        return result if isinstance(result, dict) else {"records": result}
    if not isinstance(value, dict):
        return {}
    for key in ("summary", "summary_path", "manifest", "manifest_path"):
        nested = value.get(key)
        if isinstance(nested, (dict, str, Path)):
            return {**value, **_stage(nested, root)}
    return value


def _records(value: Any, root: Path) -> list[dict]:
    if isinstance(value, list):
        return [row for row in value if isinstance(row, dict)]
    if isinstance(value, dict):
        for key in ("records", "measurements", "views"):
            if isinstance(value.get(key), list):
                return _records(value[key], root)
        return []
    if isinstance(value, (str, Path)):
        path = _path(value, root)
        if not path.is_file():
            return []
        if path.suffix == ".jsonl":
            return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        loaded = _read(path, [])
        return _records(loaded, root)
    return []


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def _csv(path: Path, records: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in records for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value
                         for key, value in row.items()} for row in records)


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    return '<div class="table-wrap"><table><thead><tr>' + ''.join(
        f'<th>{html.escape(str(label))}</th>' for label in headers) + '</tr></thead><tbody>' + ''.join(
        '<tr>' + ''.join(f'<td>{html.escape(str(value))}</td>' for value in row) + '</tr>' for row in rows) + '</tbody></table></div>'


def _markdown_table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    def cell(value):
        return str(value).replace("|", "\\|").replace("\n", " ")
    return ["| " + " | ".join(map(cell, headers)) + " |", "| " + " | ".join("---" for _ in headers) + " |",
            *("| " + " | ".join(map(cell, row)) + " |" for row in rows), ""]


def _image(path: Path, caption: str) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode()
    return '<figure><img src="data:image/png;base64,' + encoded + '" alt="' + html.escape(caption, quote=True) + '"><figcaption>' + html.escape(caption) + '</figcaption></figure>'


def _compact(value: Any, max_items: int = 30) -> Any:
    """Keep long record arrays in JSON files, not enormous HTML text nodes."""
    if isinstance(value, dict):
        return {str(key): _compact(item, max_items) for key, item in value.items()
                if key not in {"state_dict", "optimizer_state", "records", "proposals", "views", "history", "checks"}}
    if isinstance(value, list):
        return [_compact(item, max_items) for item in value[:max_items]] + (
            [{"additional_items_in_source": len(value) - max_items}] if len(value) > max_items else [])
    return value


def _details(title: str, value: Any) -> str:
    return '<details><summary>' + html.escape(title) + '</summary><pre>' + html.escape(
        json.dumps(_compact(value), indent=2, sort_keys=True, allow_nan=False)) + '</pre></details>'


def source_rows(sources: dict) -> list[dict]:
    records = sources.get("designs", sources.get("sources", sources.get("records", [])))
    if isinstance(records, dict):
        records = [dict(row, source_id=key) for key, row in records.items() if isinstance(row, dict)]
    output = []
    for row in records if isinstance(records, list) else []:
        if not isinstance(row, dict):
            continue
        provenance = row.get("provenance") or {}
        merged = {**provenance, **row}
        license_info = merged.get("license", merged.get("spdx", merged.get("license_spdx")))
        output.append({"source_id": merged.get("source_id", merged.get("id")),
                       "parent_design": merged.get("parent_design", merged.get("source_id", merged.get("design_id", merged.get("id")))),
                       "family": merged.get("family"), "top": merged.get("top"),
                       "repository": merged.get("repo_url", merged.get("repository", merged.get("url"))),
                       "commit": merged.get("commit"), "license": license_info,
                       "authenticity": merged.get("authenticity"), "augmentation": merged.get("augmentation"),
                       "quality_tier": merged.get("quality_tier"), "split": merged.get("split"),
                       "source_file_count": len(merged.get("source_files", [])) if isinstance(merged.get("source_files"), (list, dict)) else None})
    return output


def corpus_summary(sources: dict, extraction: dict, views: list[dict]) -> dict:
    rows = source_rows(sources)
    family_counts = Counter()
    parent_ids = set()
    per_family: dict[str, dict] = {}
    for view in views:
        provenance = view.get("provenance") or {}
        family = provenance.get("family", view.get("family", "unknown"))
        parent = provenance.get("parent_design", provenance.get("source_id", provenance.get("design_id")))
        if parent is not None:
            parent_ids.add((family, str(parent)))
        family_counts[family] += 1
        entry = per_family.setdefault(family, {"family": family, "views": 0, "nodes_in_views": 0,
                                               "modules": set(), "splits": set(), "overlap_to_train": 0,
                                               "unseen_in_training": 0, "overlap_not_audited": 0})
        entry["views"] += 1
        entry["nodes_in_views"] += len(view.get("nodes", []))
        entry["modules"].add((str(parent), view.get("source_module")))
        entry["splits"].add(view.get("split", "unassigned"))
        entry["overlap_to_train"] += int(view.get("overlap_to_train") is True)
        entry["unseen_in_training"] += int(view.get("overlap_to_train") is False)
        entry["overlap_not_audited"] += int(view.get("overlap_to_train") is None)
    for entry in per_family.values():
        entry["module_count"] = len(entry.pop("modules"))
        entry["splits"] = sorted(entry["splits"])
    source_families = {row["family"] for row in rows if row["family"] is not None}
    source_parents = {(row["family"], str(row["parent_design"])) for row in rows if row["parent_design"] is not None}
    return {"source_manifest_rows": len(rows), "source_families": len(source_families),
            "source_parent_designs": len(source_parents), "extracted_view_count": len(views),
            "extracted_view_parent_groups": len(parent_ids), "per_family": list(per_family.values()),
            "count_scope": "Module tops, graph views, and overlapping gates are correlated observations from the recorded parent designs; they are not independently engineered processor architectures.",
            "extraction_summary": _compact(extraction)}


def learning_rows(training: dict) -> list[dict]:
    result = []
    for control, evaluation in (training.get("controls") or {}).items():
        for scope in ("by_split", "by_family"):
            for group, metrics in (evaluation.get(scope) or {}).items():
                node, edge = metrics.get("node", {}), metrics.get("edge", {})
                result.append({"control": control, "scope": scope, "group": group,
                               "masked_test_fingerprint": evaluation.get("masked_test_fingerprint", metrics.get("masked_test_fingerprint")),
                               "masked_node_targets": node.get("masked_targets"),
                               "known_node_targets": node.get("known_targets"), "unknown_node_targets": node.get("unknown_targets"),
                               "known_node_accuracy": node.get("known_accuracy"), "overall_node_accuracy": node.get("overall_accuracy"),
                               "known_node_cross_entropy": node.get("known_cross_entropy"),
                               "edge_targets": edge.get("targets"), "edge_source_top1_accuracy": edge.get("source_top1_accuracy"),
                               "edge_source_cross_entropy": edge.get("source_cross_entropy"), "edge_mrr": edge.get("mean_reciprocal_rank"),
                               "edge_auc": edge.get("binary_auc"), "edge_average_precision": edge.get("binary_average_precision")})
    return result


def control_mask_audit(training: dict) -> dict:
    values = {control: result.get("masked_test_fingerprint")
              for control, result in (training.get("controls") or {}).items()}
    present = [value for value in values.values() if value is not None]
    complete = len(values) >= 2 and len(present) == len(values)
    return {"fingerprints": values,
            "passed": len(set(present)) == 1 if complete else None,
            "interpretation": "Comparison requires identical saved deterministic masks; missing fingerprints leave comparability unverified."}


def learning_comparisons(training: dict) -> dict:
    """Describe paired controls without treating correlated metrics as trials."""
    if control_mask_audit(training)["passed"] is not True:
        return {"status": "unverified", "observations": [],
                "interpretation": "Control-mask comparability is unverified; no comparative learning conclusion is drawn."}
    rows = learning_rows(training)
    comparisons, observations = [], []
    groups = sorted({row["group"] for row in rows if row["scope"] == "by_split" and row["group"] != "train"})
    for group in groups:
        controls = {row["control"]: row for row in rows if row["scope"] == "by_split" and row["group"] == group}
        for key, label in (("known_node_accuracy", "known-cell accuracy"), ("edge_source_top1_accuracy", "edge source top-1 accuracy")):
            values = {method: controls.get(method, {}).get(key) for method in ("trained", "untrained", "frequency")}
            if not all(_finite(value) for value in values.values()):
                continue
            exceeds = values["trained"] > max(values["untrained"], values["frequency"])
            comparisons.append({"split": group, "metric": key, **values, "trained_exceeds_both_controls": exceeds})
            observation = f"{group}: {label} is " + ", ".join(f"{method} {100 * value:.1f}%" for method, value in values.items()) + "."
            targets = {method: controls.get(method, {}).get("known_node_targets") for method in values}
            if key == "known_node_accuracy" and all(_finite(value) and value > 0 for value in targets.values()) and len(set(targets.values())) == 1:
                count = targets["trained"]
                exact = {method: value * count for method, value in values.items()}
                if all(abs(value - round(value)) < 1e-6 for value in exact.values()):
                    delta = round(exact["trained"]) - round(exact["frequency"])
                    observation += f" The trained-minus-frequency difference is {delta:+d} correct cells out of {int(count)} known masked targets."
            observations.append(observation)
    wins = sum(row["trained_exceeds_both_controls"] for row in comparisons)
    interpretation = (f"The trained model exceeds both controls in {wins} of {len(comparisons)} recorded held-out split/metric comparisons; ties do not count as improvements. "
                      "These are correlated descriptive measurements, not independent replications or a significance test. Local graph recovery does not establish useful circuit optimization.") if comparisons else "Comparable held-out metric triplets have not been recorded."
    return {"status": "available" if comparisons else "unavailable", "comparisons": comparisons,
            "observations": observations, "interpretation": interpretation}


def candidate_rows(candidates: dict) -> list[dict]:
    output = []
    for target in candidates.get("targets", []):
        for method, summary in (target.get("methods") or {}).items():
            counts = summary.get("counts") or {}
            output.append({"design_id": target.get("design_id"), "family": target.get("family"),
                           "top": target.get("top"), "method": method,
                           **{key: counts.get(key) for key in ("raw_proposals", "no_op", "changed", "duplicate", "invalid", "formal_proven",
                               "formal_disproven", "formal_inconclusive", "changed_formal_proven", "changed_unique_formal_proven", "unique_verified_local_edits")}})
    return output


def measurement_rows(candidates: dict) -> list[dict]:
    """Flatten recorded EDA outputs; absent metrics remain absent, never inferred."""
    rows = []
    for target in candidates.get("targets", []):
        baseline = target.get("baseline", {}).get("synthesis", {})
        records = [{"method": "baseline", "proposal": None, "changed": False,
                    "duplicate": False, "metrics": baseline.get("metrics"), "relative_metrics": {}}]
        for method, result in target.get("methods", {}).items():
            records.extend({**record, "method": method} for record in result.get("synthesis_comparisons", []))
        for record in records:
            metrics = record.get("metrics") or {}
            row = {"family": target.get("family"), "design_id": target.get("design_id"),
                   "top": target.get("top"), "method": record["method"],
                   "proposal": record.get("proposal"), "changed": record.get("changed"),
                   "duplicate": record.get("duplicate")}
            for key in ("cell_count", "cell_area_library_units", "critical_path_ns", "power_watts", "workload_latency_cycles"):
                value = metrics.get(key)
                row[key] = value if _finite(value) else None
            value = (record.get("relative_metrics") or {}).get("cell_area_library_units_reduction_fraction")
            row["area_reduction_fraction"] = value if _finite(value) else None
            rows.append(row)
    return rows


def simulation_rows(simulation: dict) -> list[dict]:
    rows = []
    for label in ("baseline", "negative_control"):
        for bench in simulation.get(label, {}).get("benches", []):
            rows.append({"suite": label, "top": bench.get("top"),
                         **{key: bench.get(key) for key in ("expected_tests", "reported_tests", "passed_checks", "failed_checks", "passed", "result_accounting_consistent")}})
    return rows


def timing_rows(timing: dict) -> list[dict]:
    rows = []
    for record in timing.get("records", []):
        result = record.get("result") or {}
        value = (result.get("metrics") or {}).get("critical_path_ns")
        measured = result.get("measurement_status") == "measured" and _finite(value)
        rows.append({**{key: record.get(key) for key in ("design_id", "top", "method", "proposal", "changed", "duplicate")},
                     "measurement_status": result.get("measurement_status"),
                     "critical_path_ns": value if measured else None,
                     "log_path": result.get("log_path"), "job_id": result.get("job_id")})
    return rows


def candidate_timing(candidates: dict) -> dict:
    records = []
    for target in candidates.get("targets", []):
        identity = {key: target.get(key) for key in ("design_id", "top", "family")}
        baseline = target.get("baseline", {}).get("timing")
        if baseline:
            records.append({**identity, "method": "baseline", "proposal": None, "result": baseline})
        for method, value in target.get("methods", {}).items():
            for row in value.get("synthesis_comparisons", []):
                if row.get("timing"):
                    records.append({**identity, "method": method,
                                    **{key: row.get(key) for key in ("proposal", "changed", "duplicate")}, "result": row["timing"]})
    return {"status": "recorded", "records": records,
            "scope": "Saved candidate and baseline timing results; repeated no-op references are not additional EDA jobs."} if records else {}


def cost_rows(extraction: dict, training: dict, candidates: dict, simulation: dict) -> list[dict]:
    specs = [
        ("Offline source elaboration", "Recorded tool processes", extraction.get("elaboration_tool_calls"), "process invocations"),
        ("Offline source elaboration", "New tool processes this invocation", extraction.get("new_elaboration_tool_calls_this_invocation"), "process invocations"),
        ("Offline graph extraction", "Extraction/comparison elapsed time this invocation", extraction.get("extraction_elapsed_seconds"), "seconds"),
        ("Model training", "Cumulative training time", training.get("training_total_seconds"), "seconds"),
        ("Model training", "Cumulative gradient updates", training.get("gradient_updates"), "updates"),
        ("Candidate checking", "Recorded tool processes", candidates.get("cost", {}).get("recorded_tool_invocations"), "process invocations"),
        ("Candidate checking", "New tool processes this invocation", candidates.get("cost", {}).get("new_tool_invocations_total_this_invocation"), "process invocations"),
        ("Candidate checking", "This invocation elapsed time", candidates.get("elapsed_seconds_this_invocation"), "seconds"),
        ("Authentic workload checks", "Recorded tool processes", simulation.get("tool_invocations"), "process invocations"),
        ("Authentic workload checks", "New tool processes this invocation", simulation.get("new_tool_invocations"), "process invocations"),
        ("Authentic workload checks", "Saved simulation job time", simulation.get("simulation_job_seconds"), "seconds"),
    ]
    return [{"stage": stage, "measurement": label, "value": value if _finite(value) else None, "unit": unit}
            for stage, label, value, unit in specs]


def verified_edit_rows(candidates: dict, root: Path) -> list[dict]:
    """Inspect the saved changed candidates; this never invokes an EDA tool."""
    proposals = _records(candidates.get("artifacts", {}).get("proposals"), root)
    rows = []
    for proposal in proposals:
        if not proposal.get("changed") or not proposal.get("verified_local_edit") or proposal.get("duplicate"):
            continue
        edit = proposal.get("edit") or {}
        saved = _stage(proposal.get("netlist_json"), root)
        cell = saved.get("modules", {}).get(proposal.get("top"), {}).get("cells", {}).get(edit.get("cell"), {})
        parameters = cell.get("parameters") or {}
        widths = {}
        for name in ("A_WIDTH", "B_WIDTH", "Y_WIDTH"):
            value = parameters.get(name)
            widths[name] = int(value, 2) if isinstance(value, str) and value and set(value) <= {"0", "1"} else value if isinstance(value, int) else None
        parity_identity = ({edit.get("original_type"), edit.get("replacement_type")} == {"$add", "$sub"}
                           and all(width == 1 for width in widths.values()))
        rows.append({**{key: proposal.get(key) for key in ("design_id", "method", "proposal", "candidate_circuit_digest", "netlist_json")},
                     **{key: edit.get(key) for key in ("kind", "cell", "original_type", "replacement_type")},
                     **widths, "connections": cell.get("connections"),
                     "interpretation": "One-bit addition and subtraction are identical modulo 2 (both XOR). This is an arithmetic identity, not a new computational structure." if parity_identity else "A verified local edit; novelty beyond difference from its source has not been established."})
    return rows


def candidate_assessment(candidates: dict, measurements: list[dict], timings: list[dict]) -> dict:
    observations, comparisons = [], []
    for rows, key, label in ((measurements, "cell_area_library_units", "mapped cell area"), (timings, "critical_path_ns", "constrained critical-path delay")):
        baselines = {row["design_id"]: row.get(key) for row in rows if row["method"] == "baseline"}
        counts = {"improved": 0, "tied": 0, "worsened": 0}
        for row in rows:
            value, baseline = row.get(key), baselines.get(row["design_id"])
            if row.get("changed") is not True or row.get("duplicate") is True or not _finite(value) or not _finite(baseline):
                continue
            counts["improved" if value < baseline else "worsened" if value > baseline else "tied"] += 1
        count = sum(counts.values())
        if count:
            comparisons.append({"metric": key, "comparisons": count, **counts})
            observations.append(f"For {label}, {counts['improved']} changed candidates improve on their source, {counts['tied']} tie and {counts['worsened']} worsen ({count} per-method, nonduplicate comparisons).")
    if comparisons and all(row["improved"] == 0 for row in comparisons):
        observations.append("No measured area or timing advantage was demonstrated by the changed candidates. These local edits do not establish a practical architecture-search advantage.")
    return {"raw_proposals": candidates.get("raw_proposals"),
            "distinct_target_circuit_pairs": candidates.get("unique_candidate_circuits"),
            "verified_changed_target_circuit_pairs": candidates.get("unique_verified_changed_circuits"),
            "metric_comparisons": comparisons, "observations": observations,
            "scope": "Global counts deduplicate (target, exact circuit digest) pairs across methods. Comparisons can reuse the same circuit across methods; exact digest difference is not structural novelty against the training corpus."}


def _history(training: dict, root: Path) -> list[dict]:
    return _records(training.get("history", training.get("history_path")), root)


def _training_plot(training: dict, root: Path, out: Path) -> Path | None:
    rows = _history(training, root)
    if not rows:
        return None
    plt = _plotting()
    figure, axis = plt.subplots(figsize=(9, 4))
    plotted = False
    for label, color in (("train", "#167559"), ("validation", "#b67b38")):
        points = []
        for row in rows:
            nested = row.get(label, row.get("val", {}) if label == "validation" else row.get("training", {}))
            value = nested.get("loss") if isinstance(nested, dict) else nested
            if not _finite(value):
                value = row.get(f"{label}_loss", row.get("val_loss") if label == "validation" else None)
            if _finite(row.get("epoch")) and _finite(value):
                points.append((row["epoch"], value))
        if points:
            axis.plot(*zip(*points), label=label, color=color, marker="o" if len(points) == 1 else None)
            plotted = True
    if not plotted:
        plt.close(figure)
        return None
    axis.set(xlabel="Epoch", ylabel="Recorded self-supervised loss", title="Learning from authentic RTL graph regions")
    axis.grid(alpha=.2)
    axis.legend()
    figure.tight_layout()
    path = out / "training.png"
    figure.savefig(path, dpi=140)
    plt.close(figure)
    return path


def _controls_plot(rows: list[dict], out: Path) -> Path | None:
    selected = [row for row in rows if row["scope"] == "by_split" and row["group"] != "train"]
    if not selected:
        return None
    plt = _plotting()
    groups = sorted({row["group"] for row in selected})
    controls = [name for name in METHODS if any(row["control"] == name for row in selected)]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for axis, metric, title in zip(axes, ("known_node_accuracy", "edge_source_top1_accuracy"),
                                  ("Masked known-cell type accuracy", "Masked source-connection accuracy")):
        for index, control in enumerate(controls):
            points = []
            for group in groups:
                row = next((row for row in selected if row["group"] == group and row["control"] == control), {})
                points.append(row.get(metric))
            positions = [i + (index - (len(controls) - 1) / 2) * .22 for i in range(len(groups))]
            for position, value in zip(positions, points):
                if _finite(value):
                    axis.bar(position, value, width=.2, color=COLORS.get(control, "#6b7c80"),
                             label=control if position == positions[0] else None)
        axis.set_xticks(range(len(groups)), groups)
        axis.set(title=title, ylabel="Accuracy", ylim=(0, 1))
        axis.grid(axis="y", alpha=.2)
    if controls:
        axes[0].legend(fontsize=8)
    figure.tight_layout()
    path = out / "controls.png"
    figure.savefig(path, dpi=140)
    plt.close(figure)
    return path


def _view_plot(view: dict, out: Path, number: int) -> tuple[Path, str] | None:
    nodes = view.get("nodes") or []
    if not nodes or len(nodes) > 40:
        return None
    import networkx as nx
    plt = _plotting()
    graph = nx.DiGraph()
    labels, colors = {}, []
    for node in nodes:
        ident = node["id"]
        graph.add_node(ident)
        labels[ident] = f"{ident}: {node.get('cell_type', '?')}\n{node.get('input_width', '?')}→{node.get('output_width', '?')} bits"
        colors.append("#e6cbb0" if node.get("sequential") else "#cfe2df")
    edge_labels = {}
    for edge in view.get("edges", []):
        if edge.get("src") in graph and edge.get("dst") in graph:
            pair = edge["src"], edge["dst"]
            graph.add_edge(*pair)
            pin = f"{edge.get('src_port', '?')}→{edge.get('dst_port', '?')} ({edge.get('width', '?')})"
            edge_labels[pair] = pin if pair not in edge_labels else edge_labels[pair] + "\n" + pin
    position = nx.circular_layout(graph) if len(nodes) > 4 else nx.spring_layout(graph, seed=11, iterations=100)
    size = max(8, len(nodes) * .33)
    figure, axis = plt.subplots(figsize=(size, size) if len(nodes) > 4 else (9, 5))
    nx.draw_networkx_nodes(graph, position, node_color=colors, node_size=1800, edgecolors="#657b80", ax=axis)
    nx.draw_networkx_labels(graph, position, labels=labels, font_size=7, ax=axis)
    nx.draw_networkx_edges(graph, position, ax=axis, arrows=True, arrowstyle="-|>", node_size=1900,
                           edge_color="#667d88", connectionstyle="arc3,rad=0.04")
    if len(nodes) <= 16 and len(edge_labels) <= 12:
        nx.draw_networkx_edge_labels(graph, position, edge_labels=edge_labels, font_size=6, ax=axis)
    provenance = view.get("provenance") or {}
    caption = (f"Authentic RTL view: {provenance.get('family', 'unknown family')} / {view.get('source_module', 'unknown module')}. "
               f"{len(nodes)} extracted cells; boundaries remain in the graph JSON. Sequential cells are orange. "
               "Positions are diagram layout, not physical placement; port labels are shown for sparse views. "
               "This bounded view is not a complete processor or an independently designed architecture.")
    axis.set_title(f"{provenance.get('family', '')}: {view.get('source_module', '')}\n{view.get('view_id', '')[:16]}", fontsize=12)
    axis.axis("off")
    figure.tight_layout()
    path = out / f"rtl_view_{number}.png"
    figure.savefig(path, dpi=140)
    plt.close(figure)
    return path, caption


def _hierarchy_plot(design: dict, root: Path, out: Path, number: int) -> tuple[Path, str] | None:
    path_value = design.get("graph_path", design.get("hierarchical_graph"))
    saved = _read(_path(path_value, root), {}) if isinstance(path_value, (str, Path)) else design.get("graph", {})
    if not isinstance(saved, dict) or not saved.get("modules"):
        return None
    import networkx as nx
    plt = _plotting()
    graph = nx.DiGraph()
    modules = saved["modules"]
    tops = saved.get("top_modules", [])
    for name in modules:
        graph.add_node(name)
    instance_counts = Counter()
    for item in saved.get("hierarchy", []):
        parent, child = item.get("parent_module"), item.get("child_module")
        if parent in graph and child in graph:
            graph.add_edge(parent, child)
            instance_counts[parent, child] += 1
    # The full hierarchy stays in the JSON; large diagrams show a declared view.
    selected = list(tops)
    for node in sorted(graph.nodes):
        if node not in selected:
            selected.append(node)
        if len(selected) >= 24:
            break
    graph = graph.subgraph(selected).copy()
    labels = {}
    for name in graph:
        module = modules[name]
        cells = module.get("graph", {}).get("cell_count")
        if cells is None:
            cells = len(module.get("yosys_module", {}).get("cells", {}))
        label = name if len(name) <= 52 else name[:24] + "…" + name[-24:]
        labels[name] = textwrap.fill(label, width=27) + f"\n{cells} cells in definition"
    if nx.is_directed_acyclic_graph(graph):
        layers = [sorted(layer) for layer in nx.topological_generations(graph)]
        positions = {node: (depth * 3, (len(layer) - 1) / 2 - rank)
                     for depth, layer in enumerate(layers) for rank, node in enumerate(layer)}
        width, height = max(9, len(layers) * 3), max(5, max(map(len, layers)) * .8)
    else:
        layers = None
        positions = nx.spring_layout(graph, seed=17, iterations=100)
        width, height = max(9, len(graph) * .6), max(5, len(graph) * .4)
    figure, axis = plt.subplots(figsize=(width, height))
    nx.draw_networkx_edges(graph, positions, ax=axis, arrows=True, node_size=3400,
                           edge_color="#7b8f97", arrowsize=16)
    for name, (x, y) in positions.items():
        axis.text(x, y, labels[name], ha="center", va="center", fontsize=8,
                  bbox={"boxstyle": "round,pad=.5", "facecolor": "#aacfc1" if name in tops else "#e2ebe9",
                        "edgecolor": "#657b80"})
    if len(graph) <= 14:
        nx.draw_networkx_edge_labels(graph, positions, edge_labels={edge: instance_counts[edge] for edge in graph.edges}, font_size=7, ax=axis)
    if layers:
        half = (max(map(len, layers)) - 1) / 2
        axis.set_xlim(-1, (len(layers) - 1) * 3 + 1)
        axis.set_ylim(-half - .65, half + .65)
    provenance = saved.get("provenance") or design
    axis.set_title(f"Preserved module hierarchy: {provenance.get('family', '')} / {design.get('top', ', '.join(tops))}")
    axis.axis("off")
    figure.tight_layout()
    path = out / f"hierarchy_{number}.png"
    figure.savefig(path, dpi=140)
    plt.close(figure)
    caption = (f"Actual module-definition hierarchy for {provenance.get('family', 'source')}; {len(graph)} of {len(modules)} module definitions shown. "
               "Edges indicate instantiation and their labels count instances. Cell counts are per definition, not flattened chip totals; full connections and parameters remain in the graph JSON.")
    return path, caption


def _candidate_plot(rows: list[dict], out: Path) -> Path | None:
    if not rows:
        return None
    plt = _plotting()
    figure, axis = plt.subplots(figsize=(max(10, len(rows) * .5), 4.5))
    labels = [f"{row.get('design_id') or row.get('top')}\n{row['method']}" for row in rows]
    colors = {"no_op": "#c4cacc", "invalid": "#b77767", "changed_unique_formal_proven": "#167559", "formal_disproven": "#d39f5c", "formal_inconclusive": "#a48cab"}
    # Show separate adjacent counts because diagnostic categories can overlap.
    keys = list(colors)
    for j, key in enumerate(keys):
        labeled = False
        for i, row in enumerate(rows):
            value = row.get(key)
            if _finite(value):
                axis.bar(i + (j - 2) * .15, value, width=.14, color=colors[key], label=key.replace("_", " ") if not labeled else None)
                labeled = True
    axis.set_xticks(range(len(rows)), labels, rotation=50, ha="right", fontsize=7)
    axis.set(ylabel="Recorded proposal count", title="Raw outcomes remain visible, including no-ops and failed proofs")
    axis.legend(fontsize=7, ncols=2)
    axis.grid(axis="y", alpha=.2)
    figure.tight_layout()
    path = out / "candidate_outcomes.png"
    figure.savefig(path, dpi=140)
    plt.close(figure)
    return path


def _evidence(corpus: dict, training: dict, candidates: dict, rows: list[dict], status: str) -> dict:
    trained = [row for row in rows if row["method"] == "trained"]
    def measured_sum(key):
        values = [row.get(key) for row in trained]
        return sum(values) if values and all(_finite(value) for value in values) else None
    changed_proven, raw = measured_sum("changed_unique_formal_proven"), measured_sum("raw_proposals")
    return {
        "observation": (f"The saved corpus contains {corpus['source_families']} source families and {corpus['extracted_view_count']} extracted RTL graph views. "
                        f"The trained proposal method records {_num(changed_proven)} changed, per-target-unique, formally proven local proposals among {_num(raw)} raw proposals. These counts are not a globally deduplicated architecture-discovery total." if trained else
                        f"The saved corpus contains {corpus['source_families']} source families and {corpus['extracted_view_count']} extracted RTL graph views. Candidate evaluation is not yet available."),
        "interpretation": "Real-1 establishes a traceable data-to-model-to-engineering-tool pipeline. Self-supervised recovery tests whether graph context is useful; equivalence checks whether a generated local change preserves the specified function. Neither result alone demonstrates a new processor architecture.",
        "learning_scope": "These records describe one training run. Held-out architecture families are the generalization units; the corpus has one parent design per family. Many overlapping regions from one design increase training observations without increasing the number of independent architectures or seed replications.",
        "measurement_scope": "Mapped area and timing, when supplied, are conditional engineering estimates under the recorded technology and constraints. They are not manufactured-chip measurements or end-to-end workload runtimes.",
        "limitations": "The corpus is a manageable selected subset. The stored graphs retain exact constants, bit ordering and cell parameters, while the current neural features omit those exact values; local graph recovery does not establish learned functional semantics. Local circuit editing is narrower than generating a complete processor; formal proof covers the specified model and assumptions. Missing EDA outcomes and inconclusive proofs are not successes.",
        "completion_scope": f"The experiment index reports status '{status}'. Individual missing or incomplete stages remain explicit below.",
    }


def build_real_report(run_dir: str | Path) -> dict:
    root = Path(run_dir).resolve()
    index_path = root / "real1_index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Real-1 index not found: {index_path}")
    index = _read(index_path)
    stages = {name: _stage(index.get(name), root) for name in ("sources", "extraction", "training", "candidates")}
    sources, extraction, training, candidates = (stages[name] for name in stages)
    if not candidates:
        candidates = _stage(root / "candidates/summary.json", root)
    stages["candidates"] = candidates
    simulation = _stage(index.get("simulation"), root) or _stage(root / "simulation/summary.json", root)
    timing = _stage(index.get("timing"), root) or _stage(root / "timing/summary.json", root) or candidate_timing(candidates)
    independent_validation = _stage(index.get("independent_validation"), root)
    for name, value in (("simulation", simulation), ("timing", timing)):
        if value:
            stages[name] = value
    views_value = extraction.get("views_path", extraction.get("records_path", extraction.get("views")))
    views = _records(views_value, root)
    corpus = corpus_summary(sources, extraction, views)
    source_data, learning, outcomes = source_rows(sources), learning_rows(training), candidate_rows(candidates)
    measurements = measurement_rows(candidates)
    simulations, timings = simulation_rows(simulation), timing_rows(timing)
    costs = cost_rows(extraction, training, candidates, simulation)
    verified_edits = verified_edit_rows(candidates, root)
    candidate_comparison = candidate_assessment(candidates, measurements, timings)
    missing_stages = [name for name, value in stages.items() if not value]
    incomplete_stages = [name for name, value in stages.items() if value.get("status") in ("partial", "failed", "timeout", "running", "interrupted")]
    status = "partial" if missing_stages or incomplete_stages else index.get("status", "partial")
    mask_audit = control_mask_audit(training)
    learning_comparison = learning_comparisons(training)
    evidence = _evidence(corpus, training, candidates, outcomes, status)
    physical = index.get("physical_measurements")
    physical_records = _records(physical, root)
    summary = {"protocol": PROTOCOL, "status": status, "experiment_index_status": index.get("status"),
               "missing_stages": missing_stages, "incomplete_stages": incomplete_stages, "source_index": str(index_path),
               "source_index_sha256": hashlib.sha256(index_path.read_bytes()).hexdigest(),
               "environment": index.get("environment", {}), "config": index.get("config", {}),
               "corpus": corpus, "sources": source_data, "learning_metrics": learning,
               "control_mask_audit": mask_audit,
               "learning_comparisons": learning_comparison,
               "candidate_outcomes": outcomes, "candidate_experiment": candidates, "eda_measurements": measurements,
               "verified_edits": verified_edits, "candidate_assessment": candidate_comparison,
               "simulation": simulation, "simulation_checks": simulations, "timing": timing, "static_timing_measurements": timings,
               "independent_validation": independent_validation,
               "training_summary": training, "costs": index.get("costs", candidates.get("cost", {})),
               "cost_measurements": costs,
               "evidence": evidence, "evidence_boundaries": list(EVIDENCE_BOUNDARIES),
               "physical_measurements": {"reported_record_count": len(physical_records), "records": physical_records,
                   "interpretation": "No fabricated-silicon measurements were supplied." if not physical_records else "Separate supplied physical measurement records; inspect their measurement provenance."},
               "stage_status": {name: value.get("status", "available" if value else "missing") for name, value in stages.items()}}
    assets = root / "report_assets"
    assets.mkdir(parents=True, exist_ok=True)
    figures = []
    for path, caption in ((_training_plot(training, root, assets), "Training history is read from saved checkpoints; the report performs no gradient updates."),
                          (_controls_plot(learning, assets) if mask_audit["passed"] is True else None,
                           "Held-out controls use identical saved deterministic masks. Known-cell accuracy excludes unknown types; the table retains unknown-target counts."),
                          (_candidate_plot(outcomes, assets), "Counts are separate diagnostics and can overlap; no-ops and repeated proposals do not constitute changed unique discoveries.")):
        if path:
            figures.append((path, caption))
    seen_families = set()
    hierarchy_families = set()
    hierarchy_designs = sorted(extraction.get("designs", []), key=lambda design: (
        str(design.get("family", "")), -design.get("counts", {}).get("hierarchical_instances", 0),
        -design.get("counts", {}).get("module_definitions", 0)))
    for design in hierarchy_designs:
        family = design.get("family", (design.get("provenance") or {}).get("family"))
        if family in hierarchy_families:
            continue
        figure = _hierarchy_plot(design, root, assets, len(hierarchy_families))
        if figure:
            figures.append(figure)
            hierarchy_families.add(family)
        if len(hierarchy_families) == 4:
            break
    for view in sorted(views, key=lambda value: (len(value.get("nodes", [])), value.get("view_id", ""))):
        family = (view.get("provenance") or {}).get("family")
        if family in seen_families or len(view.get("nodes", [])) < 3:
            continue
        image = _view_plot(view, assets, len(seen_families))
        if image:
            figures.append(image)
            seen_families.add(family)
        if len(seen_families) == 4:
            break
    source_headers = ["Family", "Parent design", "Top", "Pinned commit", "License", "Authenticity", "Augmented"]
    source_table = [[row[key] if row[key] is not None else "—" for key in
                     ("family", "parent_design", "top", "commit", "license", "authenticity", "augmentation")] for row in source_data]
    corpus_headers = ["Family", "Graph views", "Modules represented", "Node appearances", "Splits", "Seen in train", "Unseen in train", "Overlap not audited"]
    corpus_table = [[row["family"], row["views"], row["module_count"], row["nodes_in_views"], ", ".join(row["splits"]),
                     row["overlap_to_train"], row["unseen_in_training"], row["overlap_not_audited"]] for row in corpus["per_family"]]
    split_audit = extraction.get("leakage_audit", training.get("split_audit", {}))
    split_statement = (f"Parent/source split audit passed: {split_audit.get('passed', 'unavailable')}. "
                       "Exact local motifs can occur in different authentic families. Their overlap is reported separately from parent/source leakage; training views are not compared to themselves.")
    learning_headers = ["Scope", "Group", "Control", "Known targets", "Unknown targets", "Known-cell accuracy", "Overall cell accuracy", "Node cross-entropy", "Source top-1", "Edge AP"]
    learning_table = [[row["scope"], row["group"], row["control"], _num(row["known_node_targets"]), _num(row["unknown_node_targets"]),
                       _num(row["known_node_accuracy"]), _num(row["overall_node_accuracy"]), _num(row["known_node_cross_entropy"]), _num(row["edge_source_top1_accuracy"]), _num(row["edge_average_precision"])] for row in learning]
    outcome_headers = ["Target", "Method", "Raw", "No-op", "Changed", "Duplicate", "Invalid", "Proven", "Disproven", "Inconclusive", "Changed unique proven"]
    outcome_table = [[row["design_id"] or row["top"], row["method"], *[_num(row[key]) for key in
                      ("raw_proposals", "no_op", "changed", "duplicate", "invalid", "formal_proven", "formal_disproven", "formal_inconclusive", "changed_unique_formal_proven")]] for row in outcomes]
    measurement_headers = ["Target", "Method", "Proposal", "Cells", "Mapped area (library units)", "Critical path (ns)", "Power (W)", "Workload latency (cycles)"]
    measurement_table = [[row["design_id"] or row["top"], row["method"], _num(row["proposal"]),
                          *[_num(row[key]) for key in ("cell_count", "cell_area_library_units", "critical_path_ns", "power_watts", "workload_latency_cycles")]]
                         for row in measurements if row["method"] == "baseline" or (row["changed"] is True and row["duplicate"] is not True)]
    simulation_headers = ["Circuit", "Bench", "Expected checks", "Reported checks", "Passed checks", "Failed checks", "Bench passed"]
    simulation_table = [[row["suite"], row["top"], *[_num(row[key]) for key in
                         ("expected_tests", "reported_tests", "passed_checks", "failed_checks")], row["passed"]] for row in simulations]
    timing_headers = ["Target", "Method", "Proposal", "Measurement status", "Critical path (ns)"]
    timing_table = [[row["design_id"] or row["top"], row["method"], _num(row["proposal"]), row["measurement_status"], _num(row["critical_path_ns"])]
                    for row in timings if row["method"] == "baseline" or (row["changed"] is not False and row["duplicate"] is not True)]
    cost_headers = ["Stage", "Measurement", "Value", "Unit"]
    cost_table = [[row["stage"], row["measurement"], _num(row["value"]), row["unit"]] for row in costs]
    edit_headers = ["Target", "Method", "Proposal", "Cell", "Original", "Replacement", "A / B / Y widths", "Interpretation"]
    edit_table = [[row["design_id"], row["method"], row["proposal"], row["cell"], row["original_type"], row["replacement_type"],
                   " / ".join(_num(row[key]) for key in ("A_WIDTH", "B_WIDTH", "Y_WIDTH")), row["interpretation"]] for row in verified_edits]
    candidate_totals = (f"Recorded raw proposals: {_num(candidate_comparison['raw_proposals'])}; distinct (target, circuit-digest) pairs across methods: "
                        f"{_num(candidate_comparison['distinct_target_circuit_pairs'])}; verified changed pairs: {_num(candidate_comparison['verified_changed_target_circuit_pairs'])}.")
    h = ["<header><p class='eyebrow'>MONOLITH REAL-1 · LOCAL RESEARCH ARTIFACT</p><h1>Learning from real hardware, checking generated circuits independently</h1>",
         f"<p>Status: <strong>{html.escape(status)}</strong></p></header>",
         f"<section><h2>What the saved evidence establishes</h2><p>{html.escape(evidence['observation'])}</p><p>{html.escape(evidence['interpretation'])}</p></section>",
         "<section><h2>Authentic source corpus and its limits</h2>", _table(source_headers, source_table),
         f"<p>{html.escape(corpus['count_scope'])}</p>", _table(corpus_headers, corpus_table),
         f"<p>{html.escape(split_statement)}</p>",
         _details("Extraction and split-audit provenance", extraction), "</section>",
         "<section><h2>Self-supervised graph learning</h2>",
         _table(["Model setting", "Recorded value"], [[key.replace('_', ' '), _num(training.get(key)) if _finite(training.get(key)) else training.get(key, "—")]
                   for key in ("parameter_count", "epochs", "gradient_updates", "training_total_seconds", "device", "dtype", "training_view_count")]),
         _table(learning_headers, learning_table), f"<p>{html.escape(evidence['learning_scope'])}</p>",
         *[f"<p>{html.escape(observation)}</p>" for observation in learning_comparison["observations"]],
         f"<p>{html.escape(learning_comparison['interpretation'])}</p>",
         _details("Control-mask comparability check", mask_audit),
         _details("Training, masks, source families, and label eligibility", training), "</section>",
         "<section><h2>Generated local edits and independent checks</h2>", _table(outcome_headers, outcome_table),
         f"<p>{html.escape(candidate_totals)}</p>",
         "<p>A verified local edit requires a changed, unique candidate, successful functional proof and completed requested engineering checks. Uniqueness counts are per target and method; the same circuit can occur across methods. No-op recovery, proof failure, timeout, or an unknown result does not establish discovery.</p>",
         "<h3>Independent synthesis estimates</h3>", _table(measurement_headers, measurement_table),
         "<p>This table includes source baselines and changed, nonduplicate formal-passing proposals. Missing measurements appear as —. All recorded synthesis comparisons, including no-ops, are retained in eda_measurements.csv. Critical path delay is not workload runtime.</p>",
         *[f"<p>{html.escape(observation)}</p>" for observation in candidate_comparison["observations"]],
         "<h3>What the verified edits actually changed</h3>", _table(edit_headers, edit_table),
         _details("Saved candidate identities and exact pin bindings", verified_edits)]
    for target in candidates.get("targets", []):
        h.append(f"<h3>{html.escape(str(target.get('design_id', target.get('top', 'Target'))))}</h3>")
        h.append(_details("Authentic parent context, derived circuit boundaries, and proof scope", {key: target.get(key) for key in ("family", "top", "scope", "derivation")}))
        h.append(_details("Source roundtrip, negative control, simulation, and synthesis baseline", target.get("baseline", {})))
        for method, item in target.get("methods", {}).items():
            if item.get("synthesis_comparisons"):
                h.append(_details(f"{method}: synthesis comparisons with the same technology and constraints", item["synthesis_comparisons"]))
    h.extend(["</section><section><h2>Finite workload correctness checks</h2>", _table(simulation_headers, simulation_table),
              f"<p>Distinct known-answer vectors: {_num(simulation.get('unique_known_answer_vectors'))}. Generated negative control detected: {html.escape(str(simulation.get('negative_control_detected', '—')))}.</p>",
              "<p>Counts across interfaces can reuse the same vectors. These are explicit expected-output checks on the source circuit and a deliberately incorrect control; they do not establish generated-candidate workload speed or universal functional correctness.</p>",
              _details("Authentic testbench provenance, result counters, and tool logs", simulation),
              _details("Additional independent RTL extraction controls", independent_validation),
              "</section><section><h2>Constrained static timing</h2>", _table(timing_headers, timing_table),
              "<p>Only OpenSTA records marked measured supply a numeric delay. Values describe constrained input-to-output path delay for the mapped circuit under the saved Liberty library, input slew, output load and wire-load assumptions. They do not include extracted routed parasitics or application execution time.</p>",
              _details("Timing tool, library, constraints, and logs", {**timing, "measurement_records": timing.get("records", [])}),
              "</section><section><h2>Figures from the saved records</h2>", *[_image(path, caption) for path, caption in figures], "</section>",
              "<section><h2>Measurement boundaries</h2><ul>", *[f"<li>{html.escape(text)}</li>" for text in EVIDENCE_BOUNDARIES], "</ul>",
              f"<p>{html.escape(summary['physical_measurements']['interpretation'])}</p>",
              "<h3>Recorded execution cost</h3>", _table(cost_headers, cost_table),
              "<p>Offline source processing and training remain separate from candidate checks. Recorded tool processes include saved cached work; new-process counts describe only the current invocation. Diagnostic and preflight runs retain their own journals and are not silently added into a main-run total.</p>",
              _details("Execution costs and cached work", summary["costs"]), _details("Toolchain and execution environment", summary["environment"]),
              "</section><section><h2>Interpretation and next evidence needed</h2>",
              f"<p>{html.escape(evidence['limitations'])}</p><p>{html.escape(evidence['measurement_scope'])}</p>",
              "<p>Full place-and-route, calibrated power estimation, and workload-level execution measurements require separate recorded jobs. Their absence does not turn cell count or logic depth into a physical or application-performance measurement.</p>",
              "</section><section><h2>Reproduce and inspect</h2><p>This report reads real1_index.json and the linked stage artifacts. It does not run the neural model or EDA tools. The accompanying summary.json and CSV tables retain machine-readable values. Figures are embedded; no server, CDN, or JavaScript is required.</p>",
              _table(["Stage", "Recorded status"], [[name, value] for name, value in summary["stage_status"].items()]), "</section>"])
    if missing_stages or incomplete_stages:
        h.insert(1, "<p class='missing'>This is a partial report: one or more experiment stages are missing or incomplete. Missing values are not zeros.</p>")
    assessments = [(name, label) for name, label in (
        ("research-assessment.md", "Research assessment and next experiment"),
        ("learning-assessment.md", "Detailed learning assessment"),
        ("learning-driver-contexts.json", "Frozen-mask post-hoc driver audit")) if (root / name).is_file()]
    if assessments:
        h.insert(1, "<p>Additional analysis: " + " · ".join(
            f'<a href="{name}">{label}</a>' for name, label in assessments) + "</p>")
    document = "<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>Monolith Real-1 research evidence</title><style>" + CSS + "</style></head><body><main>" + ''.join(h) + "</main></body></html>"
    (root / "report.html").write_text(document)
    md = ["# Monolith Real-1 research summary", "", f"Status: **{status}**.", "", evidence["observation"], "", evidence["interpretation"], "",
          "## Authentic sources", "", *_markdown_table(source_headers, source_table), corpus["count_scope"], "", *_markdown_table(corpus_headers, corpus_table),
          split_statement, "",
          "## Learning controls", "", *_markdown_table(learning_headers, learning_table), evidence["learning_scope"], "",
          *learning_comparison["observations"], "", learning_comparison["interpretation"], "",
          "## Generated candidates", "", *_markdown_table(outcome_headers, outcome_table),
          candidate_totals, "", *candidate_comparison["observations"], "",
          "No-ops and duplicates are not new discoveries; inconclusive proofs are not passes.", "",
          "## What the verified edits changed", "", *_markdown_table(edit_headers, edit_table),
          "## Independent synthesis estimates", "", *_markdown_table(measurement_headers, measurement_table),
          "Baselines and changed, nonduplicate formal-passing proposals only. Critical path delay is not workload runtime. Missing measurements are —.", "",
          "## Finite workload correctness checks", "", *_markdown_table(simulation_headers, simulation_table),
          f"Distinct known-answer vectors: {_num(simulation.get('unique_known_answer_vectors'))}; negative control detected: {simulation.get('negative_control_detected', '—')}. Checks may reuse vectors across interfaces; no runtime measurement is inferred.", "",
          "## Constrained static timing", "", *_markdown_table(timing_headers, timing_table),
          "Recorded input-to-output path delay under explicit pre-layout constraints; not workload runtime or routed silicon timing.", "",
          "## Recorded execution cost", "", *_markdown_table(cost_headers, cost_table),
          "Offline preparation/training and candidate checks are separate. Recorded counts include cached work; new counts cover the current invocation. Separate preflight/diagnostic journals are outside these stage counts.", "",
          "## What was measured", "", *[f"- {text}" for text in EVIDENCE_BOUNDARIES], "", summary["physical_measurements"]["interpretation"], "",
          "## Limitations", "", evidence["limitations"], "", evidence["measurement_scope"], "",
          "[Full offline report](report.html) · [Machine-readable summary](summary.json) · [Experiment index](real1_index.json)", ""]
    for path, caption in figures:
        md.extend([f"![{caption}]({path.relative_to(root)})", ""])
    if assessments:
        md[4:4] = [" · ".join(f"[{label}]({name})" for name, label in assessments), ""]
    (root / "summary.md").write_text("\n".join(md))
    summary["artifacts"] = {"html": str(root / "report.html"), "markdown": str(root / "summary.md"),
                            "json": str(root / "summary.json"), "figures": [str(path) for path, _ in figures]}
    _csv(root / "sources.csv", source_data)
    _csv(root / "learning_metrics.csv", learning)
    _csv(root / "candidate_outcomes.csv", outcomes)
    _csv(root / "eda_measurements.csv", measurements)
    _csv(root / "simulation_checks.csv", simulations)
    _csv(root / "static_timing_measurements.csv", timings)
    _csv(root / "cost_measurements.csv", costs)
    _csv(root / "verified_edits.csv", verified_edits)
    _write_json(root / "summary.json", summary)
    return summary


CSS = """
*{box-sizing:border-box}body{margin:0;background:#f7f7f3;color:#203138;font:16px/1.6 system-ui,-apple-system,sans-serif}main{max-width:1400px;margin:auto;padding:40px 5vw 70px}header{border-bottom:2px solid #2c4a4d;padding-bottom:22px}h1{font-size:clamp(30px,4vw,46px);line-height:1.15;letter-spacing:-.03em;max-width:1000px}h2{font-size:26px;line-height:1.25}h3{font-size:19px}p{max-width:100ch}.eyebrow{font-size:12px;letter-spacing:.13em;color:#536d70}section{margin:36px 0}.table-wrap{overflow-x:auto;margin:18px 0}table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}th{text-align:left;background:#e6eeec;vertical-align:bottom}th,td{padding:8px 10px;border-bottom:1px solid #d5dedd;vertical-align:top}tr:nth-child(even){background:#fff8}details{margin:15px 0;padding:12px;border:1px solid #d4dcdb;background:#fff}summary{cursor:pointer;font-weight:600}pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:440px;overflow:auto;font:12px/1.5 ui-monospace,monospace}figure{margin:22px 0;padding:12px;background:#fff;border:1px solid #d7dfde}figure img{width:100%;height:auto}figcaption{font-size:13px;color:#50656a;padding:8px}.missing{border-left:3px solid #b3783b;padding:12px;background:#fbf3e7}a{color:#126a57}@media print{main{padding:0}figure,details{break-inside:avoid}.table-wrap{overflow:visible}}
"""
