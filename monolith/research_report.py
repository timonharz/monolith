"""Self-contained offline research report generated only from saved experiments."""
from __future__ import annotations

import base64
from collections import defaultdict
import csv
import html
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .reporting import _plotting, metric_point, quality_curve, write_json
from .research_statistics import METHODS, aggregate_searches, finite, flatten_searches, stable_digest, workload_key

LABELS = {"random": "Random", "evolutionary": "Evolutionary", "untrained": "Untrained decoder",
          "monolith_unguided": "Trained, unguided", "monolith": "Full Monolith"}
COLORS = {"random": "#697786", "evolutionary": "#c57a36", "untrained": "#a15f8c",
          "monolith_unguided": "#3675a0", "monolith": "#167559"}
MEMORY_SCOPE = ("RSS is the whole Python process lifetime peak, not an isolated model or GPU peak. "
                "Later sequential seeds may inherit an earlier run's peak. MPS allocation is a current "
                "snapshot, not peak GPU or total unified-memory use. GiB uses 2^30 bytes; configured "
                "memory targets are not measurements.")


def _read(path: Path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def _path(value: str | Path, root: Path) -> Path:
    path = Path(value)
    if path.is_absolute() or path.exists():
        return path
    return root / path


def _num(value, digits=2) -> str:
    return f"{value:,.{digits}f}" if finite(value) else "—"


def _memory_records(index: dict) -> list[dict]:
    records = []
    for run in index.get('runs', []):
        training = run.get('training_summary') or {}
        memory = training.get('memory') or {}
        rss = memory.get('process_lifetime_peak_rss_bytes')
        mps = memory.get('mps_current_allocated_bytes')
        records.append({'mode': run.get('mode', 'regenerated'), 'seed': run['seed'],
                        'device': training.get('device'), 'recorded_memory': memory,
                        'process_lifetime_peak_rss_gib': rss / (2 ** 30) if finite(rss) else None,
                        'mps_current_allocated_gib': mps / (2 ** 30) if finite(mps) else None})
    return records


def _csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value
                         for key, value in row.items()} for row in rows)


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    return '<div class="table-wrap"><table><thead><tr>' + ''.join(f'<th>{html.escape(str(h))}</th>' for h in headers) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join(f'<td>{html.escape(str(v))}</td>' for v in row) + '</tr>' for row in rows) + '</tbody></table></div>'


def _image(path: Path, caption: str) -> str:
    if not path.is_file():
        return f'<p class="missing">Not available: {html.escape(caption)}</p>'
    mime = "image/svg+xml" if path.suffix == ".svg" else "image/png"
    data = base64.b64encode(path.read_bytes()).decode()
    return f'<figure><img loading="lazy" src="data:{mime};base64,{data}" alt="{html.escape(caption)}"><figcaption>{html.escape(caption)}</figcaption></figure>'


def _search_records(row: dict, root: Path) -> list[dict]:
    source = row["summary"].get("artifacts", {}).get("evaluated_candidates")
    if not source:
        return []
    path = _path(source, root)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def _curve_data(rows: list[dict], root: Path) -> list[dict]:
    """Recompute shared-reference hypervolume, avoiding incomparable local references."""
    groups = defaultdict(list)
    for row in rows:
        groups[(row["mode"], row["workload_key"])].append(row)
    output = []
    for (mode, workload), group in groups.items():
        records = [_search_records(row, root) for row in group]
        points = [p for record_set in records for r in record_set if (p := metric_point(r)) is not None]
        reference = tuple(max(1., max((p[i] for p in points), default=1.) * 1.1) for i in range(3))
        for row, record_set in zip(group, records):
            if record_set:
                curve = quality_curve(record_set, reference, "latency")
            else:
                # Only objective curves are recoverable without candidate records.
                curve = [{**point, "normalized_hypervolume": None} for point in row["summary"].get("quality_curve", [])]
            offline = row["summary"].get("offline_cost", {}).get("dataset_evaluator_calls", 0) or 0
            for point in curve:
                output.append({"mode": mode, "workload": workload, "method": row["method"], "seed": row["seed"],
                               **point, "total_evaluation_cost_single_task": point["evaluator_calls"] +
                               (offline if row["method"] in ("monolith", "monolith_unguided", "untrained") else 0),
                               "common_hypervolume_reference": reference})
    return output


def _plot_curves(curves: list[dict], output: Path) -> list[dict]:
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    plt = _plotting()

    def plot_curve(axis, x, values, **kwargs):
        available = [finite(value) for value in values]
        isolated = [i for i, present in enumerate(available) if present
                    and (i == 0 or not available[i - 1])
                    and (i == len(available) - 1 or not available[i + 1])]
        axis.plot(x, values, marker='o' if isolated else None,
                  markevery=isolated, markersize=4, **kwargs)

    workload_groups = sorted({(r["mode"], r["workload"]) for r in curves})
    assets = []
    for mode, workload in workload_groups:
        group = [r for r in curves if r["mode"] == mode and r["workload"] == workload]
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for method in METHODS:
            selected = [r for r in group if r["method"] == method]
            calls = sorted({r["evaluator_calls"] for r in selected})
            means, lows, highs, hyper, costs = [], [], [], [], []
            for call in calls:
                current = [r for r in selected if r["evaluator_calls"] == call]
                values = [r["best_feasible_objective"] for r in current if finite(r["best_feasible_objective"])]
                means.append(np.mean(values) if values else np.nan)
                lows.append(min(values) if values else np.nan)
                highs.append(max(values) if values else np.nan)
                hv = [r["normalized_hypervolume"] for r in current if finite(r["normalized_hypervolume"])]
                hyper.append(np.mean(hv) if hv else np.nan)
                costs.append(np.mean([r["total_evaluation_cost_single_task"] for r in current]))
            if calls:
                kw = dict(color=COLORS[method], label=LABELS[method])
                plot_curve(axes[0], calls, means, **kw)
                axes[0].fill_between(calls, lows, highs, color=COLORS[method], alpha=.07)
                plot_curve(axes[1], calls, hyper, **kw)
                plot_curve(axes[2], costs, means, **kw)
        for i, axis in enumerate(axes):
            axis.grid(alpha=.2)
            axis.set_xlabel("Total evaluations, one task" if i == 2 else "Online evaluator calls")
            axis.set_ylabel("Normalized Pareto hypervolume" if i == 1 else "Mean best latency (cycles)")
            if i != 1 and any(line.get_ydata().size and np.any(np.asarray(line.get_ydata()) > 0) for line in axis.lines):
                axis.set_yscale("log")
            if i == 2:
                maximum_cost = max((r['total_evaluation_cost_single_task'] for r in group), default=0)
                if maximum_cost > 1000:
                    axis.set_xscale("symlog", linthresh=200)
                else:
                    axis.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
                axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:,.0f}'))
                axis.set_xlim(left=0)
        axes[0].legend(fontsize=7)
        fig.suptitle(f"{mode}: {workload}")
        fig.tight_layout()
        path = output / f"curves_{mode}_{workload}.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        assets.append({"path": str(path), "caption": f"{mode}, {workload}: mean across available feasible seeds; pale range is observed min–max, not a confidence interval. The available-feasible seed set can grow with calls, so its conditional mean need not decrease monotonically even though each seed's best-so-far latency does. Isolated feasible observations are marked. Standalone per-arm total cost charges the corpus to trained and untrained neural controls because they share data-fitted preprocessing; the actual pipeline counts that shared corpus only once."})
    return assets


def _plot_training(index: dict, output: Path) -> str | None:
    plt = _plotting()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    plotted = False
    for run in index.get("runs", []):
        if not run.get("run_dir"):
            continue
        history = _read(Path(run["run_dir"]) / "training" / "history.json", [])
        if not history:
            continue
        label = f"{run.get('mode', 'regenerated')} seed {run['seed']}"
        for axis, key in zip(axes, ("train", "validation")):
            rows = [r for r in history if r.get(key)]
            if rows:
                axis.plot([r["epoch"] for r in rows], [r[key]["loss"] for r in rows], label=label)
                plotted = True
            axis.set(xlabel="Epoch", ylabel=f"{key.title()} loss")
            axis.grid(alpha=.2)
    if not plotted:
        plt.close(fig)
        return None
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    path = output / "training_curves.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return str(path)


def _costs(index: dict, rows: list[dict], inspection: dict | None, sensitivity: dict | None) -> dict:
    seen, offline, training_seconds, datasets = set(), 0, 0., []
    for run in index.get("runs", []):
        data = run.get("dataset_summary") or {}
        train = run.get("training_summary") or {}
        identity = data.get("source_dataset_path") or data.get("dataset_path") or f"{run.get('run_dir')}/data/dataset.jsonl"
        if identity not in seen:
            seen.add(identity)
            count = data.get("evaluator_calls", 0)
            offline += count
            datasets.append({"seed": run["seed"], "mode": run.get("mode"), "offline_evaluator_calls": count,
                             "dataset_identity": identity,
                             "future_200_call_tasks_for_at_most_10pct_offline_overhead": math.ceil(count / 20),
                             "amortized_charged_evaluations_per_200_call_task": {str(tasks): 200 + count / tasks for tasks in (1, 10, 100, 1000)}})
        duration = train.get("training_total_seconds")
        if not finite(duration):
            duration = train.get("elapsed_seconds")
        training_seconds += duration if finite(duration) else 0
    online = sum(r["counts"].get("evaluator_calls", 0) for r in rows)
    extended_online = sum(s.get("counts", {}).get("evaluator_calls", 0) for run in index.get("runs", [])
                          for s in run.get("extended_search_summaries", []))
    family_online = sum(s.get("counts", {}).get("evaluator_calls", 0) for run in index.get("runs", [])
                        if run.get("mode") == "family_holdout" for s in run.get("search_summaries", []))
    total_cost_searches = index.get("total_cost", {}).get("runs", []) if isinstance(index.get("total_cost"), dict) else []
    matched_cost_online = sum(s.get("counts", {}).get("evaluator_calls", 0) for s in total_cost_searches)
    def search_time(summaries):
        result = 0.
        for summary in summaries:
            for key in ('search_seconds', 'elapsed_seconds', 'wall_time_seconds'):
                duration = summary.get(key)
                if finite(duration):
                    result += duration
                    break
        return result
    search_seconds = search_time(row['summary'] for row in rows)
    extended_seconds = search_time(s for run in index.get('runs', []) for s in run.get('extended_search_summaries', []))
    family_seconds = search_time(s for run in index.get('runs', []) if run.get('mode') == 'family_holdout' for s in run.get('search_summaries', []))
    matched_seconds = search_time(total_cost_searches)
    def diagnostic(summary):
        if not summary:
            return 0
        cost = summary.get("cost", {})
        return cost.get("diagnostic_evaluator_calls", cost.get("evaluator_calls",
                    summary.get("diagnostic_evaluator_calls", summary.get("additional_evaluator_calls", summary.get("baseline_evaluator_calls", 0)))))
    return {"offline_dataset_evaluator_calls": offline, "primary_online_evaluator_calls": online,
            "larger_workload_online_evaluator_calls": extended_online,
            "family_holdout_online_evaluator_calls": family_online,
            "budget_matched_conventional_evaluator_calls": matched_cost_online,
            "training_seconds": training_seconds, "primary_search_seconds": search_seconds,
            "larger_workload_search_seconds": extended_seconds, "family_holdout_search_seconds": family_seconds,
            "budget_matched_conventional_search_seconds": matched_seconds,
            "all_search_seconds": search_seconds + extended_seconds + family_seconds + matched_seconds,
            "inspection_diagnostic_calls": diagnostic(inspection), "sensitivity_diagnostic_calls": diagnostic(sensitivity),
            "dataset_costs": datasets,
            "amortization_note": "200 + offline_calls / future_tasks is accounting, not a measured break-even or speedup. Standalone neural-arm curves charge the shared corpus to untrained controls too: zero gradient is not data-free preprocessing. The actual pipeline ledger counts a shared corpus once. Equal-online budgets do not establish total computational efficiency. Search time excludes training; evaluator-call counts do not price neural inference or mapping complexity.",
            "total_cost_experiment": index.get("total_cost", index.get("total_cost_experiment"))}


def classify_promising_discoveries(inspection: dict | None, sensitivity: dict | None, root: Path) -> dict:
    """Join selected cases to the exact sensitivity candidate, without evaluation.

    Matching only seed/workload can incorrectly confer robustness on an older or
    different graph. Reproduce the sensitivity input digest from the original
    source record (not the renumbered visualization), including resource limits,
    evaluator version and graph attributes/metadata, and require its recorded
    scenario rows. A positive label is conditional on tested assumptions only.
    """
    from .graph import Architecture
    from .workload import ResourceBudget, Workload

    sensitivity = sensitivity or {}
    source = sensitivity.get('artifacts', {}).get('evaluations')
    evaluations = _read(_path(source, root), []) if source else sensitivity.get('evaluations', [])
    cases = []
    for case in (inspection or {}).get('cases', []):
        mode, seed = case.get('mode', 'regenerated'), case.get('seed')
        workload = case.get('workload', {})
        key = workload_key(workload)
        source_record = case.get('source_record') or {}
        graph_dict = source_record.get('architecture')
        version = sensitivity.get('evaluator_version')
        digest = None
        if graph_dict and version:
            graph = Architecture.from_dict(graph_dict)
            budget = ResourceBudget.from_dict(source_record.get('budget', case.get('budget', {})))
            digest = stable_digest({'architecture': graph.to_dict(), 'workload': Workload.from_dict(workload).to_dict(),
                                    'budget': budget.to_dict(), 'evaluator_version': version})
        matching_rows = [row for row in evaluations if row.get('mode', 'regenerated') == mode
                         and row.get('seed') == seed and row.get('method') == 'monolith'
                         and workload_key(row.get('workload', {})) == key
                         and digest is not None and row.get('candidate_digest') == digest]
        comparisons = [item for item in sensitivity.get('comparisons', [])
                       if item.get('mode', 'regenerated') == mode and item.get('seed') == seed
                       and workload_key(item.get('workload', {})) == key]
        comparison = comparisons[0] if len(comparisons) == 1 else None
        small = [scenario for scenario in (comparison or {}).get('scenarios', [])
                 if 0 < scenario.get('maximum_parameter_change', 0) <= .100000001]
        recorded_names = {row.get('scenario') for row in matching_rows}
        case_evaluator = source_record.get('evaluator_version', case.get('evaluation', {}).get('details', {}).get('evaluator_version'))
        baseline_latency = (comparison or {}).get('baseline_latency', {}).get('monolith')
        source_latency = case.get('evaluation', {}).get('latency')
        metric_matches = bool(finite(baseline_latency) and finite(source_latency) and
                              math.isclose(baseline_latency, source_latency, rel_tol=1e-10, abs_tol=1e-9))
        matched = bool(comparison and comparison.get('complete_method_set') and small and metric_matches and
                       (not case_evaluator or case_evaluator == version) and
                       all(s['name'] in recorded_names for s in small))
        fragile = None
        if matched:
            fragile = bool(comparison.get('small_change_fragile'))
            base_values = comparison.get('baseline_latency', {})
            baseline_competitive = (all(finite(base_values.get(method)) for method in ('random', 'evolutionary', 'monolith')) and
                                    base_values['monolith'] <= min(base_values['random'], base_values['evolutionary']))
            for scenario in small:
                values = scenario.get('latency_by_method', {})
                if baseline_competitive and not all(finite(values.get(method)) for method in ('random', 'evolutionary', 'monolith')):
                    fragile = True
                elif baseline_competitive and values['monolith'] > min(values['random'], values['evolutionary']):
                    fragile = True
        evaluation = case.get('evaluation', {})
        baseline = (case.get('baseline') or {}).get('evaluation', {})
        novelty = case.get('structural_novelty', {})
        prior = case.get('promising_discovery', {})
        novel = novelty.get('new_topology', prior.get('novel_typed_topology')) is True
        valid = bool(evaluation.get('valid') and evaluation.get('executable'))
        feasible = evaluation.get('feasible') is True
        competitive = bool(finite(evaluation.get('latency')) and baseline.get('feasible') and
                           finite(baseline.get('latency')) and evaluation['latency'] <= baseline['latency'])
        prerequisites = novel and valid and feasible and competitive
        established = bool(prerequisites and not fragile) if matched else (None if prerequisites else False)
        active_novelty = case.get('routed_active_novelty', {}).get('routed_active_new_topology')
        global_case = case.get('global_baseline') or {}
        global_evaluation = global_case.get('evaluation', {})
        globally_competitive = bool(global_evaluation.get('feasible') and finite(global_evaluation.get('latency')) and
                                   finite(evaluation.get('latency')) and evaluation['latency'] <= global_evaluation['latency'])
        global_source = global_case.get('record') or {}
        global_digest = None
        if global_source.get('architecture') and version:
            global_graph = Architecture.from_dict(global_source['architecture'])
            global_budget = ResourceBudget.from_dict(global_source.get('budget', case.get('budget', {})))
            global_digest = stable_digest({'architecture': global_graph.to_dict(), 'workload': Workload.from_dict(workload).to_dict(),
                                           'budget': global_budget.to_dict(), 'evaluator_version': version})
        global_rows = {row['scenario']: row for row in evaluations if row.get('mode', 'regenerated') == mode
                       and row.get('seed') == global_case.get('seed') and row.get('method') == global_case.get('method')
                       and workload_key(row.get('workload', {})) == key and global_digest is not None
                       and row.get('candidate_digest') == global_digest}
        global_match = bool(matched and all(s['name'] in global_rows for s in small))
        own_rows = {row['scenario']:row for row in matching_rows}
        global_fragile = None
        if global_match:
            global_fragile = any(not own_rows[s['name']].get('feasible') or not global_rows[s['name']].get('feasible')
                                  or not finite(own_rows[s['name']].get('latency')) or not finite(global_rows[s['name']].get('latency'))
                                  or own_rows[s['name']]['latency'] > global_rows[s['name']]['latency'] for s in small)
        strict = False if established is False or active_novelty is False or (global_case and not globally_competitive) else None
        if established is True and active_novelty is True and globally_competitive and global_match:
            strict = not global_fragile
        cases.append({'mode': mode, 'seed': seed, 'workload': workload, 'workload_key': key,
                      'candidate_digest': digest, 'novel_typed_topology': novel,
                      'valid_for_workload': valid, 'within_resources': feasible,
                      'beats_or_matches_paired_conventional': competitive,
                      'exact_sensitivity_candidate_matched': matched,
                      'tested_small_scenarios': len(small) if matched else 0,
                      'small_change_fragile': fragile,
                      'promising_under_tested_assumptions': established,
                      'routed_active_new_topology': active_novelty,
                      'beats_or_matches_global_conventional': globally_competitive if global_case else None,
                      'exact_global_sensitivity_candidate_matched': global_match,
                      'global_small_change_fragile': global_fragile,
                      'structurally_supported_promising': strict,
                      'strict_scope': 'Requires novel routed-active topology, competitiveness against the best primary online-budget conventional baseline across seeds, and the same small-change sensitivity checks against both paired and exact global-baseline candidates; larger total-cost searches are reported separately; not proof of a new computing principle.',
                      'interpretation': ('A selected novel feasible competitive topology retains its advantage under the tested small common assumption changes; this is not robust-hardware evidence.' if established else
                                         'Sensitivity is not available for this exact graph/workload/budget; promising status is unresolved.' if established is None else
                                         'This selected topology does not satisfy every novelty, feasibility, competitiveness and small-change sensitivity criterion.')})
    return {'cases': cases, 'inspected_case_count': len(cases),
            'promising_under_tested_assumptions_count': sum(case['promising_under_tested_assumptions'] is True for case in cases),
            'structurally_supported_promising_count': sum(case['structurally_supported_promising'] is True for case in cases),
            'routed_active_novel_case_count': sum(case['routed_active_new_topology'] is True for case in cases),
            'routed_active_known_case_count': sum(case['routed_active_new_topology'] is False for case in cases),
            'unresolved_count': sum(case['promising_under_tested_assumptions'] is None for case in cases),
            'scope': 'Best-across-seed inspected cases only; not a globally deduplicated discovery count or physical robustness claim.'}


def _evidence(stats: dict, rows: list[dict], inspection: dict | None, sensitivity: dict | None,
              primary_mode: str = 'regenerated') -> dict:
    primary = [r for r in stats["paired_contrasts"] if r["mode"] == primary_mode]
    generation = [r for r in primary if r["method"] == "monolith_unguided" and r["reference"] == "untrained"]
    full = [r for r in stats["method_statistics"] if r["mode"] == primary_mode and r["method"] == "monolith"]
    positive = sum(finite(r["mean"]) and r["mean"] > 0 for r in generation)
    favorable = sum(finite(r["paired_improvement_percent_vs_strongest_conventional"]["mean"]) and r["paired_improvement_percent_vs_strongest_conventional"]["mean"] > 0 for r in full)
    novel = sum(r["new_feasible_topologies"] for r in rows if r["method"] == "monolith" and r['mode'] == primary_mode)
    return {
        "learning": (f"Trained unguided decoding has positive mean paired improvement over untrained decoding on {positive}/{len(generation)} reported workload groups. Inspect pair counts and uncertainty; failures to find feasible designs are reported separately." if generation else "Decoder-control comparisons are not yet available."),
        "generalization": "Unseen-size comparisons assess transfer within three existing operation families. Family-lineage holdout measures a generator distribution shift, not a previously unseen operator or computing principle.",
        "architectural_novelty": f"Full Monolith reports {novel} novel feasible topology occurrences across searches; this sum is not a globally deduplicated discovery count. Matched structural edits and ablations are available below." if inspection else f"Full Monolith reports {novel} novel feasible topology occurrences; structural inspection has not completed, so exact novelty alone is insufficient.",
        "practical_search_advantage": (f"Full Monolith has positive mean paired improvement over the strongest conventional baseline on {favorable}/{len(full)} reported workload groups. This is an online-budget comparison; offline and total costs remain distinct." if full else "Primary benchmark results are incomplete."),
        "unresolved_limitations": "Five independent seeds provide limited evidence; descriptive bootstrap intervals are not significance tests. This is exploratory validation: numerical primary code was frozen, while reporting and diagnostics were refined during execution. The analytical evaluator is uncalibrated, workload programs are simple, graph primitives are fixed, and MPS execution is not promised bitwise deterministic. Best-across-seed case studies are explanatory, not additional independent wins.",
        "simulator_sensitivity": "Fixed-candidate assumption variations are reported below; sensitivity stability is not physical validation." if sensitivity else "Simulator sensitivity analysis has not completed.",
        "next_experiment": "For v0.2, compare a small hierarchical decoder that reuses learned typed subgraphs with this unchanged flat decoder, using a frozen held-out compositional workload set and the same seeds, evaluator and online/total budgets. Ablate motif reuse to test whether composition improves transfer rather than merely adding parameters."
    }


def _matched_cost_rows(index: dict, rows: list[dict]) -> list[dict]:
    """Descriptive one-seed cost comparison; do not pool it with five-seed evidence."""
    experiment = index.get('total_cost') or {}
    mode = index.get('config', {}).get('dataset_mode', 'regenerated')
    reference = {row['workload_key']: row for row in rows
                 if row['seed'] == experiment.get('seed') and row['mode'] == mode and row['method'] == 'monolith'}
    output = []
    for search in experiment.get('runs', []):
        if not search.get('workload'):
            continue
        workload = workload_key(search['workload'])
        model = reference.get(workload, {})
        target, best = model.get('best_latency'), search.get('best_feasible_objective')
        curve = search.get('quality_curve') or []
        observed = max((point['evaluator_calls'] for point in curve), default=0)
        hits = [point['evaluator_calls'] for point in curve
                if finite(target) and finite(point.get('best_feasible_objective'))
                and point['best_feasible_objective'] <= target]
        first_hit = min(hits) if hits else None
        status = ('reference_unavailable' if not finite(target) else 'reached' if hits else
                  'not_reached_right_censored' if curve else 'curve_unavailable')
        seconds = next((search[key] for key in ('search_seconds', 'elapsed_seconds', 'wall_time_seconds')
                        if finite(search.get(key))), None)
        output.append({'workload': workload, 'method': search.get('method'),
                       'reference_seed': experiment.get('seed'), 'mode': mode,
                       'conventional_budget': search.get('online_evaluator_budget'),
                       'conventional_best_latency': best, 'model_online_budget': model.get('budget'),
                       'model_best_latency': target,
                       'conventional_to_model_latency_ratio': best / target
                       if finite(best) and finite(target) and target > 0 else None,
                       'search_seconds': seconds, 'first_call_reaching_model_latency': first_hit,
                       'target_observation_status': status, 'observed_through_call': observed})
    return output


def build_research_report(run_dir: str | Path) -> dict:
    root = Path(run_dir).resolve()
    index_path = root / "research_index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"Research index missing: {index_path}")
    index = _read(index_path)
    rows = flatten_searches(index)
    stats = aggregate_searches(rows)
    extended_index = dict(index, runs=[dict(run, search_summaries=run.get("extended_search_summaries", []))
                                      for run in index.get("runs", [])])
    extended_rows = flatten_searches(extended_index)
    extended_stats = aggregate_searches(extended_rows)
    inspection = _read(root / "inspection" / "summary.json")
    sensitivity = _read(root / "sensitivity" / "summary.json")
    audit_ref = index.get('evaluator_audit')
    audit = audit_ref if isinstance(audit_ref, dict) else _read(_path(audit_ref, root)) if audit_ref else _read(root / 'audit' / 'evaluator-correction.json')
    family_summaries = [(run.get('generalization') or {}).get('family') or _read(Path(run['run_dir']) / 'generalization' / 'summary.json')
                        for run in index.get('runs', []) if run.get('mode') == 'family_holdout' and run.get('run_dir')]
    family_summaries = [entry for entry in family_summaries if entry]
    curves = _curve_data(rows, root)
    extended_curves = _curve_data(extended_rows, root)
    out = root / "report_assets"
    out.mkdir(exist_ok=True)
    figures = _plot_curves(curves, out)
    extended_figures = _plot_curves(extended_curves, out)
    training_plot = _plot_training(index, out)
    costs = _costs(index, rows, inspection, sensitivity)
    costs['matched_budget_comparisons'] = _matched_cost_rows(index, rows)
    costs['hypothetical_break_even_note'] = ('For a corpus cost D, ceil(D / 20) future 200-call tasks reduce '
        'the allocated offline overhead to at most 10% of the 200 online calls per task. '
        'If a conventional method needed B > 200 calls for the same quality on every future task, '
        'the evaluator-count break-even would be D / (B - 200) tasks (round up for whole tasks). '
        'That equal-quality future-task assumption is unmeasured; this is not an empirical break-even '
        'or wall-clock efficiency claim.')
    costs['family_generalization_diagnostic_calls'] = sum(entry.get('diagnostic_evaluator_calls', 0) for entry in family_summaries)
    costs['evaluator_correction_audit'] = audit
    costs['evaluator_correction_audit_calls'] = (audit or {}).get('diagnostic_evaluator_calls', 0)
    costs['sensitivity_scenario_rescores'] = (sensitivity or {}).get('scenario_rescores', 0)
    costs['sensitivity_unknown_reserved_slots'] = len((sensitivity or {}).get('unknown_evaluation_reservations', []))
    costs['inspection_unknown_reserved_slots'] = (inspection or {}).get('cost', {}).get('unconfirmed_or_lost_evaluator_slots', 0)
    costs['all_recorded_evaluator_calls'] = sum(costs[key] for key in (
        'offline_dataset_evaluator_calls', 'primary_online_evaluator_calls', 'larger_workload_online_evaluator_calls',
        'family_holdout_online_evaluator_calls', 'budget_matched_conventional_evaluator_calls', 'inspection_diagnostic_calls',
        'sensitivity_diagnostic_calls', 'family_generalization_diagnostic_calls', 'evaluator_correction_audit_calls'))
    costs['conservative_evaluator_cost_including_unknown_slots'] = costs['all_recorded_evaluator_calls'] + costs['inspection_unknown_reserved_slots']
    costs['unknown_slots_note'] = 'Sensitivity reserved charges already include its unknown slots; inspection unknown slots are added separately only to the conservative upper accounting total. Unknown outcomes are not evidence of completed evaluations or robustness.'
    primary_mode = index.get('config', {}).get('dataset_mode', 'regenerated')
    environment = index.get('environment') or {}
    memory_records = _memory_records(index)
    evidence = _evidence(stats, rows, inspection, sensitivity, primary_mode)
    primary_training_counts = [run.get('training_summary', {}).get('split_counts', {}).get('train')
                               for run in index.get('runs', []) if run.get('mode', 'regenerated') == primary_mode]
    primary_training_counts = [count for count in primary_training_counts if finite(count)]
    family_training_counts = [run.get('training_summary', {}).get('split_counts', {}).get('train')
                              for run in index.get('runs', []) if run.get('mode') == 'family_holdout']
    family_training_counts = [count for count in family_training_counts if finite(count)]
    if family_training_counts and primary_training_counts:
        evidence['generalization'] += (
            f" Family experiments use {family_training_counts} training records, versus "
            f"{min(primary_training_counts)}–{max(primary_training_counts)} in primary runs. "
            "Training data volume and optimizer-update counts therefore differ; this is not an isolated causal estimate of the family exclusion effect.")
    promising = classify_promising_discoveries(inspection, sensitivity, root)
    if inspection:
        evidence['architectural_novelty'] += (f" Of {promising['inspected_case_count']} selected case studies, "
            f"{promising['promising_under_tested_assumptions_count']} meet all novelty, feasibility, paired competitiveness and exact-candidate small-change sensitivity checks; "
            f"{promising['unresolved_count']} remain unassessed for sensitivity. "
            f"{promising['routed_active_novel_case_count']} have novel routed-active topology and {promising['routed_active_known_case_count']} reuse a known active pattern; "
            f"{promising['structurally_supported_promising_count']} pass the stricter active-topology/global-baseline filter. "
            "Whole-graph novelty can come from dormant components. A known active pattern can improve through resource attributes or organization without inventing a new computational structure. This is promising under tested assumptions, not robust hardware.")
    summary = {"protocol": index.get("protocol", "monolith-v0.1"), "status": index.get("status", "partial"),
               "source_index_sha256": stable_digest(index), "source_index": str(index_path),
               "configured_seeds": index.get("seeds", index.get("config", {}).get("seeds", [])),
               "primary_dataset_mode": primary_mode,
               "environment": environment, "memory_records": memory_records,
               "memory_measurement_scope": MEMORY_SCOPE,
               **stats, "costs": costs, "evidence": evidence, "larger_workload_statistics": extended_stats,
               "family_generalization": family_summaries, "evaluator_audit": audit,
               "promising_discoveries": promising,
               "inspection_available": inspection is not None, "sensitivity_available": sensitivity is not None,
               "artifacts": {"html": str(root / "report.html"), "markdown": str(root / "summary.md"),
                             "statistics_csv": str(root / "method_statistics.csv"), "paired_seed_csv": str(root / "paired_seed_comparisons.csv"),
                             "matched_budget_csv": str(root / "matched_budget_comparisons.csv"),
                             "curve_csv": str(root / "discovery_curves.csv"), "figures": figures}}
    write_json(root / "summary.json", summary)
    _csv(root / "method_statistics.csv", stats["method_statistics"])
    _csv(root / "paired_seed_comparisons.csv", stats["paired_seed_rows"])
    _csv(root / "paired_contrasts.csv", stats["paired_contrasts"])
    _csv(root / "discovery_curves.csv", curves)
    _csv(root / "larger_workload_statistics.csv", extended_stats['method_statistics'])
    _csv(root / "larger_workload_curves.csv", extended_curves)
    _csv(root / 'promising_discovery_cases.csv', promising['cases'])
    _csv(root / 'matched_budget_comparisons.csv', costs['matched_budget_comparisons'])
    raw_rows = [{k: v for k, v in row.items() if k != "summary"} for row in rows]
    _csv(root / "per_seed_searches.csv", raw_rows)
    headers = ["Mode / workload", "Method", "Feasible / completed seeds", "Mean", "Median", "SD", "Best", "Worst", "Wins¹", "Paired improvement²"]
    table_rows = []
    for row in stats["method_statistics"]:
        improvement = row["paired_improvement_percent_vs_strongest_conventional"]
        table_rows.append([f"{row['mode']} / {row['workload']}", LABELS.get(row['method'], row['method']),
                           f"{row['feasible_seeds']} / {row['completed_seeds']}", _num(row['mean']), _num(row['median']),
                           _num(row['sample_std']), _num(row['best']), _num(row['worst']),
                           f"{row['seed_wins_including_ties']} / {row['complete_five_method_seed_comparisons']}", _num(improvement['mean']) + "%"])
    contrast_rows = []
    for row in stats["paired_contrasts"]:
        ci = row["mean_descriptive_95pct_bootstrap_interval"]
        contrast_rows.append([f"{row['mode']} / {row['workload']}", f"{LABELS[row['method']]} vs {LABELS[row['reference']]}",
                              row['n'], _num(row['mean']) + "%", f"[{_num(ci[0])}, {_num(ci[1])}]%" if ci else "Unavailable (n < 2)",
                              f"{row['method_wins']} / {row['n']}"])
    h = ["<header><p class='eyebrow'>MONOLITH · v0.1 research validation</p><h1>Does learning improve architecture discovery?</h1>",
         f"<p>Experiment status: <strong>{html.escape(str(summary['status']))}</strong>. Measured simulated latency in cycles; energy and area are normalized analytical estimates.</p></header>",
         "<section><h2>Research summary</h2>"]
    for key in ("learning", "practical_search_advantage", "architectural_novelty"):
        h.append(f"<p>{html.escape(evidence[key])}</p>")
    h.append("<p class='caveat'>Observations, interpretation and limitations are separate below. New topology, a new attributed configuration, and lower evaluator cost are different claims. None establishes a new computing principle or a manufacturable chip.</p></section>")
    if audit:
        h.append("<section><h2>Correctness correction before the experiment</h2><p class='caveat'>An independent audit found that the v0 matmul model undercounted mandatory per-worker operand traffic, effectively allowing impossible reuse across workers. The v0.1 experiments use the corrected evaluator. The neural architecture and training losses are unchanged. Preserved v0 results are historical evidence and must not be compared directly with these corrected values.</p><details><summary>Independent tests and old-versus-corrected evaluations</summary><pre>" + html.escape(json.dumps(audit, indent=2)) + "</pre></details></section>")
    h += ["<section><h2>Five-seed comparisons</h2>", _table(headers, table_rows),
          "<p>Lower latency is better. Means condition on a feasible result; infeasible or unfinished seeds are not replaced by zero. ¹Inclusive ties, only complete five-method comparisons. ²Mean paired percentage improvement over the best random/evolutionary result on the same seed; positive favors the row method.</p>",
          "<h3>Learned generation and predictor controls</h3>", _table(["Mode / workload", "Paired contrast", "Pairs", "Mean improvement", "Descriptive 95% interval", "Seeds won"], contrast_rows),
          "<p>The untrained control has the same neural architecture and training-only conditioning normalizers, but zero optimizer steps and no predictor selection. It isolates weight learning rather than every data-derived preprocessing choice. The trained unguided control evaluates proposals in sampled order; full Monolith applies learned screening.</p>",
          f"<p class='caveat'>{html.escape(stats['uncertainty_method'])}</p></section>"]
    accounting = defaultdict(lambda: defaultdict(int))
    for row in rows:
        bucket = accounting[(row['mode'], row['workload_key'], row['method'])]
        for key in ('raw_proposals', 'invalid_proposals', 'duplicate_proposals', 'repaired_proposals', 'feasible_designs', 'evaluator_calls'):
            bucket[key] += row['counts'].get(key, 0)
        bucket['novel_feasible_topology_occurrences'] += row['new_feasible_topologies']
    h.append('<section><h2>Proposal and evaluation accounting</h2>')
    h.append(_table(['Mode / workload', 'Method', 'Raw proposals', 'Invalid', 'Duplicates', 'Repaired', 'Feasible', 'Evaluator calls', 'Novel feasible topology occurrences'],
                    [[f'{mode} / {workload}', LABELS[method], *[values[key] for key in ('raw_proposals', 'invalid_proposals', 'duplicate_proposals', 'repaired_proposals', 'feasible_designs', 'evaluator_calls', 'novel_feasible_topology_occurrences')]]
                     for (mode, workload, method), values in sorted(accounting.items())]))
    h.append('<p>Counts sum the independent seeds. Novel topology occurrences can recur across searches; they are not globally deduplicated, robust discoveries. Retry caps and shortfalls remain in the per-seed records. No unreported repair or evaluator retry budget is assumed.</p></section>')
    h.append("<section><h2>Discovery and Pareto curves</h2><p>All methods use the same evaluator and resource limits. Pareto curves are recomputed against one common reference across methods and seeds for each workload. Curves with missing feasible results show only the available finite observations; the CSV retains per-seed gaps.</p>")
    h.extend(_image(Path(f["path"]), f["caption"]) for f in figures)
    h.append("</section><section><h2>Reproducibility and hardware</h2>")
    environment_rows = [[key.replace('_', ' ').title(), value] for key, value in environment.items()]
    h.append(_table(['Recorded setting', 'Value'], environment_rows) if environment_rows else
             "<p class='missing'>Environment metadata is not available in the saved index.</p>")
    h.append('<p>' + html.escape(MEMORY_SCOPE) + '</p></section><section><h2>Training and validation</h2>')
    if training_plot:
        h.append(_image(Path(training_plot), "Training and validation losses by independent run; family/fixed modes, when present, are labeled separately."))
    train_rows = []
    for run in index.get("runs", []):
        t = run.get("training_summary") or {}
        predictor = t.get('prediction_metrics', {}).get('test', {})
        metrics = predictor.get('metrics') or {}
        latency = metrics.get('latency') or {}
        memory = memory_records[len(train_rows)]
        train_rows.append([run.get("mode", "regenerated"), run["seed"], t.get("device", "—"), t.get("epochs", "—"),
                           t.get("parameter_count", "—"), _num(t.get('training_total_seconds') if finite(t.get('training_total_seconds')) else t.get("elapsed_seconds")),
                           _num(memory['process_lifetime_peak_rss_gib'], 3), _num(memory['mps_current_allocated_gib'], 3),
                           predictor.get('count', '—'), _num(latency.get('r2'), 3),
                           _num(100 * latency['mape']) + '%' if finite(latency.get('mape')) else '—'])
    h.append(_table(["Mode", "Seed", "Device", "Epochs", "Parameters", "Training seconds", "Process lifetime peak RSS (GiB)", "Current MPS allocation (GiB)", "Held-out records", "Latency R²", "Latency MAPE"], train_rows))
    h.append("</section><section><h2>Generalization</h2><p>" + html.escape(evidence["generalization"]) + "</p>")
    if extended_stats['method_statistics']:
        h.append(_table(["Larger workload", "Method", "Feasible / completed seeds", "Mean best cycles", "Median", "SD", "Paired improvement vs conventional"],
                        [[r['workload'], LABELS[r['method']], f"{r['feasible_seeds']} / {r['completed_seeds']}",
                          _num(r['mean']), _num(r['median']), _num(r['sample_std']),
                          _num(r['paired_improvement_percent_vs_strongest_conventional']['mean']) + '%']
                         for r in extended_stats['method_statistics']]))
        h.extend(_image(Path(f['path']), f['caption']) for f in extended_figures)
    for run in index.get("runs", []):
        generalization = run.get("generalization")
        if generalization:
            h.append(f"<details><summary>{html.escape(str(run.get('mode')))} seed {run['seed']} — leakage and transfer checks</summary><pre>{html.escape(json.dumps(generalization, indent=2))}</pre></details>")
    if family_summaries:
        for family in family_summaries:
            prediction_rows = []
            for split, prediction in family.get('prediction_metrics', {}).items():
                prediction_rows.append([split, json.dumps(prediction, sort_keys=True)])
            h.append('<h3>Family holdout: ' + html.escape(family.get('family', '')) + '</h3>')
            h.append('<p>' + html.escape(family.get('interpretation', '')) + '</p>')
            h.append(_table(['Predictor cohort', 'Measured errors'], prediction_rows))
            h.append("<details><summary>Family generation, structural similarity and leakage checks</summary><pre>" + html.escape(json.dumps(family, indent=2)) + "</pre></details>")
    elif not any(r.get("mode") == "family_holdout" for r in index.get("runs", [])):
        h.append("<p class='missing'>A family-holdout run has not completed in this report.</p>")
    h.append("</section>")
    h.extend(_inspection_html(inspection, root, promising))
    h.extend(_sensitivity_html(sensitivity, root))
    h.append("<section><h2>Actual cost and amortization</h2>")
    h.append(_table(["Cost category", "Observed amount"], [["Offline corpus evaluations", costs['offline_dataset_evaluator_calls']],
        ["Primary online search evaluations", costs['primary_online_evaluator_calls']], ["Training seconds", _num(costs['training_seconds'])],
        ["Larger-workload online search evaluations", costs['larger_workload_online_evaluator_calls']],
        ["Family-holdout online search evaluations", costs['family_holdout_online_evaluator_calls']],
        ["Budget-matched conventional evaluations", costs['budget_matched_conventional_evaluator_calls']],
        ["Search seconds", _num(costs['primary_search_seconds'])], ["Inspection evaluations", costs['inspection_diagnostic_calls']],
        ["Sensitivity evaluations", costs['sensitivity_diagnostic_calls']],
        ["Family generalization diagnostic evaluations", costs['family_generalization_diagnostic_calls']],
        ["Evaluator-correction audit evaluations", costs['evaluator_correction_audit_calls']],
        ["All recorded evaluator calls", costs['all_recorded_evaluator_calls']],
        ["Sensitivity slots with unknown outcomes (included in charges)", costs['sensitivity_unknown_reserved_slots']],
        ["Inspection slots with unknown outcomes (additional upper bound)", costs['inspection_unknown_reserved_slots']],
        ["Conservative evaluator cost including unknown slots", costs['conservative_evaluator_cost_including_unknown_slots']],
        ["Sensitivity scenario rescores (not fresh evaluator calls)", costs['sensitivity_scenario_rescores']],
        ["Larger-workload search seconds", _num(costs['larger_workload_search_seconds'])],
        ["Family-holdout search seconds", _num(costs['family_holdout_search_seconds'])],
        ["Budget-matched conventional search seconds", _num(costs['budget_matched_conventional_search_seconds'])],
        ["All search seconds", _num(costs['all_search_seconds'])]]))
    h.append("<p>Training seconds are cumulative active time across resumes; paused wall time is excluded. The source audit is a shared diagnostic rather than training data. Scenario rescores reuse saved mappings and are listed separately from evaluator calls.</p>")
    if costs['sensitivity_unknown_reserved_slots'] or costs['inspection_unknown_reserved_slots']:
        h.append("<p class='caveat'>" + html.escape(costs['unknown_slots_note']) + "</p>")
    amortization_rows = []
    for data_cost in costs['dataset_costs']:
        amounts = [_num(data_cost['amortized_charged_evaluations_per_200_call_task'][str(t)]) for t in (1,10,100,1000)]
        amortization_rows.append([f"{data_cost['seed']} / {data_cost['mode']}", data_cost['offline_evaluator_calls'], *amounts,
                                  data_cost['future_200_call_tasks_for_at_most_10pct_offline_overhead']])
    amortization_headers = ["Seed / mode", "Offline calls", "1 future task", "10 tasks", "100 tasks", "1,000 tasks", "Tasks for ≤10% offline overhead"]
    h.append(_table(amortization_headers, amortization_rows))
    h.append(f"<p>{html.escape(costs['amortization_note'])}</p>")
    h.append(f"<p>{html.escape(costs['hypothetical_break_even_note'])}</p>")
    matched_headers = ['Workload', 'Method', 'Conventional budget', 'Best cycles', 'Same-seed model cycles',
                       'Conventional / model latency', 'Search seconds', 'First call matching model target']
    matched_table = []
    for comparison in costs['matched_budget_comparisons']:
        hit = comparison['first_call_reaching_model_latency']
        status = comparison['target_observation_status']
        hit_text = (str(hit) if hit is not None else f"Not reached by {comparison['observed_through_call']} (right-censored)"
                    if status == 'not_reached_right_censored' else status.replace('_', ' '))
        matched_table.append([comparison['workload'], LABELS.get(comparison['method'], comparison['method']),
            comparison['conventional_budget'], _num(comparison['conventional_best_latency']),
            _num(comparison['model_best_latency']), _num(comparison['conventional_to_model_latency_ratio'], 3),
            _num(comparison['search_seconds']), hit_text])
    if costs['total_cost_experiment']:
        matched = costs['total_cost_experiment']
        matched_scope = (f"Representative seed {matched.get('seed', 'unrecorded')}: " + matched.get('scope', '') +
                         " A latency ratio below 1 favors the conventional search. First-hit calls refer only to the saved trajectory; "
                         "right-censored means the model's target was not reached within the observed calls. These are not estimates "
                         "of future-task average sample complexity. Model targets use the original online budgets saved in the CSV.")
        h.append('<h3>Budget-matched conventional search</h3><p>' + html.escape(matched_scope) + '</p>')
        h.append(_table(matched_headers, matched_table))
        h.append('<p>Full trajectories and source records: <a href="research_index.json">research index JSON</a>; '
                 '<a href="summary.json">summary JSON</a>; <a href="matched_budget_comparisons.csv">compact comparison CSV</a>.</p>')
    else:
        h.append("<p class='missing'>Budget-matched conventional total-cost results are not yet available; no total-cost advantage is claimed.</p>")
    h.append("</section><section><h2>Interpretation and unresolved limitations</h2>")
    h.append(f"<p>{html.escape(evidence['unresolved_limitations'])}</p><p>{html.escape(evidence['simulator_sensitivity'])}</p>")
    h.append(f"<h3>One next step toward v0.2</h3><p>{html.escape(evidence['next_experiment'])}</p></section>")
    h.append("<section><h2>Reproduction and evidence</h2><p>Sources: research_index.json; each seed's data, training and search journals; inspection and sensitivity summaries. Machine-readable companions: summary.json, method_statistics.csv, paired_seed_comparisons.csv, paired_contrasts.csv, per_seed_searches.csv and discovery_curves.csv. All figures are embedded in this file; it works offline without a server.</p><details><summary>Protocol and configuration</summary><pre>" + html.escape(json.dumps({k:index.get(k) for k in ('protocol','config','seeds','status')},indent=2)) + "</pre></details></section>")
    document = "<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'><meta name='color-scheme' content='light'><title>Monolith v0.1 — Research validation</title><style>" + CSS + "</style></head><body><main>" + ''.join(h) + "</main></body></html>"
    (root / "report.html").write_text(document)
    md = ["# Monolith v0.1 research summary", "", f"Status: {summary['status']}. Source: `research_index.json`.", ""]
    for key, text in evidence.items():
        md.extend([f"## {key.replace('_', ' ').title()}", "", text, ""])
    md.extend(['## Reproducibility and hardware', '', '| Recorded setting | Value |', '| --- | --- |'])
    md.extend('| ' + str(key).replace('_', ' ') + ' | ' + str(value).replace('|', '\\|') + ' |'
              for key, value in environment.items())
    if not environment:
        md.extend(['', 'Environment metadata is not available in the saved index.'])
    md.extend(['', MEMORY_SCOPE, '', '| Mode / seed | Device | Process lifetime peak RSS (GiB) | Current MPS allocation (GiB) |',
               '| --- | --- | ---: | ---: |'])
    md.extend(f"| {row['mode']} / {row['seed']} | {row['device'] or '—'} | {_num(row['process_lifetime_peak_rss_gib'], 3)} | {_num(row['mps_current_allocated_gib'], 3)} |"
              for row in memory_records)
    md.append('')
    md.extend(["## Observed five-seed comparisons", "", "| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)])
    md.extend("| " + " | ".join(str(v) for v in row) + " |" for row in table_rows)
    md.extend(["", "Lower cycles are better. Paired improvement is relative to the strongest conventional baseline on the same seed. Infeasible seeds are excluded from finite latency means, with counts shown. Wins include ties only in complete five-method seed comparisons.", "", stats['uncertainty_method'], "", "## Costs", "", "| Recorded cost | Value |", "| --- | ---: |"])
    md.extend(f"| {key.replace('_', ' ')} | {_num(value)} |" for key, value in costs.items()
              if type(value) in (int, float))
    md.extend(["", costs['amortization_note'], "", "See [the self-contained HTML report](report.html) for plots, architecture inspection, sensitivity and complete method controls. Full diagnostic audit data remain in [summary JSON](summary.json) and [the evaluator-correction audit](audit/evaluator-correction.json)."])
    md.extend(['', '| ' + ' | '.join(amortization_headers) + ' |', '|' + '---|' * len(amortization_headers)])
    md.extend('| ' + ' | '.join(str(value) for value in row) + ' |' for row in amortization_rows)
    md.extend(['', costs['hypothetical_break_even_note'], ''])
    if costs['total_cost_experiment']:
        md.extend(['### Budget-matched conventional search', '', matched_scope, '',
                   '| ' + ' | '.join(matched_headers) + ' |', '|' + '---|' * len(matched_headers)])
        md.extend('| ' + ' | '.join(str(value) for value in row) + ' |' for row in matched_table)
        md.extend(['', 'Full data: [research index JSON](research_index.json), [summary JSON](summary.json), '
                   '[compact comparison CSV](matched_budget_comparisons.csv).'])
    for f in figures:
        md.extend(["", f"![{f['caption']}]({Path(f['path']).relative_to(root)})"])
    if inspection:
        md.extend(['', '## Whole graph versus routed-active structure', '',
                   'Whole-graph novelty can originate in unused nodes or links. The routed-active comparison retains positive-byte paths and assigned compute/storage resources. A known active pattern may improve through attributes or resource organization without creating novel computation.', '',
                   '| Workload / seed | Whole graph novel | Active graph novel | Global conventional latency | Strict promising filter |',
                   '| --- | --- | --- | ---: | --- |'])
        for case in inspection.get('cases', []):
            active = case.get('routed_active_novelty', {})
            classification = next((c for c in promising['cases'] if c['seed'] == case.get('seed') and c['mode'] == case.get('mode', 'regenerated') and c['workload_key'] == workload_key(case['workload'])), {})
            global_case = case.get('global_baseline') or {}
            md.append(f"| {workload_key(case['workload'])} / {case['seed']} | {active.get('whole_graph_new_topology')} | {active.get('routed_active_new_topology')} | {_num(global_case.get('evaluation', {}).get('latency'))} | {classification.get('structurally_supported_promising')} |")
        md.extend(['', 'The strict selected-case filter requires active topology novelty, baseline competitiveness against the strongest conventional candidate across seeds, and exact-candidate small-change sensitivity comparisons against both paired and global candidates. It is not physical validation.', ''])
        for case in inspection.get('cases', []):
            md.extend([f"### {workload_key(case['workload'])} / seed {case['seed']}", '',
                       str(case.get('route_explanation', {}).get('summary', '')), ''])
            for key in ('winner', 'routed_active', 'global_baseline'):
                image_path = case.get('artifacts', {}).get(key, {}).get('topology_diagram')
                if image_path:
                    path = _path(image_path, root)
                    try:
                        path = path.relative_to(root)
                    except ValueError:
                        pass
                    md.extend([f"![{key.replace('_', ' ').title()}]({path})", ''])
            if case.get('global_baseline'):
                glob = case['global_baseline']
                md.extend([f"Global conventional best: {glob.get('method')}, seed {glob.get('seed')}, {_num(glob.get('evaluation', {}).get('latency'))} cycles. Selected-best comparison, not paired inference.", ''])
    (root / "summary.md").write_text('\n'.join(md) + '\n')
    return summary


def _inspection_html(summary: dict | None, root: Path, promising: dict | None = None) -> list[str]:
    out = ["<section><h2>What changed in the discovered architectures?</h2>"]
    if not summary:
        return out + ["<p class='missing'>Structural inspection and targeted ablations have not completed.</p></section>"]
    out.append("<p>These are strongest-across-seed case studies, selected for explanation. They are not additional independent evidence of a win. Nearest training designs are re-evaluated on the same requested workload; structural distance approximations are labeled.</p>")
    if promising:
        out.append(_table(['Case', 'Novel typed topology', 'Valid / feasible', 'Competitive vs paired baseline', 'Exact sensitivity match', 'Small-change fragile', 'Promising under tested assumptions'],
            [[f"{c['workload_key']} / seed {c['seed']}", c['novel_typed_topology'], f"{c['valid_for_workload']} / {c['within_resources']}",
              c['beats_or_matches_paired_conventional'], c['exact_sensitivity_candidate_matched'], c['small_change_fragile'],
              'Unresolved' if c['promising_under_tested_assumptions'] is None else c['promising_under_tested_assumptions']]
             for c in promising['cases']]))
        out.append('<p>' + html.escape(promising['scope']) + '</p>')
        out.append(_table(['Case', 'Novel routed-active topology', 'Competitive vs global conventional best', 'Exact global sensitivity match', 'Global small-change fragile', 'Structurally supported promising'],
            [[f"{c['workload_key']} / seed {c['seed']}", c['routed_active_new_topology'], c['beats_or_matches_global_conventional'],
              c['exact_global_sensitivity_candidate_matched'], c['global_small_change_fragile'],
              'Unresolved' if c['structurally_supported_promising'] is None else c['structurally_supported_promising']]
             for c in promising['cases']]))
        out.append('<p>The stricter selected-case filter requires a novel routed-active graph and competition with the strongest conventional candidate across seeds, including matched small-change sensitivity. A novel whole graph can differ only in unused hardware. A known active pattern can still improve via attributes and resource organization; this does not demonstrate new computation.</p>')
    plot = summary.get("artifacts", {}).get("novelty_plot")
    if plot:
        out.append(_image(_path(plot, root), "Novelty versus simulated performance. Exact novelty and structural distance measure different properties."))
    for case in summary.get("cases", []):
        out.append(f"<h3>{html.escape(str(case.get('workload_key', case.get('workload', 'Architecture'))))} · seed {case.get('seed')}</h3>")
        route = case.get("route_explanation", {})
        out.append("<p>" + html.escape(str(route.get("summary", ""))) + "</p>")
        artifact = case.get("artifacts", {})
        for key in ("winner", "routed_active", "baseline", "global_baseline"):
            graph = artifact.get(key, {})
            if graph.get("topology_diagram"):
                caption = 'Routed-active graph: positive-byte paths and assigned compute/storage; dormant resources removed for novelty comparison.' if key == 'routed_active' else 'Strongest conventional graph across available primary seeds; selected-best comparison, not paired inference.' if key == 'global_baseline' else f"{key.title()} graph; numeric data and readiness edges are distinguished."
                out.append(_image(_path(graph["topology_diagram"], root), caption))
        if artifact.get("ablation_plot"):
            out.append(_image(_path(artifact["ablation_plot"], root), "Targeted architectural ablations; invalid or unexecutable variants are failures, not repaired designs."))
        variants = case.get("ablations", [])
        out.append(_table(["Ablation", "Description", "Valid", "Executable", "Feasible", "Latency", "Latency ratio"],
                          [[a.get("name"), a.get("description"), a.get("evaluation", {}).get("valid"), a.get("evaluation", {}).get("executable"),
                            a.get("evaluation", {}).get("feasible"), _num(a.get("evaluation", {}).get("latency")), _num(a.get("latency_ratio"))] for a in variants]))
        active = case.get('routed_active_novelty', {})
        out.append(_table(['Whole graph novel', 'Routed-active graph novel', 'Active nodes / edges', 'Excluded nodes', 'Unused compute units', 'Training active references'],
                          [[active.get('whole_graph_new_topology'), active.get('routed_active_new_topology'),
                            f"{active.get('active_node_count', '—')} / {active.get('active_edge_count', '—')}",
                            active.get('excluded_node_count'), active.get('unused_compute_count'), active.get('reference_records')]]))
        global_case = case.get('global_baseline') or {}
        if global_case:
            out.append(f"<p>Global conventional comparison: {html.escape(str(global_case.get('method')))}, seed {global_case.get('seed')}, latency {_num(global_case.get('evaluation', {}).get('latency'))} cycles. {html.escape(global_case.get('scope', ''))}</p>")
        out.append("<details><summary>Matched structural changes, nearest training alternatives and data movement</summary><pre>" + html.escape(json.dumps({k:case.get(k) for k in ('structural_novelty','routed_active_novelty','nearest_training','conventional_comparison','global_conventional_comparison','baseline','global_baseline','route_explanation')},indent=2)) + "</pre></details>")
    return out + ["</section>"]


def _sensitivity_html(summary: dict | None, root: Path) -> list[str]:
    out = ["<section><h2>Simulator assumptions and ranking stability</h2>"]
    if not summary:
        return out + ["<p class='missing'>Simulator sensitivity analysis has not completed; robustness is unassessed.</p></section>"]
    out.append("<p>These variations keep candidate graphs fixed and apply the same assumptions to every method. Stability under perturbation tests evaluator dependence, not physical correctness.</p>")
    if summary.get('methodology'):
        out.append('<p>' + html.escape(summary['methodology']) + '</p>')
    if summary.get('unknown_evaluation_reservations'):
        out.append(f"<p class='caveat'>Sensitivity status is partial: {len(summary['unknown_evaluation_reservations'])} charged diagnostic slots have unknown outcomes after interruption. Those candidates are omitted, not silently retried; missing scenario evidence cannot establish robustness.</p>")
    for key, path in summary.get("artifacts", {}).items():
        if isinstance(path, str) and Path(path).suffix.lower() in ('.png', '.svg'):
            out.append(_image(_path(path, root), key.replace('_', ' ').title()))
    selected = {k:v for k,v in summary.items() if k not in ('records','results','artifacts','scenarios')}
    out.append("<details open><summary>Observed robustness and fragile rankings</summary><pre>"+html.escape(json.dumps(selected,indent=2))+"</pre></details>")
    if summary.get('scenarios'):
        out.append("<details><summary>Assumption scenarios</summary><pre>"+html.escape(json.dumps(summary['scenarios'],indent=2))+"</pre></details>")
    return out + ["</section>"]


CSS = """
*{box-sizing:border-box}body{margin:0;background:#f7f7f3;color:#202b30;font:16px/1.6 system-ui,-apple-system,sans-serif}main{max-width:1400px;margin:auto;padding:42px 5vw 80px}header{border-bottom:2px solid #263a42;padding-bottom:24px;margin-bottom:32px}h1{font-size:clamp(30px,4vw,48px);line-height:1.15;max-width:1000px;letter-spacing:-.04em}h2{font-size:27px;line-height:1.25;margin-top:0}h3{font-size:20px}p{max-width:100ch}.eyebrow{font-size:12px;letter-spacing:.16em;color:#526568}.caveat{border-left:3px solid #b67d36;padding:10px 16px;background:#fbf6e9}.missing{color:#81542d}section{margin:34px 0 42px;padding-top:10px}figure{margin:24px 0;background:white;padding:12px;border:1px solid #d8dfdf}figure img{width:100%;height:auto}figcaption{font-size:13px;color:#526268;padding:7px 10px}.table-wrap{overflow-x:auto;margin:18px 0}table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}th{text-align:left;background:#e7eeed;vertical-align:bottom}th,td{padding:9px 11px;border-bottom:1px solid #d9e0df}td{vertical-align:top}tr:nth-child(even){background:#ffffff80}details{margin:16px 0;border:1px solid #d1d9d7;padding:12px;background:#fff}summary{cursor:pointer;font-weight:600}pre{font:12px/1.5 ui-monospace,monospace;white-space:pre-wrap;overflow-wrap:anywhere;max-height:600px;overflow:auto}a{color:#146858}@media print{main{padding:0}details{break-inside:avoid}figure{break-inside:avoid}.table-wrap{overflow:visible}}
"""
