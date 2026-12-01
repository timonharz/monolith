"""Auditable descriptive statistics for the five-seed validation study."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math

import numpy as np

METHODS = ("random", "evolutionary", "untrained", "monolith_unguided", "monolith")


def workload_key(workload: dict) -> str:
    kind = workload["kind"]
    dims = "x".join(str(workload[k]) for k in ("m", "n", "k")) if kind == "matmul" else str(workload["size"])
    return f"{kind}_{dims}_{workload.get('precision', 32)}bit"


def finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def bootstrap_mean_interval(values: list[float], *, seed: int = 7001, draws: int = 10000) -> list[float] | None:
    """Descriptive paired percentile bootstrap, not a significance test.

    Supply one difference/ratio per independent seed, never individual candidate
    designs. With fewer than two independent observations an interval is omitted.
    """
    data = np.asarray(values, dtype=float)
    if len(data) < 2:
        return None
    rng = np.random.default_rng(seed)
    estimates = data[rng.integers(0, len(data), (draws, len(data)))].mean(axis=1)
    return np.quantile(estimates, [.025, .975]).tolist()


def describe(values: list[float], *, higher_is_better: bool = False) -> dict:
    values = [float(v) for v in values if finite(v)]
    return {"n": len(values), "mean": float(np.mean(values)) if values else None,
            "median": float(np.median(values)) if values else None,
            "sample_std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
            "best": (max(values) if higher_is_better else min(values)) if values else None,
            "worst": (min(values) if higher_is_better else max(values)) if values else None,
            "mean_descriptive_95pct_bootstrap_interval": bootstrap_mean_interval(values)}


def flatten_searches(index: dict, *, modes=("regenerated", "fixed")) -> list[dict]:
    rows = []
    for run in index.get("runs", []):
        if run.get("mode", "regenerated") not in modes:
            continue
        for search in run.get("search_summaries", []):
            rows.append({"seed": run["seed"], "mode": run.get("mode", "regenerated"),
                         "workload_key": workload_key(search["workload"]),
                         "workload": search["workload"], "method": search["method"],
                         "best_latency": search.get("best_feasible_objective"),
                         "budget": search.get("online_evaluator_budget"),
                         "counts": search.get("counts", {}),
                         "unique_feasible_topologies": search.get("unique_feasible_topologies", 0),
                         "new_feasible_topologies": search.get("new_feasible_topologies_relative_to_training", 0),
                         "summary": search, "run_dir": run.get("run_dir")})
    return rows


def aggregate_searches(rows: list[dict]) -> dict:
    groups, seed_groups = defaultdict(list), defaultdict(dict)
    for row in rows:
        key = row["mode"], row["workload_key"], row["method"]
        groups[key].append(row)
        seed_key = row["mode"], row["workload_key"], row["seed"]
        if row["method"] in seed_groups[seed_key]:
            raise ValueError(f"Duplicate search result for {seed_key}, {row['method']}")
        seed_groups[seed_key][row["method"]] = row
    tables, pairs = [], []
    for (mode, workload, method), group in sorted(groups.items()):
        values = [r["best_latency"] for r in group if finite(r["best_latency"])]
        improvements, wins, complete_comparisons = [], 0, 0
        for row in group:
            comparable = seed_groups[(mode, workload, row["seed"])]
            if set(METHODS) <= set(comparable):
                complete_comparisons += 1
                viable = [r["best_latency"] for r in comparable.values() if finite(r["best_latency"])]
                if viable and finite(row["best_latency"]) and row["best_latency"] == min(viable):
                    wins += 1  # ties count as inclusive wins, explicitly labeled
            if all(m in comparable for m in ("random", "evolutionary")):
                conventional = [comparable[m]["best_latency"] for m in ("random", "evolutionary")
                                if finite(comparable[m]["best_latency"])]
                if conventional and finite(row["best_latency"]):
                    baseline = min(conventional)
                    improvements.append(100 * (baseline - row["best_latency"]) / baseline)
        tables.append({"mode": mode, "workload": workload, "method": method,
                       "completed_seeds": len(group), "feasible_seeds": len(values),
                       **describe(values), "seed_wins_including_ties": wins,
                       "complete_five_method_seed_comparisons": complete_comparisons,
                       "paired_improvement_percent_vs_strongest_conventional": describe(improvements, higher_is_better=True),
                       "offline_scope": "Mean latency conditions on at least one feasible design; missing seeds are not zero."})
    for mode, workload, seed in sorted(seed_groups):
        group = seed_groups[(mode, workload, seed)]
        for left, right in (("monolith", "untrained"), ("monolith_unguided", "untrained"),
                            ("monolith", "monolith_unguided"), ("monolith", "random"),
                            ("monolith", "evolutionary")):
            a, b = group.get(left, {}).get("best_latency"), group.get(right, {}).get("best_latency")
            pairs.append({"mode": mode, "workload": workload, "seed": seed,
                          "method": left, "reference": right,
                          "latency_difference": a - b if finite(a) and finite(b) else None,
                          "improvement_percent": 100 * (b - a) / b if finite(a) and finite(b) else None,
                          "method_feasible": finite(a), "reference_feasible": finite(b)})
    paired_groups = defaultdict(list)
    for pair in pairs:
        paired_groups[(pair["mode"], pair["workload"], pair["method"], pair["reference"])].append(pair)
    contrasts = []
    for (mode, workload, method, reference), group in sorted(paired_groups.items()):
        values = [r["improvement_percent"] for r in group if finite(r["improvement_percent"])]
        contrasts.append({"mode": mode, "workload": workload, "method": method, "reference": reference,
                          **describe(values, higher_is_better=True), "paired_seeds_available": len(group),
                          "method_wins": sum(v > 0 for v in values), "reference_wins": sum(v < 0 for v in values),
                          "ties": sum(v == 0 for v in values)})
    return {"method_statistics": tables, "paired_seed_rows": pairs, "paired_contrasts": contrasts,
            "uncertainty_method": "10,000 percentile bootstrap resamples of independent seed-level means/paired improvements; 95% descriptive intervals. Five seeds provide limited evidence; no significance claim or multiple-comparison adjustment.",
            "win_rule": "Inclusive ties among five methods only when all five method results exist for that seed/workload. A search with no feasible candidate cannot win."}


def stable_digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
