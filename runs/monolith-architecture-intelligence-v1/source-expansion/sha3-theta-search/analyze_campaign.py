"""Audit the prospective ledger and measure only the charged search outcomes."""
import argparse
import math
import itertools
from collections import Counter
from fractions import Fraction
from pathlib import Path
from statistics import mean

from prepare_sources import checked, read, ref, save
from run_campaign_v2 import ARMS, SEEDS, evolutionary


def require(condition, message):
    if not condition:
        raise ValueError(message)


def costs(row):
    return tuple(Fraction(str(row["metrics"][k])) for k in ("area", "operating_period_ns"))


def pareto(masks, data):
    points = {k: costs(data[k]) for k in set(masks) if data[k]["status"] == "qualified"}
    return sorted(k for k, (a, t) in points.items() if not any(
        b <= a and s <= t and (b < a or s < t) for b, s in points.values()))


def hypervolume(masks, data):
    """Exact normalized rectangle union, including the common incumbent."""
    base_a, base_t = costs(data[0])
    points = sorted(set((a / base_a, t / base_t) for k in pareto([0, *masks], data)
                        for a, t in [costs(data[k])]))
    reference = Fraction(3, 2)
    previous_y = reference
    result = Fraction(0)
    for x, y in points:
        if x < reference and y < previous_y:
            result += (reference - x) * (previous_y - y)
            previous_y = y
    return result


def verify_ledger(campaign, seal):
    require(campaign["status"] == "completed_matched_budget_search", "Incomplete search")
    parent = read(checked(campaign["parent"]))
    require(parent["status"] == "qualified", "Unqualified common parent")
    histories = {(s, a): [] for s in SEEDS for a in ARMS}
    data = {0: parent}
    cache = {0}
    expected_order = [(r, s, a) for r in range(1, 5) for s in SEEDS for a in ARMS]
    require(len(campaign["ledger"]) == len(expected_order) == campaign["raw_slots"] == 160, "Unequal raw budget")
    for row, (round_index, seed, arm) in zip(campaign["ledger"], expected_order, strict=True):
        require((row["round"], row["seed"], row["arm"]) == (round_index, seed, arm), "Changed ledger order")
        own = histories[seed, arm]
        initial = seal["initial_choices"][str(seed)]
        expected = evolutionary(seed, round_index - 1, initial["evolutionary_initial"], own, parent) \
            if arm == "evolutionary" else initial[arm][round_index - 1]
        request = read(checked(row["request"]))
        evaluation = read(checked(row["receipt"]))
        require(row["mask"] == request["mask"] == expected, "Unsealed or substituted choice")
        require(request["own_prior_results"] == [x["receipt"] for x in own], "Cross-arm information leak")
        require(request["common_parent"] == campaign["parent"] and request["sealed_policies"] == campaign["sealed_policies"], "Different benchmark input")
        require(request["arm"] == arm and request["seed"] == seed and request["raw_slot"] == round_index, "Incorrect charge")
        require(row["raw_slot_charged"] is True and row["cache_hit"] == (expected in cache), "Uncharged reuse")
        require(evaluation == row["evaluation"] == campaign["evaluations"][str(expected)]["evaluation"], "Altered measurement")
        require(campaign["evaluations"][str(expected)]["receipt"] == row["receipt"], "Substituted physical receipt")
        if expected not in cache:
            require(evaluation["request"] == row["request"], "Evaluation preceded its request")
        data[expected] = evaluation
        cache.add(expected)
        own.append(row)
    require(len(cache) - 1 == campaign["distinct_candidate_physical_calls"], "Incorrect physical call count")
    require(set(map(int, campaign["evaluations"])) == cache, "Hidden candidate measurements")
    require(all(len(rows) == 4 for rows in histories.values()), "Unequal trial budget")
    return data, histories


def prediction_diagnostics(data, sealed_scores):
    masks = sorted(k for k, v in data.items() if k and v["status"] == "qualified")
    parent = costs(data[0])
    result = {}
    for arm, scores in sealed_scores.items():
        z = {"examples": len(masks), "timing_brier": mean((scores[str(k)][2] - float(costs(data[k])[1] <= parent[1])) ** 2 for k in masks)}
        for axis, name in enumerate(("area", "period")):
            errors = [abs(math.exp(scores[str(k)][axis] - math.log(float(costs(data[k])[axis] / parent[axis]))) - 1) for k in masks]
            z[name + "_mean_relative_absolute_error"] = mean(errors)
            ordered = [(a, b) for a, b in itertools.combinations(masks, 2) if costs(data[a])[axis] != costs(data[b])[axis]]
            z[name + "_ordered_pairs"] = len(ordered)
            z[name + "_true_ties"] = len(masks) * (len(masks) - 1) // 2 - len(ordered)
            for tolerance in (1e-8, 1e-6):
                correct = 0
                for a, b in ordered:
                    delta = scores[str(a)][axis] - scores[str(b)][axis]
                    correct += .5 if abs(delta) <= tolerance else float((delta < 0) == (costs(data[a])[axis] < costs(data[b])[axis]))
                z[name + "_ranking_tolerance_" + str(tolerance)] = correct / len(ordered) if ordered else None
        result[arm] = z
    return {"scope": "Post-hoc diagnostics on the prospectively measured union, excluding the parent; selection-biased subset of the legal menu. No policy changes or extra evaluations.",
            "masks": masks, "by_arm": result}


def study(out, campaign_path):
    campaign = read(campaign_path)
    seal = read(checked(campaign["sealed_policies"]))
    data, histories = verify_ledger(campaign, seal)
    out.mkdir(parents=True, exist_ok=False)
    summaries = {}
    for arm in ARMS:
        by_seed = {}
        for seed in SEEDS:
            rows = histories[seed, arm]
            masks = [r["mask"] for r in rows]
            h = hypervolume(masks, data)
            rates = {"raw_slots": len(rows), "legal": sum(0 <= m < 32 for m in masks),
                     "correct": sum(bool(data[m].get("functional_pass")) for m in masks),
                     "qualified": sum(data[m]["status"] == "qualified" for m in masks),
                     "duplicate_slots": len(masks) - len(set(masks)), "parent_slots": masks.count(0)}
            qualified = [m for m in set([0, *masks]) if data[m]["status"] == "qualified"]
            best = min(qualified, key=lambda m: (costs(data[m])[0] * costs(data[m])[1], m))
            by_seed[str(seed)] = {"proposals": masks, "rates": rates, "pareto": pareto([0, *masks], data),
                "hypervolume": float(h), "hypervolume_exact": str(h), "hypervolume_gain": float(h - Fraction(1, 4)),
                "best_adp_mask": best, "best_adp_metrics": data[best]["metrics"],
                "qualified_evaluation_seconds": sum(data[m].get("runtime_seconds", 0) for m in masks)}
        scores = [v["hypervolume"] for v in by_seed.values()]
        summaries[arm] = {"by_seed": by_seed, "mean_hypervolume": mean(scores),
            "hypervolume_range": [min(scores), max(scores)], "mean_gain": mean(scores) - .25,
            "totals": dict(sum((Counter(v["rates"]) for v in by_seed.values()), Counter())),
            "distinct_orders": len({tuple(v["proposals"]) for v in by_seed.values()})}
    comparisons = {}
    for arm in ARMS:
        comparisons[arm] = {}
        for baseline in ("uniform", "evolutionary", "operators", "logic_cost"):
            counts = Counter()
            for seed in SEEDS:
                x = Fraction(summaries[arm]["by_seed"][str(seed)]["hypervolume_exact"])
                y = Fraction(summaries[baseline]["by_seed"][str(seed)]["hypervolume_exact"])
                counts["win" if x > y else "loss" if x < y else "tie"] += 1
            comparisons[arm][baseline] = {k: counts[k] for k in ("win", "tie", "loss")}
    front = pareto(list(data), data)
    start_file = campaign_path.parent / "runner-resume-v2.json"
    if not start_file.exists():
        start_file = campaign_path.parent / "campaign.json"
    start_ns, end_ns = start_file.stat().st_mtime_ns, campaign_path.stat().st_mtime_ns
    result = {"status": "passed", "driver": ref(Path(__file__)), "campaign": ref(campaign_path),
        "sealed_policies": campaign["sealed_policies"], "parent": campaign["parent"], "raw_slots": 160,
        "distinct_candidate_physical_calls": len(data) - 1, "summaries": summaries, "paired_seed_comparisons": comparisons,
        "prospectively_observed_pareto": front, "metrics": {str(k): v.get("metrics") for k, v in data.items()},
        "physical_receipts": {k: v["receipt"] for k, v in campaign["evaluations"].items()},
        "status_counts": dict(Counter(v["status"] for k, v in data.items() if k)),
        "physical_runtime_seconds": sum(v.get("runtime_seconds", 0) for k, v in data.items() if k),
        "reserved_family_prediction_diagnostics": prediction_diagnostics(data, seal["scores"]),
        "observed_campaign_wall_seconds": (end_ns - start_ns) / 1e9,
        "wall_time_evidence": {"start": ref(start_file), "end": ref(campaign_path),
            "start_mtime_ns": start_ns, "end_mtime_ns": end_ns,
            "scope": "Observed artifact-write interval, including driver overhead; not a separate monotonic campaign timer. Individual evaluation runtimes use perf_counter."},
        "uncertainty": "Five seeded trials of one independent hardware family. Static orders repeat; they are not five independent learned models or hardware families. Ranges are descriptive, not generalization confidence intervals.",
        "scope": "Registered 1600-bit round, one cycle latency and initiation interval one. Nangate45 pre-layout timing, rounds/s, no power or full-hash throughput claim."}
    save(out / "result.json", result)
    lines = ["# Prospective SHA3 round search", "", "All methods receive four raw slots per trial; the common parent is included in every frontier.", "",
             "| Method | Mean hypervolume | Seed range | Gain over parent | Qualified / charged |", "|---|---:|---:|---:|---:|"]
    for arm, d in summaries.items():
        lo, hi = d["hypervolume_range"]
        lines.append(f"| {arm} | {d['mean_hypervolume']:.8f} | {lo:.8f}–{hi:.8f} | {d['mean_gain']:.8f} | {d['totals']['qualified']} / 20 |")
    lines.extend(["", result["uncertainty"], "", result["scope"], "",
                  "Hypervolume uses normalized area and operating period with reference (1.5, 1.5). The parent alone scores 0.25. Full exact rational values and per-trial fronts are in result.json."])
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print("Audited 160 raw slots; prospective frontier", front, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--campaign", type=Path, required=True)
    a = p.parse_args()
    study(a.out.resolve(), a.campaign.resolve())
