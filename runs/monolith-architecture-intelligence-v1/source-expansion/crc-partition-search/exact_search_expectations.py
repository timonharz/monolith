"""Compute the exact four-proposal outcome distributions on each fully qualified menu."""
import argparse
import json
import math
import sys
from collections import Counter
from fractions import Fraction
from itertools import combinations
from pathlib import Path

from audit import read, require
from edits import DOMAIN as CRC_DOMAIN, HERE, checked, key, ref, save
from search import choose as crc_choose

sys.path.insert(0, str(HERE.parent / "uart-source-comparison"))
from search_widths import DOMAIN as UART_DOMAIN, select as uart_select

SLOTS = 4


class EnumerateChoices:
    """Capture precisely the random.choice population used by the frozen search implementation."""

    @staticmethod
    def choice(values):
        return list(values)


def uniform_distribution(values):
    n = len(values)
    total = math.comb(n, SLOTS)
    counts = Counter(min(c) for c in combinations(values, SLOTS))
    result = {v: Fraction(count, total) for v, count in counts.items()}
    # An element of ordered rank i is the minimum when all three other choices have higher ranks.
    ranked = sorted(values)
    direct = sum(v * Fraction(math.comb(n-i-1, SLOTS-1), total) for i, v in enumerate(ranked))
    require(direct == sum(v*p for v, p in result.items()), "Uniform order-statistic check failed")
    return result, total


def evolutionary_distribution(domain, events, areas, incumbent, uart):
    mass = Counter()
    paths = 0
    chooser = EnumerateChoices()

    def branch(remaining, past, best, weight):
        nonlocal paths
        if len(past) == SLOTS:
            mass[best] += weight
            paths += 1
            return
        options = (uart_select("evolutionary", remaining, past, chooser, {}) if uart else
                   crc_choose("evolutionary", remaining, past, {}, chooser))
        require(options and len(set(options)) == len(options) and set(options) <= set(remaining), "Invalid decision tree")
        next_weight = weight / len(options)
        for choice in options:
            branch([c for c in remaining if c != choice], past + [events[choice]],
                   min(best, areas[choice]), next_weight)

    branch(list(domain), [], incumbent, Fraction(1))
    return mass, paths


def summarize(distribution, paths, oracle, learned):
    require(sum(distribution.values()) == 1, "Incomplete probability mass")
    average = sum(area*weight for area, weight in distribution.items())
    optimum = distribution.get(oracle, Fraction(0))
    smaller = sum((p for area, p in distribution.items() if area < learned), Fraction(0))
    tie = distribution.get(learned, Fraction(0))
    return {"enumerated_cases": paths, "expected_best_area": float(average), "exact_mean_as_fraction": str(average),
            "probability_of_global_minimum": float(optimum), "exact_global_minimum_probability": str(optimum),
            "probability_of_beating_transformer_area": float(smaller), "probability_of_tying_transformer_area": float(tie),
            "best_area_distribution": {str(float(a)): str(p) for a, p in sorted(distribution.items())}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--census", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    path = a.census.resolve() / "result.json"
    census = read(path)
    require(census["status"] == "complete" and census["evaluations_charged_to_original_search"] == 0,
            "A separate completed measurement census is required")
    selected = read(checked(census["selected_dataset"]))["families"]
    report = {}
    for family, domain in (("uart", UART_DOMAIN), ("crc", CRC_DOMAIN)):
        uart = family == "uart"
        data = census["families"][family]
        require(len(data["cases"]) == len(domain) == data["domain_size"], "Incomplete menu")
        points = {str(n): (area, period) for n, area, period in data["incumbents"]}
        incumbent = min(Fraction(str(a)) for a, _ in points.values())
        areas, events = {}, {}
        for choice in domain:
            identifier = str(choice) if uart else key(choice)
            row = data["cases"][identifier]
            hardware = read(checked(row["physical_receipt"]))
            qualified = hardware["status"] == "qualified"
            require(qualified == (row["metrics"] is not None), "Qualification differs from physical receipt")
            value = row["metrics"]
            if qualified:
                require(all(hardware["metrics"][m] == value[m] for m in ("area", "operating_period_ns")), "Incorrect physical price")
                points[identifier] = (value["area"], value["operating_period_ns"])
            areas[choice] = min(incumbent, Fraction(str(value["area"]))) if qualified else incumbent
            events[choice] = {"qualified": qualified, "metrics": value, "choice": choice, "width": choice}
        optimum = min(areas.values())
        method = "transformer_ranked_edits" if uart else "transformer"
        seed_results = selected[family]["methods"][method]["per_seed_best_area"]
        require(len(set(seed_results.values())) == 1, "The learned program is stochastic for this menu")
        tf_area = Fraction(str(next(iter(seed_results.values()))))
        uniform, subsets = uniform_distribution(list(areas.values()))
        evo, paths = evolutionary_distribution(domain, events, areas, incumbent, uart)
        front = sorted(k for k, point in points.items()
                       if not any(a <= point[0] and t <= point[1] and (a,t) != point for a,t in points.values()))
        report[family] = {"menu": len(domain), "slots": SLOTS, "qualified_edits": sum(e["qualified"] for e in events.values()),
                          "incumbent_area": float(incumbent), "global_minimum_area": float(optimum), "transformer_area": float(tf_area),
                          "transformer_above_optimum_percent": 100 * float((tf_area - optimum) / optimum),
                          "minimum_area_designs": sorted(k for k,(area, _) in points.items() if Fraction(str(area)) == optimum),
                          "complete_pareto_front": {k: {"area": points[k][0], "qualified_period_ns": points[k][1]} for k in front},
                          "uniform": summarize(uniform, subsets, optimum, tf_area),
                          "evolutionary": summarize(evo, paths, optimum, tf_area)}
    save(a.out, {"status": "passed", "driver": ref(Path(__file__)), "physical_census": ref(path),
                 "additional_hardware_evaluations_for_calculation": 0, "probabilities": "exact under successive uniform choices",
                 "families": report})
    print(json.dumps({f: {m: r[m]["expected_best_area"] for m in ("uniform", "evolutionary")} for f, r in report.items()}))


if __name__ == "__main__":
    main()
