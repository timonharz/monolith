"""Verify the second physical census and independently compute probabilities by unordered search states."""
import argparse
import math
from collections import Counter
from fractions import Fraction
from pathlib import Path

from audit import checked, read, ref, require, save


def decode(name, uart):
    if uart:
        return int(name)
    split, low_style, high_style = name.split("-")
    return int(split), low_style, high_style


def probabilities(data, uart, evolutionary):
    candidates = {decode(k, uart): v for k,v in data["cases"].items()}
    costs = {k: Fraction(str(v["metrics"]["area"])) for k,v in candidates.items() if v["metrics"] is not None}
    incumbent = min(Fraction(str(a)) for _, a, _ in data["incumbents"])
    states = {frozenset(): Fraction(1)}
    for step in range(4):
        reached = Counter()
        for seen, mass in states.items():
            remaining = set(candidates) - seen
            available = remaining
            viable = seen & costs.keys()
            if evolutionary and step >= 2 and viable:
                elite = min(viable, key=lambda x: (costs[x], x))
                if uart:
                    near = {c for c in remaining if abs(c-elite) in (1, 2, 4)}
                else:
                    near = {c for c in remaining if sum(x != y for x,y in zip(c,elite)) == 1 and abs(c[0]-elite[0]) <= 1}
                available = near or remaining
            share = mass / len(available)
            for candidate in available:
                reached[seen | {candidate}] += share
        states = reached
        require(sum(states.values()) == 1, "Transition mass differs from one")
    distribution = Counter()
    for chosen, mass in states.items():
        best = min([incumbent] + [costs[c] for c in chosen if c in costs])
        distribution[str(float(best))] += mass
    require(evolutionary or len(states) == math.comb(len(candidates), 4), "Missing a valid uniform subset")
    return {k: str(v) for k,v in distribution.items()}, len(states)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("first", "second", "expectations", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    files = [d.resolve() / "result.json" for d in (a.first, a.second)]
    require(files[0] != files[1], "Two separate physical runs are required")
    first, second = [read(f) for f in files]
    exact = read(a.expectations)
    require(exact["status"] == "passed" and exact["physical_census"] == ref(files[0]), "Wrong expectation input")
    for item in (first, second):
        require(item["status"] == "complete" and item["evaluations_charged_to_original_search"] == 0, "Primary budgets changed")
    require(first["protocol"] == second["protocol"] and first["selected_dataset"] == second["selected_dataset"], "Different inputs")
    counts = Counter()
    states = {}
    for name, family in first["families"].items():
        repeat = second["families"][name]
        require(family["cases"].keys() == repeat["cases"].keys() and family["incumbents"] == repeat["incumbents"], "Menu changed")
        for key, case in family["cases"].items():
            other = repeat["cases"][key]
            for field in ("status", "metrics", "program", "collected", "training_eligible"):
                require(case[field] == other[field], f"Census disagreement: {name}-{key}/{field}")
            left, right = [read(checked(c["physical_receipt"])) for c in (case, other)]
            field = "netlist" if name == "uart" else "mapped_netlist"
            if case["status"] == "qualified":
                require(ref(checked(left[field]))["sha256"] == ref(checked(right[field]))["sha256"], "Different final netlists")
            generated_now = case["collected"] == "post_search_census"
            require((case["physical_receipt"]["path"] != other["physical_receipt"]["path"]) == generated_now,
                    "Missing a fresh post-search evaluation or altered a sealed result")
            counts[case["collected"]] += 1
        states[name] = {}
        for method in ("uniform", "evolutionary"):
            distribution, n = probabilities(family, name == "uart", method == "evolutionary")
            require(distribution == exact["families"][name][method]["best_area_distribution"], "Outcome distribution disagrees")
            states[name][method] = n
    require(counts["post_search_census"] == first["new_hardware_evaluations"] == second["new_hardware_evaluations"],
            "Post-search hardware count differs")
    save(a.out, {"status": "passed", "driver": ref(Path(__file__)), "physical_campaigns": [ref(f) for f in files],
                 "exact_expectations": ref(a.expectations), "matched_outcomes": sum(counts.values()), "by_collection": counts,
                 "independent_exact_distributions": states})
    print(sum(counts.values()), "matched physical outcomes; four full probability distributions verified")


if __name__ == "__main__":
    main()
