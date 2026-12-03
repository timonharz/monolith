"""Run the frozen, equal-budget typed UART search and debit shared hardware receipts per actor."""
import argparse
import json
import random
import statistics
import time
from pathlib import Path

from inputs import HERE, checked, ref, save
from evaluate_width import compile_edit, emit, evaluate

SEEDS = (11, 23, 37, 53, 71)
METHODS = ("uniform", "evolutionary", "gnn_ranked_edits", "transformer_ranked_edits", "minimum_width")
DOMAIN = tuple(range(4, 24))
SLOTS = 4
RUN = HERE.parents[1]


def read(path):
    return json.loads(path.read_text())


def select(method, available, past, rng, scores):
    if method == "minimum_width":
        return min(available)
    if method in scores:
        best = max(scores[method][w] for w in available)
        tied = [w for w in available if scores[method][w] == best]
        return rng.choice(tied)
    if method == "evolutionary" and len(past) >= 2:
        viable = [x for x in past if x["qualified"]]
        if viable:
            elite = min(viable, key=lambda x: (x["metrics"]["area"], x["width"]))
            neighbors = [elite["width"] + i for i in (-4, -2, -1, 1, 2, 4) if elite["width"] + i in available]
            if neighbors:
                return rng.choice(neighbors)
    return rng.choice(available)


def nondominated(points):
    result = []
    for w, a, p in points:
        if not any(other_area <= a and other_period <= p and (other_area < a or other_period < p)
                   for _, other_area, other_period in points):
            result.append(w)
    return sorted(result)


def report_for(group, baseline):
    by_seed = {}
    for seed in SEEDS:
        batch = [r for r in group if r["seed"] == seed]
        winners = [e for e in batch if e["qualified"]]
        points = [(e["width"], e["metrics"]["area"], e["metrics"]["operating_period_ns"]) for e in winners]
        points += [(24, baseline["area"], baseline["operating_period_ns"])]
        by_seed[str(seed)] = {"widths": [e["width"] for e in batch],
              "raw_emissions": len(batch), "hardware_slots": sum(e["charged_evaluations"] for e in batch),
              "qualified": len(winners), "best_area_including_parent": min(p[1] for p in points),
              "best_period_including_parent": min(p[2] for p in points),
              "front_including_parent": nondominated(points)}
    return {"by_seed": by_seed, "mean_best_area": statistics.mean(s["best_area_including_parent"] for s in by_seed.values()),
            "mean_best_period": statistics.mean(s["best_period_including_parent"] for s in by_seed.values()),
            "unique_programs": len({r["width"] for r in group}), "distinct_ordered_selection_sequences":
            len({tuple(s["widths"]) for s in by_seed.values()}),
            "raw_programs": len(group), "hardware_slots": sum(r["charged_evaluations"] for r in group),
            "legal": sum(r["legal"] for r in group), "correct": sum(r["correct"] for r in group),
            "qualified": sum(r["qualified"] for r in group)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--probe", type=Path, required=True)
    p.add_argument("--gnn", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    probe_file = args.probe.resolve() / "result.json"
    gnn_file = args.gnn.resolve() / "result.json"
    probe, gnn = read(probe_file), read(gnn_file)
    if (gnn["probe"] != ref(probe_file) or gnn["protocol"] != ref(HERE / "search-protocol.md") or
            gnn["status"] != "scored_without_new_hardware_measurements" or probe["status"] != "complete"):
        raise ValueError("Prospective scores are not pinned to this search")
    checked(gnn["head"])
    checked(probe["held_out_head"])
    qualification = HERE.parent / "uart-qualification-v1/result.json"
    baseline = read(qualification)["designs"]["lite"]
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "evaluations").mkdir()
    scores = {"gnn_ranked_edits": {w: gnn["scores"][str(w)][0] for w in DOMAIN},
              "transformer_ranked_edits": {w: probe["candidates"][str(w)]["objective_scores"][0] for w in DOMAIN}}
    for w in DOMAIN:
        if compile_edit(emit(w)) != checked(probe["candidates"][str(w)]["wrapper"]).read_text():
            raise ValueError("Typed decoder output differs from predeclared candidate graph")
    spec = {"driver": ref(Path(__file__)), "evaluator": ref(HERE / "evaluate_width.py"), "protocol": ref(HERE / "search-protocol.md"),
            "hardware_proof_driver": ref(HERE / "prove.py"), "workload_driver": ref(HERE / "workload.py"), "seeds": SEEDS,
            "logical_evaluation_budget_per_method_seed": SLOTS, "shared_raw_candidate_menu": list(DOMAIN),
            "emitted_raw_program_budget_per_method_seed": SLOTS, "parent": ref(qualification), "gnn": ref(gnn_file),
            "transformer_and_shared_graphs": ref(probe_file), "area_scores_before_candidate_eda": scores, "methods": METHODS}
    save(out / "frozen-search.json", spec)
    start = time.monotonic()
    cache = {}
    ledger = []
    for method in METHODS:
        for seed in SEEDS:
            rng = random.Random(seed)
            past = []
            available = list(DOMAIN)
            for slot in range(SLOTS):
                width = select(method, available, past, rng, scores)
                available.remove(width)
                program = emit(width)
                folder = out / "evaluations" / f"width-{width}"
                reused = width in cache
                if not reused:
                    case = evaluate(folder, program, probe["candidates"][str(width)], baseline)
                    cache[width] = case
                    print("new width", width, case["status"], (case.get("metrics") or {}).get("area"), flush=True)
                case = cache[width]
                event = {"method": method, "seed": seed, "slot": slot, "width": width, "program": program,
                         "receipt": ref(folder / "result.json"), "legal": case["typed_legal"], "correct": case["functional_pass"],
                         "qualified": case["timing_qualified"], "metrics": case.get("metrics"), "charged_evaluations": 1,
                         "shared_physical_receipt": reused, "available_arguments_before_emission": len(available)+1}
                ledger.append(event)
                past.append(event)
                with (out / "ledger.jsonl").open("a") as log:
                    log.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
    summaries = {m: report_for([r for r in ledger if r["method"] == m], baseline["metrics"]) for m in METHODS}
    if any((s["raw_programs"], s["hardware_slots"]) != (20, 20) for s in summaries.values()):
        raise ValueError("Unmatched budget")
    for seed in map(str, SEEDS):
        if summaries["uniform"]["by_seed"][seed]["widths"][:2] != summaries["evolutionary"]["by_seed"][seed]["widths"][:2]:
            raise ValueError("Evolutionary and uniform initialization differs")
    points = [(w, c["metrics"]["area"], c["metrics"]["operating_period_ns"]) for w, c in cache.items() if c["timing_qualified"]]
    points.append((24, baseline["metrics"]["area"], baseline["metrics"]["operating_period_ns"]))
    result = {"status": "complete", "protocol": ref(out / "frozen-search.json"), "ledger": ref(out / "ledger.jsonl"),
              "summaries": summaries, "unique_new_physical_campaigns": len(cache), "charged_hardware_slots": len(ledger),
              "parent_metrics": baseline["metrics"], "qualified_measured_front_including_parent": nondominated(points),
              "evaluated_widths": {str(w): ref(out / "evaluations" / f"width-{w}" / "result.json") for w in sorted(cache)},
              "elapsed_seconds": round(time.monotonic()-start, 3),
              "scope": "one held-out family, one narrowing operator; front over the measured widths only",
              "original_matrix_typed_decoder_can_emit_this_edit": False, "native_counter_port": "txuartlite.TIMING_BITS"}
    save(out / "result.json", result)
    print({k: v["mean_best_area"] for k, v in summaries.items()}, flush=True)


if __name__ == "__main__":
    main()
