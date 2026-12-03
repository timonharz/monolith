"""Debit and qualify the prespecified CRC search on the independent Forencich-held-out fold."""
import argparse
import json
import random
import statistics
import time
from pathlib import Path
from edits import DOMAIN, HERE, checked, emit, key, ref, save
from physical import evaluate

SEEDS = (11, 23, 37, 53, 71)
METHODS = ("uniform", "evolutionary", "gnn", "transformer", "balanced", "source_complexity")


def read(path):
    return json.loads(path.read_text())


def choose(method, available, past, candidates, rng):
    if method in ("gnn", "transformer"):
        return min(available, key=lambda c: (-candidates[key(c)][method + "_scores"][0], c))
    if method == "balanced":
        return min(available, key=lambda c: (abs(c[0]-4), c))
    if method == "source_complexity":
        return min(available, key=lambda c: (candidates[key(c)]["source_operators"], abs(c[0]-4), c))
    if method == "evolutionary" and len(past) >= 2:
        viable = [r for r in past if r["qualified"]]
        if viable:
            elite = min(viable, key=lambda e: (e["metrics"]["area"], e["choice"]))["choice"]
            options = [c for c in available if sum(a != b for a, b in zip(c, elite)) == 1 and abs(c[0] - elite[0]) <= 1]
            if options:
                return rng.choice(options)
    return rng.choice(available)


def pareto(points):
    return sorted(k for k, a, p in points
                  if not any(x <= a and y <= p and (x < a or y < p) for _, x, y in points))


def summarize(events, base):
    by_seed = {}
    for seed in SEEDS:
        selected = [e for e in events if e["seed"] == seed]
        fresh = [(e["id"], e["metrics"]["area"], e["metrics"]["operating_period_ns"]) for e in selected if e["qualified"]]
        combined = base + fresh
        by_seed[str(seed)] = {"ids": [e["id"] for e in selected], "qualified": len(fresh),
              "new_best_area": min((x[1] for x in fresh), default=None), "new_best_period": min((x[2] for x in fresh), default=None),
              "best_area": min(x[1] for x in combined), "best_period": min(x[2] for x in combined),
              "pareto_including_incumbents": pareto(combined)}
    return {"by_seed": by_seed, "mean_best_area": statistics.mean(s["best_area"] for s in by_seed.values()),
            "mean_best_period": statistics.mean(s["best_period"] for s in by_seed.values()),
            "raw": len(events), "charged": sum(e["charged"] for e in events), "legal": sum(e["legal"] for e in events),
            "correct": sum(e["correct"] for e in events), "qualified": sum(e["qualified"] for e in events),
            "unique_programs": len({e["id"] for e in events}), "distinct_sequences": len({tuple(s["ids"]) for s in by_seed.values()})}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    score_file = a.scores.resolve() / "result.json"
    s = read(score_file)
    if s["status"] != "complete_before_partition_eda" or s["protocol"] != ref(HERE / "protocol.md"):
        raise ValueError("Unpinned scores or study protocol")
    cert = read(checked(s["source_preflight"]))
    if set(s["candidates"]) != {key(c) for c in DOMAIN} or set(cert["candidates"]) != set(s["candidates"]):
        raise ValueError("Source menu is incomplete")
    root = HERE.parents[1]
    parent_file = HERE.parent / "crc32-qualification-v4/result.json"
    incumbents = read(parent_file)["candidates"]
    base = []
    for style, cand in incumbents.items():
        synth = read(checked(cand["synthesis"]))
        t = read(checked(cand["timing"]))
        base.append((style, synth["metrics"]["cell_area_library_units"], t["metrics"]["operating_period_ns"]))
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "evaluations").mkdir()
    config = {"protocol": ref(HERE / "protocol.md"), "driver": ref(Path(__file__)), "evaluator": ref(HERE / "physical.py"),
              "grammar": ref(HERE / "edits.py"), "source_preflight": s["source_preflight"], "scores": ref(score_file),
              "gnn_readout": s["matched_gnn_readout"], "encoder_and_transformer_readout": s["frozen_models"],
              "incumbent_receipt": ref(parent_file), "incumbents": base, "charged_evaluations_per_method_seed": 4,
              "emitted_raw_programs_per_method_seed": 4, "shared_raw_candidate_menu": list(s["candidates"]),
              "seeds": SEEDS, "methods": METHODS}
    save(out / "frozen-search.json", config)
    start = time.monotonic()
    cache, ledger = {}, []
    for method in METHODS:
        for seed in SEEDS:
            rng = random.Random(seed)
            available, past = list(DOMAIN), []
            for slot in range(4):
                c = choose(method, available, past, s["candidates"], rng)
                available.remove(c)
                k = key(c)
                folder = out / "evaluations" / k
                reused = k in cache
                if not reused:
                    case = evaluate(folder, c, s["candidates"][k], cert["candidates"][k], t)
                    cache[k] = case
                    print(k, case["status"], case.get("metrics", {}).get("area"), case.get("reason", ""), flush=True)
                case = cache[k]
                event = {"method": method, "seed": seed, "slot": slot, "id": k, "choice": c,
                         "program": emit(c), "receipt": ref(folder / "result.json"), "charged": 1, "cache_hit": reused,
                         "legal": case["legal"], "correct": case["correct"], "qualified": case["qualified"], "metrics": case.get("metrics")}
                ledger.append(event)
                past.append(event)
                with (out / "ledger.jsonl").open("a") as log:
                    log.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
    summary = {m: summarize([e for e in ledger if e["method"] == m], base) for m in METHODS}
    if any((v["raw"], v["charged"]) != (20, 20) for v in summary.values()):
        raise ValueError("Budget mismatch")
    points = base + [(k, c["metrics"]["area"], c["metrics"]["operating_period_ns"]) for k, c in cache.items() if c["qualified"]]
    save(out / "result.json", {"status": "complete", "protocol": ref(out / "frozen-search.json"), "ledger": ref(out / "ledger.jsonl"),
         "summaries": summary, "incumbents": base, "pareto_measured_including_incumbents": pareto(points),
         "charged_hardware_slots": len(ledger), "unique_new_physical_campaigns": len(cache),
         "evaluations": {k: ref(out / "evaluations" / k / "result.json") for k in sorted(cache)},
         "elapsed_seconds": round(time.monotonic()-start, 3), "physical_scope": "qualified Nangate45 pre-layout only"})
    print({k: v["mean_best_area"] for k, v in summary.items()}, flush=True)


if __name__ == "__main__":
    main()
