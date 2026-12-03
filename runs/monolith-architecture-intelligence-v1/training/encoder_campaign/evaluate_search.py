"""Charge matched proposals, then independently verify real hardware receipts."""
import json
import math
import random
import subprocess
import sys
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path
from common import RUN, HERE, checked, read, ref, save
SEARCH = RUN / "source-expansion/sha3-theta-search"
sys.path.insert(0, str(SEARCH))
from verify_outcome import verify_outcome
from run_campaign_v2 import evolutionary
from analyze_campaign import pareto, hypervolume
from train_ppa import metrics

ARMS = ("uniform", "evolutionary", "operators", "logic_cost", "gnn", "A", "B", "C", "D", "D_decoder")
SEEDS = (11, 23, 37)


def main():
    seal_path = RUN / "search/encoder-trained-policies-v1/sealed.json"; seal = read(seal_path)
    if seal["status"] != "sealed_before_physical_evaluation" or seal["new_campaign_candidate_ppa_reads"] != 0:
        raise ValueError("Training policies are not sealed")
    for seed, arms in seal["checkpoints"].items():
        for cp in arms.values(): checked(cp)
    out = RUN / "search/encoder-trained-matched-v1"; out.mkdir(parents=True, exist_ok=False)
    (out / "requests").mkdir(); (out / "new-evaluations").mkdir()
    parent = read(checked(seal["parent"])); source = read(checked(seal["source_menu"]))
    constraints = read(checked(parent["timing"]))["constraints"]
    verified_refs = set(); counters = Counter(verify_outcome(parent, source, constraints, verified_refs))
    cached = {0: {"receipt": seal["parent"], "evaluation": parent, "historical": True}}
    histories = {(seed, arm): [] for seed in SEEDS for arm in ARMS}; ledger = []; started = time.monotonic()
    campaign = {"status": "started", "driver": ref(Path(__file__)), "sealed_policies": ref(seal_path), "protocol": ref(HERE / "search_protocol.md"),
        "arms": list(ARMS), "seeds": list(SEEDS), "raw_slots_per_arm_seed": 4, "total_slots": 120,
        "scope": "Development replay with matched raw proposals; prior hardware results already inspected before this milestone"}
    save(out / "campaign.json", campaign)
    for step in range(4):
        for seed in SEEDS:
            for arm in ARMS:
                own = histories[seed, arm]; choices = seal["initial_choices"][str(seed)]
                mask = evolutionary(seed, step, choices["evolutionary_initial"], own, parent) if arm == "evolutionary" else choices[arm][step]
                request = {"mask": mask, "arm": arm, "seed": seed, "raw_slot": step + 1, "raw_slot_charged": True,
                    "sealed_policies": ref(seal_path), "common_parent": seal["parent"], "own_prior_results": [v["receipt"] for v in own]}
                request_path = out / "requests" / f"{step + 1}-{seed}-{arm}.json"; save(request_path, request)
                reuse = mask in cached
                if not reuse:
                    historical = RUN / f"search/sha3-theta-matched-v1/evaluations/mask-{mask:02d}/result.json"
                    if historical.exists():
                        receipt = ref(historical); value = read(checked(receipt)); history = True
                    else:
                        folder = out / "new-evaluations" / f"mask-{mask:02d}"
                        log_path = out / f"evaluate-{mask:02d}.log"
                        with log_path.open("w") as stream:
                            job = subprocess.run([sys.executable, str(SEARCH / "measure_v4.py"), "--mask", str(mask), "--out", str(folder),
                                "--seal", str(seal_path), "--request", str(request_path)], stdout=stream, stderr=subprocess.STDOUT, timeout=900)
                        if not (folder / "result.json").exists(): raise RuntimeError(f"Hardware evaluation failed before receipt: {mask}, returncode={job.returncode}")
                        receipt = ref(folder / "result.json"); value = read(checked(receipt)); history = False
                    if value["status"] == "qualified": counters.update(verify_outcome(value, source, constraints, verified_refs))
                    cached[mask] = {"receipt": receipt, "evaluation": value, "historical": history}
                row = {**request, "round": step + 1, "request": ref(request_path), "receipt": cached[mask]["receipt"],
                    "cache_hit": reuse, "historical_hardware_receipt": cached[mask]["historical"], "evaluation": cached[mask]["evaluation"]}
                own.append(row); ledger.append(row)
                save(out / "progress.json", {"charged_slots": len(ledger), "ledger": ledger, "evaluations": {str(k): v for k, v in cached.items()}})
        print("Completed matched round", step + 1, "charged slots", len(ledger), flush=True)
    data = {k: v["evaluation"] for k, v in cached.items()}; summaries = {}
    for arm in ARMS:
        by_seed = {}
        for seed in SEEDS:
            values = histories[seed, arm]; masks = [v["mask"] for v in values]
            hv = hypervolume(masks, data); eligible = [k for k in set([0, *masks]) if data[k]["status"] == "qualified"]
            by_seed[str(seed)] = {"proposals": masks, "hypervolume": float(hv), "hypervolume_exact": str(hv),
                "pareto": pareto([0, *masks], data), "legal_rate": sum(0 <= k < 32 for k in masks) / 4,
                "correct_rate": sum(bool(data[k].get("functional_pass")) for k in masks) / 4,
                "qualified_rate": sum(data[k]["status"] == "qualified" for k in masks) / 4,
                "best_area": min(data[k]["metrics"]["area"] for k in eligible),
                "best_period": min(data[k]["metrics"]["operating_period_ns"] for k in eligible),
                "maximum_rounds_per_second": max(data[k]["metrics"]["rounds_per_second"] for k in eligible),
                "latency_cycles": 1, "initiation_interval_cycles": 1,
                "duplicate_slots": len(masks) - len(set(masks)), "parent_slots": masks.count(0)}
        hvs = [v["hypervolume"] for v in by_seed.values()]
        summaries[arm] = {"by_seed": by_seed, "mean_hypervolume": sum(hvs) / len(hvs), "range": [min(hvs), max(hvs)]}
    comparisons = {}
    for arm in ARMS:
        comparisons[arm] = {}
        for baseline in ("uniform", "evolutionary", "operators", "logic_cost"):
            counts = Counter()
            for seed in SEEDS:
                a = Fraction(summaries[arm]["by_seed"][str(seed)]["hypervolume_exact"])
                b = Fraction(summaries[baseline]["by_seed"][str(seed)]["hypervolume_exact"])
                counts["win" if a > b else "loss" if a < b else "tie"] += 1
            comparisons[arm][baseline] = dict(counts)
    # Post-hoc prediction diagnostics: read all 26 historically qualified menu
    # outcomes only AFTER the charged search is complete. These are not added
    # to any arm's four-slot frontier or fed back into a model.
    diagnostic = {}; diagnostic_data = {}
    for file in sorted((RUN / "search/sha3-theta-matched-v1/evaluations").glob("mask-*/result.json")):
        value = read(file)
        if value["status"] == "qualified":
            verify_outcome(value, source, constraints, verified_refs); diagnostic_data[value["mask"]] = value
    for mask, item in cached.items():
        if mask and item["evaluation"]["status"] == "qualified": diagnostic_data[mask] = item["evaluation"]
    diagnostic_masks = sorted(diagnostic_data)
    examples = []
    for mask in diagnostic_masks:
        p = diagnostic_data[mask]["metrics"]; base = parent["metrics"]
        target = [math.log(p["area"] / base["area"]), math.log(p["operating_period_ns"] / base["operating_period_ns"]), 0., math.log(p["rounds_per_second"] / base["rounds_per_second"]), None]
        v = target[:2]; relation = 0 if all(x <= 0 for x in v) and any(x < 0 for x in v) else 2 if all(x >= 0 for x in v) and any(x > 0 for x in v) else 1
        examples.append({"id": str(mask), "parent": "sha3", "target": target, "timing_feasible": v[1] <= 0, "pareto_class": relation})
    for seed in SEEDS:
        diagnostic[str(seed)] = {}
        for arm in ("A", "gnn", "B", "C", "D"):
            values = [seal["scores"][str(seed)][arm][str(k)] for k in diagnostic_masks]
            if arm in {"A", "gnn"}:
                # Only original area/period/feasibility heads exist. Mask the
                # unsupported targets, and do not claim Pareto-head calibration.
                local_examples = [{**e, "target": [e["target"][0], e["target"][1], None, None, None]} for e in examples]
                values = [[v[0], v[1], 0., 0., 0., v[2], 0., 1., 0.] for v in values]
                m = metrics(local_examples, values); m["pareto_class_accuracy"] = None
            else: m = metrics(examples, values)
            diagnostic[str(seed)][arm] = m
    result = {**campaign, "status": "completed_matched_development_search", "raw_slots": len(ledger), "ledger": ledger,
        "evaluations": {str(k): v for k, v in cached.items()}, "summaries": summaries, "paired_comparisons": comparisons,
        "observed_search_frontier": pareto(list(data), data), "posthoc_prediction_metrics": diagnostic,
        "posthoc_masks": diagnostic_masks, "posthoc_scope": "Previously measured development-menu subset, selection-biased; excluded from search budgets and model selection",
        "new_physical_evaluations": sum(not v["historical"] for v in cached.values()), "distinct_charged_designs": len(cached) - 1,
        "verification_counts_for_charged_designs": dict(counters), "verified_file_refs": len(verified_refs),
        "new_physical_runtime_seconds": sum(v["evaluation"].get("runtime_seconds", 0) for v in cached.values() if not v["historical"]),
        "elapsed_seconds": time.monotonic() - started, "frozen_checkpoint_hashes_rechecked": True}
    for arms in seal["checkpoints"].values():
        for cp in arms.values(): checked(cp)
    save(out / "result.json", result)
    print("Completed", len(ledger), "charged proposals; learned performance", {k: summaries[k]["mean_hypervolume"] for k in ARMS}, flush=True)


if __name__ == "__main__": main()
