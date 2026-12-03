"""Reconcile the charged AES ledger, finish the finite menu, and calculate exact baseline expectations."""
import argparse
import itertools
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from statistics import mean

from prepare_menu import HERE, checked, read, ref
from run_search import DOMAIN, POLICIES, next_neighbors, parent_key, proposals, store, worker


def verify_ledger(campaign, seal, period):
    history = {(s,m): [] for s in seal["seeds"] for m in POLICIES}
    seen = {}
    for slot, response_ref in enumerate(campaign["rounds"]):
        response = read(checked(response_ref))
        request = read(checked(response["request"]))
        expected = proposals(slot, seal, history, seen, period)
        if expected != request["proposals"] or request["prior_round_receipts"] != campaign["rounds"][:slot]:
            raise ValueError("A decision did not reproduce from its own prior slots")
        requested = {p["mask"] for p in expected}
        if sorted(requested-seen.keys()) != request["new_physical_masks"] or len(response["responses"]) != len(expected):
            raise ValueError("Invalid hardware budget or unscheduled measurement")
        for decision, returned in zip(expected,response["responses"],strict=True):
            q = returned["physical_receipt"]
            mask = decision["mask"]
            if decision != {k:v for k,v in returned.items() if k != "physical_receipt"} or q != campaign["physical_results"][str(mask)]:
                raise ValueError("A charged proposal was substituted")
            physical = read(checked(q))
            if mask not in seen and physical["request"] != response["request"]:
                raise ValueError("Missing prior charge for fresh hardware")
            seen[mask] = physical
            history[decision["seed"],decision["policy"]].append(mask)
    if campaign["charged_proposals"] != sum(map(len,history.values())) or any(len(v)!=4 for v in history.values()):
        raise ValueError("Unequal budget")
    if len(seen) != campaign["physical_evaluations"] or any(h != campaign["histories"][str(s)][m] for (s,m),h in history.items()):
        raise ValueError("Incomplete campaign history")
    return seen, history


def area_decimal(measure):
    return Fraction(str(measure["metrics"]["area"]))


def best_new(masks, data, period):
    eligible = [m for m in masks if data[m]["qualified"] and data[m]["metrics"]["operating_period_ns"] <= period+1e-12]
    return min(eligible, key=lambda m: (area_decimal(data[m]),m)) if eligible else None


def best(masks, data, period):
    return best_new([0,*masks],data,period)


def pareto(masks, data):
    costs = {m:(v["metrics"]["area"], v["metrics"]["operating_period_ns"]) for m in masks if (v:=data[m])["qualified"]}
    return sorted(m for m,(a,t) in costs.items() if not any((b<a or s<t) and b<=a and s<=t for b,s in costs.values()))


def distributions(data, period):
    results = {}
    for method in ("uniform","evolutionary"):
        counts = defaultdict(Fraction)
        measured_sequences = 0
        if method == "uniform":
            subsets = list(itertools.combinations(DOMAIN,4))
            for subset in subsets:
                counts[area_decimal(data[best(subset,data,period)])] += Fraction(1,len(subsets))
            measured_sequences = len(subsets)
        else:
            for first,second in itertools.permutations(DOMAIN,2):
                initial = [first,second]
                third = next_neighbors(initial,data,period)
                for c in third:
                    fourth = next_neighbors(initial+[c],data,period)
                    for d in fourth:
                        w = Fraction(1,len(DOMAIN)*(len(DOMAIN)-1)*len(third)*len(fourth))
                        counts[area_decimal(data[best(initial+[c,d],data,period)])] += w
                        measured_sequences += 1
        if sum(counts.values()) != 1:
            raise ValueError("Lost probability mass")
        expected = sum(area*prob for area,prob in counts.items())
        results[method] = {"states_enumerated": measured_sequences, "expected_best_area": float(expected),
            "expected_best_area_fraction":str(expected), "best_area_distribution":{str(k):str(v) for k,v in sorted(counts.items())}}
    return results


def study(folder, campaign_path, workers):
    ca = read(campaign_path)
    inputs = read(checked(ca["inputs"]))
    seal_file = checked(inputs["seal"])
    seal = read(seal_file)
    parent = read(checked(inputs["parent"]))["designs"]["rom"]
    period = inputs["period_target_ns"]
    data, history = verify_ledger(ca,seal,period)
    records = {int(k):v for k,v in ca["physical_results"].items()}
    folder.mkdir(parents=True, exist_ok=True)
    for sub in ("evaluations","requests","logs"):
        (folder/sub).mkdir(exist_ok=True)
    missing = sorted(set(DOMAIN)-data.keys())
    census = folder/"requests/uncharged-menu-completion.json"
    store(census, {"phase":"after_completed_matched_search","seal":inputs["seal"],"completed_campaign":ref(campaign_path),
        "charged_slots":0,"proposals":[{"mask":m} for m in missing]})
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for m,item in zip(missing,pool.map(lambda k:worker(folder,seal_file,census,k),missing),strict=True):
            data[m] = item
            records[m] = ref(folder/f"evaluations/mask-{m:02d}/result.json")
    base = parent["metrics"]
    data[0] = {"qualified":True,"metrics":{"area":base["mapped_area_library_units_after_buffer_repair"],
        "operating_period_ns":period, "estimated_min_period_ns":base["minimum_period_ns"],
        "latency_cycles":base["mean_latency_cycles"],"initiation_interval_cycles":base["mean_initiation_interval_cycles"],
        "latency_ns":base["mean_latency_ns"], "blocks_per_second":base["mean_sustained_operations_per_second"],
        "cells":parent["area_metrics"]["cells"], "flip_flops": parent["area_metrics"]["flip_flops"]}}
    summaries = {}
    for method in POLICIES:
        seeds = {}
        totals = Counter()
        for seed in seal["seeds"]:
            masks = history[seed,method]
            winner = best(masks,data,period)
            new = best_new(masks,data,period)
            z = Counter({"charged":len(masks), "legal":sum(data[k]["legal"] for k in masks),
                "correct":sum(data[k]["correct"] for k in masks),"qualified":sum(data[k]["qualified"] for k in masks),
                "within_clock":sum(parent_key(k,data[k],period)[0] == 0 for k in masks)})
            totals.update(z)
            seeds[str(seed)] = {"proposals":masks,"rates":dict(z),"best_including_incumbent":winner,
                "best_eligible_edit":new,"best_metrics":data[winner]["metrics"],"pareto":pareto([0,*masks],data)}
        summaries[method] = {"by_seed":seeds,"slots":dict(totals),"distinct_orders":len({tuple(s["proposals"]) for s in seeds.values()}),
            "mean_best_area":mean(s["best_metrics"]["area"] for s in seeds.values()),
            "mean_best_period_ns":mean(s["best_metrics"]["operating_period_ns"] for s in seeds.values())}
    exact = distributions(data,period)
    for method in ("algebra","operators","gnn","transformer","imitation"):
        w = best(seal["orders"][method],data,period)
        threshold = area_decimal(data[w])
        chances = {}
        for base_method, dist in exact.items():
            freq = {Fraction(k):Fraction(p) for k,p in dist["best_area_distribution"].items()}
            chances[base_method] = {rel:str(sum((p for k,p in freq.items() if cmp(threshold,k)),Fraction(0)))
                                    for rel,cmp in (("win",lambda x,y:x<y),("tie",lambda x,y:x==y),("loss",lambda x,y:x>y))}
        summaries[method]["exact_area_comparison"] = chances
    valid = [k for k in DOMAIN if data[k]["qualified"]]
    all_front = pareto([0,*DOMAIN],data)
    all_best = best(DOMAIN,data,period)
    store(folder/"result.json", {"status":"complete","driver":ref(Path(__file__)), "campaign":ref(campaign_path),
        "incumbent":inputs["parent"],"incumbent_metrics": data[0]["metrics"],"primary_period_ns":period,
        "physical_results":{str(k):records[k] for k in DOMAIN},"qualified_masks":valid,
        "candidates":{str(k):{"status": data[k]["status"],"metrics":data[k]["metrics"]} for k in DOMAIN},
        "post_search_masks":missing,"charged_decisions":ca["charged_proposals"],"budget_per_policy_seed":4,
        "summaries":summaries,"exact":exact,"pareto_including_incumbent":all_front,"best_complete_menu":all_best,
        "best_eligible_new":best_new(DOMAIN,data,period),"status_counts":dict(Counter(data[k]["status"] for k in DOMAIN))})
    print("qualified",len(valid),"front",all_front,"best",all_best,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--campaign",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,choices=(1,2,3),default=3)
    a = p.parse_args()
    study(a.out.resolve(),a.campaign.resolve(),a.workers)
