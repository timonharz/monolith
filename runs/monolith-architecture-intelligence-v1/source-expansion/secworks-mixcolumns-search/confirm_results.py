"""Reproduce the exact baseline probabilities by a second formulation and rerun the selected physical results."""
import argparse
import itertools
import math
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

from prepare_menu import HERE, checked, read, ref
from replay_dividers import graph_text
from run_search import store, worker


def independent_distributions(study):
    domain = list(range(1,16))
    limit = study["primary_period_ns"]
    parent = Fraction(str(study["incumbent_metrics"]["area"]))
    data = {int(k):v for k,v in study["candidates"].items()}
    def priority(k):
        r = data[k]
        if r["status"]!="qualified":
            return (2,0,0,k)
        p,a = r["metrics"]["operating_period_ns"],r["metrics"]["area"]
        return (0,0,a,k) if p<=limit+1e-12 else (1,p,a,k)
    def costs(k):
        return min(parent,Fraction(str(data[k]["metrics"]["area"]))) if priority(k)[0]==0 else parent
    counts = Counter(costs(k) for k in domain)
    uniform, draws, remaining = {}, math.comb(15,4), 15
    for area,n in sorted(counts.items()):
        diff = math.comb(remaining,4)-math.comb(remaining-n,4)
        if diff:
            uniform[str(area)] = str(Fraction(diff,draws))
        remaining -= n
    states = {pair:Fraction(1,105) for pair in itertools.combinations(domain,2)}
    for _ in range(2):
        following = defaultdict(Fraction)
        for held,prob in states.items():
            choices = []
            for leader in sorted(held,key=priority):
                choices = [k for k in domain if k not in held and k in {leader^(1<<b) for b in range(4)}]
                if choices:
                    break
            if not choices:
                choices = [k for k in domain if k not in held]
            for k in choices:
                following[tuple(sorted((*held,k)))] += prob/len(choices)
        states = following
    evo = defaultdict(Fraction)
    for held,p in states.items():
        evo[min(map(costs,held))] += p
    return {"uniform":uniform,"evolutionary":{str(k):str(v) for k,v in evo.items()}},len(states)


def confirm(study_file, out):
    study = read(study_file)
    ca = read(checked(study["campaign"]))
    args = read(checked(ca["inputs"]))
    seal = checked(args["seal"])
    computed, n = independent_distributions(study)
    for method, dist in computed.items():
        if dist != study["exact"][method]["best_area_distribution"]:
            raise ValueError(f"{method} probability distributions disagree")
    valid = study["qualified_masks"]
    targets = {"full_menu_primary":study["best_complete_menu"],"fastest_qualified_edit":min(valid,key=lambda k:(
        study["candidates"][str(k)]["metrics"]["operating_period_ns"],k)),
        "imitation_best_eligible_edit":next(iter(study["summaries"]["imitation"]["by_seed"].values()))["best_eligible_edit"]}
    chosen = sorted(set(k for k in targets.values() if k))
    out.mkdir(parents=True,exist_ok=True)
    for sub in ("evaluations","requests","logs"):
        (out/sub).mkdir(exist_ok=True)
    request = out/"requests/uncharged-confirmation.json"
    store(request,{"seal":args["seal"],"phase":"post_search_confirmation","analysis":ref(study_file),"charged_slots":0,
          "selection":targets,"proposals":[{"mask":k} for k in chosen]})
    replays = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for k,r in zip(chosen,pool.map(lambda m:worker(out,seal,request,m),chosen),strict=True):
            old_ref = study["physical_results"][str(k)]
            old = read(checked(old_ref))
            if not r["qualified"] or old["metrics"]!=r["metrics"] or old["program"]!=r["program"]:
                raise ValueError(f"Different hardware result in confirmation for mask {k}")
            fields = ("raw","netlist")
            for field in fields:
                if old["design"][field]["sha256"] != r["design"][field]["sha256"]:
                    raise ValueError(f"Different {field} in confirmation")
            for kind in ("source_model","mapped_model"):
                if graph_text(old["design"],kind) != graph_text(r["design"],kind):
                    raise ValueError(f"Different circuit after input-path normalization for {kind}")
            if old["verified_waveform"]["sha256"]!=r["verified_waveform"]["sha256"]:
                raise ValueError("Different ciphertext or transaction timing")
            replays[str(k)] = {"primary":old_ref,"confirmation":ref(out/f"evaluations/mask-{k:02d}/result.json"),
                "byte_identical_maps":list(fields),"path_normalized_identical_models":["source_model","mapped_model"],
                "identical_metrics":list(r["metrics"]),"waveform_sha256":r["verified_waveform"]["sha256"]}
    store(out/"result.json",{"status":"passed","driver":ref(Path(__file__)),"study":ref(study_file),
        "uncharged_requests":ref(request),"matched_replays":replays,"matched_probability_distributions":computed,
        "evolutionary_final_unordered_states":n})
    print("confirmed physical designs",chosen,"and both exact distributions",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    confirm(a.study.resolve(),a.out.resolve())
