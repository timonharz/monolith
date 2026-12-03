"""Charge four prospective proposals per policy and seed, sharing only immutable physical receipts."""
import argparse
import fcntl
import itertools
import json
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from prepare_menu import HERE, checked, read, ref

DOMAIN = tuple(range(1,16))
POLICIES = ("uniform","evolutionary","algebra","operators","gnn","transformer","imitation")


def store(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Sealed record differs at {path}")
        return
    temp = path.with_suffix(".writing")
    with temp.open("x") as f:
        json.dump(value, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    temp.rename(path)


def parent_key(mask, result, period):
    m = result["metrics"]
    if not result["qualified"]:
        return 2, 0, 0, mask
    if m["operating_period_ns"] <= period + 1e-12:
        return 0, 0, m["area"], mask
    return 1, m["operating_period_ns"]-period, m["area"], mask


def next_neighbors(seen, evidence, period):
    for best in sorted(seen, key=lambda k: parent_key(k, evidence[k], period)):
        adj = sorted(k for k in DOMAIN if k not in seen and (k ^ best).bit_count() == 1)
        if adj:
            return adj
    return sorted(set(DOMAIN)-set(seen))


def proposals(slot, seal, history, evidence, period):
    proposals = []
    for seed, method in itertools.product(seal["seeds"], POLICIES):
        rng = random.Random(seed)
        old = history[seed,method]
        if method == "uniform":
            mask = rng.sample(DOMAIN,4)[slot]
        elif method == "evolutionary":
            initial = rng.sample(DOMAIN,2)
            if slot < 2:
                mask = initial[slot]
            else:
                observed = initial.copy()
                if observed != old[:2]:
                    raise ValueError("Changed evolutionary founders")
                for j in range(2,slot+1):
                    mask = rng.choice(next_neighbors(observed, evidence, period))
                    if j < slot and mask != old[j]:
                        raise ValueError("Adaptive path differs from its logged observations")
                    observed.append(mask)
        else:
            mask = seal["orders"][method][slot]
        proposals.append({"policy":method, "seed":seed, "slot":slot+1, "mask":mask,
                          "prior_own_observations": old.copy() if method == "evolutionary" else []})
    return proposals


def worker(folder, seal_file, request_file, mask):
    dest = folder/f"evaluations/mask-{mask:02d}"
    result = dest/"result.json"
    if not result.exists():
        if dest.exists():
            raise RuntimeError(f"Incomplete evaluation requires inspection at {dest}")
        log = folder/f"logs/mask-{mask:02d}.log"
        with log.open("x") as stream:
            subprocess.run([sys.executable, HERE/"measure_edit.py", "--mask", str(mask), "--out", dest, "--seal", seal_file,
                            "--request",request_file], stdout=stream, stderr=subprocess.STDOUT, check=True)
    record = read(result)
    if record["mask"] != mask or record["seal"] != ref(seal_file) or record["request"] != ref(request_file):
        raise ValueError("Worker result is not bound to its first charged request")
    print(f"mask {mask:02d} {record['status']}", flush=True)
    return record


def run(folder, seal_path, repeat_path, threads):
    seal = read(seal_path)
    repeat = read(repeat_path)
    for field in ("orders", "seeds", "targets", "prefixes", "budget", "fit_updates", "frozen_models", "fold"):
        if seal[field] != repeat[field]:
            raise ValueError("Independent MPS replay disagrees on "+field)
    for key in seal["candidates"]:
        for field in ("gnn", "transformer", "imitation_probability", "input_tensor_sha256", "operators", "source", "program"):
            if seal["candidates"][key][field] != repeat["candidates"][key][field]:
                raise ValueError("Held-out replay scores differ")
    if seal["budget"] != 4 or seal["status"] != "policies_frozen_before_candidate_synthesis":
        raise ValueError("No matching policy freeze")
    menu = read(checked(seal["source_menu"]))
    parent = read(checked(menu["parent"]))["designs"]["rom"]["metrics"]
    period = parent["operating_period_ns"]
    folder.mkdir(parents=True, exist_ok=True)
    for sub in ("evaluations","requests","logs"):
        (folder/sub).mkdir(exist_ok=True)
    history = {(s,m): [] for s in seal["seeds"] for m in POLICIES}
    evidence, requests = {}, []
    with (folder/"campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        inputs = {"seal":ref(seal_path), "seal_replay":ref(repeat_path), "driver":ref(Path(__file__)),
                  "worker":ref(HERE/"measure_edit.py"), "source_menu":seal["source_menu"], "parent":menu["parent"],
                  "period_target_ns":period, "policies":list(POLICIES), "workers":threads}
        store(folder/"inputs.json", inputs)
        for slot in range(4):
            batch = proposals(slot, seal, history, evidence, period)
            request = folder/f"requests/slot-{slot+1}.json"
            new = sorted({p["mask"] for p in batch}-evidence.keys())
            store(request, {"slot":slot+1, "seal":ref(seal_path), "proposals":batch, "new_physical_masks":new,
                            "prior_round_receipts":requests.copy()})
            print("charged round",slot+1,"new physical masks",new,flush=True)
            with ThreadPoolExecutor(max_workers=threads) as pool:
                completed = pool.map(lambda m:worker(folder, seal_path, request,m), new)
                for mask, item in zip(new, completed, strict=True):
                    evidence[mask] = item
            for p in batch:
                history[p["seed"],p["policy"]].append(p["mask"])
            responses = folder/f"requests/responses-{slot+1}.json"
            store(responses, {"request":ref(request), "responses":[{**p,"physical_receipt":
                ref(folder/f"evaluations/mask-{p['mask']:02d}/result.json")} for p in batch]})
            requests.append(ref(responses))
        store(folder/"result.json", {"status":"matched_search_complete","inputs":ref(folder/"inputs.json"), "rounds":requests,
            "physical_results":{str(k):ref(folder/f"evaluations/mask-{k:02d}/result.json") for k in sorted(evidence)},
            "charged_proposals":sum(map(len,history.values())), "physical_evaluations":len(evidence),
            "histories":{str(s):{m:history[s,m] for m in POLICIES} for s in seal["seeds"]}})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ("out", "seal", "seal-replay"):
        p.add_argument("--"+opt, type=Path, required=True)
    p.add_argument("--workers", type=int, default=3, choices=(1,2,3))
    a = p.parse_args()
    run(a.out.resolve(), a.seal.resolve(), a.seal_replay.resolve(), a.workers)
