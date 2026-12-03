"""Compare independent CRC hardware runs and a native replay of all proposal scores."""
import argparse
import json
from pathlib import Path

from audit import read, require
from edits import DOMAIN, checked, key, ref, save


def decisions(job):
    events = [json.loads(line) for line in checked(job["ledger"]).read_text().splitlines()]
    # Receipt paths and elapsed time change in separate hardware campaigns.
    return [{k: v for k, v in e.items() if k != "receipt"} for e in events]


def compare_scores(original, repeat):
    scores = [read(checked(r)) for r in (original, repeat)]
    source = [read(checked(s["source_preflight"])) for s in scores]
    ids = {key(candidate) for candidate in DOMAIN}
    for s, cert in zip(scores, source):
        require(s["status"] == "complete_before_partition_eda" and s["mps_device"] == "mps"
                and s["fallback"] == "0" and s["new_partition_physical_measurements"] == 0, "Invalid native score input")
        require(set(s["candidates"]) == set(cert["candidates"]) == ids and cert["status"] == "complete_source_only",
                "Incomplete source menu")
        require(cert["swapped_order"]["algebraic_check"] == "rejected"
                and cert["swapped_order"]["simulation"]["status"] == "counterexample", "Mutation unexpectedly passed")
        for weight in [*s["frozen_models"], s["matched_gnn_readout"]]:
            checked(weight)
    for field in ("driver", "protocol", "frozen_models", "training_pair_ids", "gnn_optimizer_updates", "calibrated_parent_tensors"):
        require(scores[0][field] == scores[1][field], f"Different fit configuration: {field}")
    delta = {"gnn_scores": 0.0, "transformer_scores": 0.0}
    count = 0
    for variant in sorted(ids):
        cases = [read(checked(c["candidates"][variant])) for c in source]
        require(cases[0]["algebraic_certificate"] == cases[1]["algebraic_certificate"]
                and cases[0]["algebraic_certificate"]["status"] == "proved", "Different source proof")
        source_hashes = [[ref(checked(f))["sha256"] for f in c["sources"]] for c in cases]
        require(source_hashes[0] == source_hashes[1], "Different emitted source bytes")
        left, right = [s["candidates"][variant] for s in scores]
        for field in ("program", "source_operators", "transformer_input"):
            require(left[field] == right[field], f"Changed proposal inputs: {variant}")
        for field in delta:
            require(len(left[field]) == len(right[field]) == 5, "Wrong number of objectives")
            for a, b in zip(left[field], right[field]):
                delta[field] = max(delta[field], abs(a-b))
                count += 1
    for field in delta:
        orders = [sorted(ids, key=lambda v: (-s["candidates"][v][field][0], v)) for s in scores]
        require(orders[0] == orders[1] and delta[field] <= 1e-5, "Replayed proposal scores changed")
    return {"source_programs": len(ids), "objective_scores_compared": count,
            "maximum_absolute_score_difference": delta, "area_rankings_identical": True}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("first", "second", "score-replay", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    paths = [root.resolve() / "result.json" for root in (a.first, a.second)]
    require(paths[0] != paths[1], "A replay must be a separate campaign")
    jobs = [read(path) for path in paths]
    audits = []
    for path in paths:
        receipt = path.parent / "independent-audit.json"
        audit = read(receipt)
        require(audit["status"] == "passed" and audit["campaign"] == ref(path), "Missing independent audit")
        audits.append(ref(receipt))
    require(jobs[0]["summaries"] == jobs[1]["summaries"] and decisions(jobs[0]) == decisions(jobs[1]),
            "Changed decisions, budgets or recorded hardware outcomes")
    require(jobs[0]["evaluations"].keys() == jobs[1]["evaluations"].keys()
            and jobs[0]["pareto_measured_including_incumbents"] == jobs[1]["pareto_measured_including_incumbents"],
            "Changed measured menu or frontier")
    for variant in jobs[0]["evaluations"]:
        left, right = [read(checked(j["evaluations"][variant])) for j in jobs]
        for field in ("status", "correct", "qualified", "metrics", "program"):
            require(left.get(field) == right.get(field), f"Candidate replay differs: {variant} {field}")
        if left["qualified"]:
            require(ref(checked(left["mapped_netlist"]))["sha256"] == ref(checked(right["mapped_netlist"]))["sha256"],
                    f"Final netlist changed: {variant}")
    frozen = [read(checked(j["protocol"])) for j in jobs]
    repeat = ref(a.score_replay.resolve() / "result.json")
    require(frozen[0]["scores"] != repeat, "A fresh MPS score run is required")
    # The hardware replay can consume either the original sealed rankings or the fresh scores.
    require(frozen[1]["scores"] in (frozen[0]["scores"], repeat), "Hardware replay used unrelated rankings")
    numerical = compare_scores(frozen[0]["scores"], repeat)
    report = {"status": "passed", "driver": ref(Path(__file__)), "campaigns": [ref(f) for f in paths],
              "audits": audits, "score_runs": [frozen[0]["scores"], repeat], "score_replay": numerical,
              "matched_charged_decisions": len(decisions(jobs[0])),
              "matched_netlists_and_complete_measurements": sum(read(checked(v))["qualified"] for v in jobs[0]["evaluations"].values())}
    save(a.out, report)
    print(report["matched_charged_decisions"], "matched hardware decisions,", numerical["objective_scores_compared"], "score comparisons")


if __name__ == "__main__":
    main()
