"""Recount raw budgets, replay decisions and independently validate each charged hardware label."""
import argparse
import json
import math
import random
import statistics
from pathlib import Path
from inputs import FRAME, HERE, checked, ref, save
from evaluate_width import compile_edit, emit


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_campaign(case, baseline):
    require(case["training_eligible"] is False, "Generated candidate entered source cohort")
    require(checked(case["wrapper"]).read_text() == compile_edit(case["program"]), "Wrong emitted program")
    checked(case["source"])
    checked(case["hierarchy"])
    if case["status"] != "qualified":
        require(not case["timing_qualified"] and bool(case["reason"]), "Unclassified failed job")
        return None
    require(case["functional_pass"] and case["timing_qualified"], "Unqualified hardware labeled")
    for kind in ("source", "mapped", "mutated"):
        pr = read(checked(case["proofs"][kind]))
        require(pr["input_model"] == case["source_model" if kind == "source" else "final_model"], "Wrong formal model")
        checked(pr["input_model"])
        checked(pr["physical"])
        checked(pr["property"])
        checked(pr["invariant"])
        require(set(pr["cases"]) == ({"step"} if kind == "mutated" else {"reset", "step"}), "Missing reset/step check")
        for outcome in pr["cases"].values():
            path = checked(outcome["script"]).parent / outcome["solver"]["log"]
            require(ref(path)["sha256"] == outcome["solver"]["log_sha256"], "Solver log mismatch")
            token = "model found: FAIL!" if kind == "mutated" else "no model found: SUCCESS!"
            require(token in path.read_text(), "Missing specified formal outcome")
            if kind == "mutated":
                checked(outcome["witness"])
        sim = read(checked(case["waveforms"][kind]))
        for pointer in [*sim["inputs"], sim["bench"], sim["vectors"]]:
            checked(pointer)
        p = checked(case["waveforms"][kind]).parent
        for k in ("build", "run"):
            require(ref(p / sim[k]["log"])["sha256"] == sim[k]["log_sha256"], "Simulation log mismatch")
        if kind == "mutated":
            require(sim["status"] == "counterexample" and sim["observed_busy_tx"][1] != sim["expected_busy_tx"][1],
                    "Physical mutation not observed")
        else:
            require(sim["status"] == "passed" and sim["distinct_completed_bytes"] == 256 and sim["observed_recovery_edges"] == [1]
                    and sim["observed_minimum_ii_edges"] == 80 and sim["reset_exercised_after_accept_offsets"] == list(range(1, 81)),
                    "Incomplete waveform coverage")
            if kind == "mapped":
                require(case["netlist"] in sim["inputs"], "Simulated and timed maps differ")
    net = checked(case["netlist"])
    sy = read(checked(case["synthesis"]))
    tm = read(checked(case["timing"]))
    base_tm = read(checked(baseline["timing"]))
    v = tm["verification"]
    require(tm["measurement_status"] == "measured" and tm["constraints"] == base_tm["constraints"]
            and tm["constraints"]["reset_port"] is None, "Wrong STA policy")
    require(v["specification"]["mapped_verilog_sha256"] == ref(net)["sha256"] == sy["output_sha256"]["mapped.v"]
            and v["specification"]["liberty_sha256"] == base_tm["verification"]["specification"]["liberty_sha256"],
            "Final netlist or Liberty mismatch")
    checked_data = Path(v["run_dir"]) / "timing-data.txt"
    require(ref(checked_data)["sha256"] == v["output_sha256"]["timing-data.txt"], "STA data changed")
    require(not any(int(v["timing_data"][n + "_violation_count"]) for n in ("max_slew", "max_capacitance", "max_fanout"))
            and not v["timing_data"]["clock_check_violations"], "Unclosed physical point")
    m = case["metrics"]
    require(m["area"] == sy["metrics"]["cell_area_library_units"] and m["cells"] == sy["metrics"]["cell_count"]
            and m["flip_flops"] == sy["metrics"]["ff_count"], "Incorrect mapped area/resource count")
    for target, key in (("operating_period_ns", "operating_period_ns"), ("estimated_min_period_ns", "estimated_min_period_ns"),
                        ("setup_slack_ns", "verified_setup_slack_ns"), ("hold_slack_ns", "verified_hold_slack_ns")):
        require(m[target] == tm["metrics"][key], "Timing label differs")
    require(min(m["setup_slack_ns"], m["hold_slack_ns"]) >= 0 and m["initiation_interval_cycles"] == m["frame_latency_cycles"] == FRAME,
            "Invalid slack or latency")
    require(m["latency_ns"] == FRAME*m["operating_period_ns"] and math.isclose(m["sustained_bytes_per_second"], 1e9/m["latency_ns"]),
            "Incorrect frame or throughput derivation")
    return m


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--campaign", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    result_file = a.campaign.resolve() / "result.json"
    r = read(result_file)
    config = read(checked(r["protocol"]))
    baseline = read(checked(config["parent"]))["designs"]["lite"]
    for key in ("driver", "evaluator", "protocol", "hardware_proof_driver", "workload_driver", "gnn", "transformer_and_shared_graphs"):
        checked(config[key])
    require(config["protocol"] == ref(HERE / "search-protocol.md"), "Study design changed")
    gnn = read(checked(config["gnn"]))
    probe = read(checked(config["transformer_and_shared_graphs"]))
    candidates = {int(w): read(checked(p)) for w, p in r["evaluated_widths"].items()}
    physical = {w: check_campaign(c, baseline) for w, c in candidates.items()}
    events = [json.loads(l) for l in checked(r["ledger"]).read_text().splitlines()]
    domain = config["shared_raw_candidate_menu"]
    require(domain == list(range(4, 24)) and config["seeds"] == [11, 23, 37, 53, 71], "Domain or seeds changed")
    require(len(events) == 100 and {e["width"] for e in events} == set(physical), "Missing hardware observations")
    per_policy = {}
    from_scratch = [e["width"] for e in events if not e["shared_physical_receipt"]]
    require(sorted(from_scratch) == sorted(candidates), "Incorrect unique tool-run accounting")
    for policy in config["methods"]:
        summary = r["summaries"][policy]
        best_by_seed = []
        for seed in config["seeds"]:
            events_for_seed = [e for e in events if (e["method"], e["seed"]) == (policy, seed)]
            require([e["slot"] for e in events_for_seed] == list(range(4)), "Wrong raw proposal budget")
            hist = []
            rng = random.Random(seed)
            for entry in events_for_seed:
                w = entry["width"]
                available = [n for n in domain if n not in hist]
                require(entry["charged_evaluations"] == 1 and w in available and entry["program"] == emit(w), "Invalid debit")
                if policy == "minimum_width":
                    expected = min(available)
                elif policy.endswith("ranked_edits"):
                    scores = {n: (gnn["scores"][str(n)] if policy.startswith("gnn") else probe["candidates"][str(n)]["objective_scores"])[0] for n in available}
                    best = max(scores.values())
                    expected = rng.choice([n for n in available if scores[n] == best])
                elif policy == "evolutionary" and len(hist) >= 2 and any(physical[n] for n in hist):
                    parent = min((n for n in hist if physical[n]), key=lambda n: (physical[n]["area"], n))
                    siblings = [parent+j for j in (-4, -2, -1, 1, 2, 4) if parent+j in available]
                    expected = rng.choice(siblings or available)
                else:
                    expected = rng.choice(available)
                require(expected == w and entry["receipt"] == r["evaluated_widths"][str(w)]
                        and entry["metrics"] == physical[w], "Inconsistent choice or charged outcome")
                hist.append(w)
            score = min([baseline["metrics"]["area"]] + [physical[w]["area"] for w in hist if physical[w]])
            best_by_seed.append(score)
            require(score == summary["by_seed"][str(seed)]["best_area_including_parent"], "Best-of-budget changed")
        require(summary["raw_programs"] == summary["hardware_slots"] == 20 and statistics.mean(best_by_seed) == summary["mean_best_area"],
                "Budget or area summary disagrees")
        per_policy[policy] = {"raw": 20, "charged": 20, "best_area_per_seed": best_by_seed}
    out = {"status": "passed", "driver": ref(Path(__file__)), "campaign": ref(result_file),
           "distinct_hardware_receipts": len(candidates), "qualified_widths": sorted(w for w, m in physical.items() if m),
           "matched_policies": per_policy, "verified_decisions": len(events),
           "all_decisions_match_prespecified_policies": True}
    save(a.out, out)
    print("verified", len(events), "charged decisions and", len(candidates), "distinct hardware campaigns")


if __name__ == "__main__":
    main()
