"""Verify real CRC receipts and independently reconstruct all prospective policy choices."""
import argparse
import json
import math
import random
import statistics
from pathlib import Path
from edits import DOMAIN, FILES, HERE, affine_check, checked, emit, key, ref, render, save


def read(path):
    return json.loads(path.read_text())


def require(value, explanation):
    if not value:
        raise ValueError(explanation)


def validate_case(case, parent_policy):
    for r in [*case["sources"], case["graph"], case["hierarchy"], case["source_certificate"]]:
        checked(r)
    graph = read(checked(case["graph"]))
    require(not graph["provenance"]["authentic_source"] and not graph["training_eligible"], "Generated source mislabeled")
    require(checked(case["sources"][1]).read_text() == render(case["program"], FILES[1].read_text()), "Emitted program differs")
    if not case["qualified"]:
        require(case["status"] == "unqualified" and bool(case["reason"]), "Unclassified failed job")
        return None
    require(case["correct"] and not case["training_eligible"], "Unqualified or mislabeled correction")
    for label in ("source_native", "final-native", "mutated-native"):
        proof = read(checked(case[label]))
        for field in ("property", "source_binary", "instrumented_netlist"):
            checked(proof[field])
        if label == "source_native":
            require(proof["source_binary"] == read(checked(case["source_certificate"]))["binary_ir"], "Wrong source proof")
        else:
            require(proof["source_binary"] == case["final_model"], "Wrong final proof")
        mutant = label == "mutated-native"
        require(set(proof["cases"]) == ({"induction"} if mutant else {"induction", "reset"}), "Incomplete SAT proof")
        for c in proof["cases"].values():
            path = checked(c["script"]).parent / c["solver"]["log"]
            require(ref(path)["sha256"] == c["solver"]["log_sha256"], "Solver log mismatch")
            token = "model found: FAIL!" if mutant else "no model found: SUCCESS!"
            require(token in path.read_text(), "Unexpected SAT output")
            if mutant:
                checked(c["witness"])
    cert = read(checked(case["final_algebra"]))
    raw = read(checked(case["final_model"]))["modules"]["crc_split"]
    require(cert["certificate"] == affine_check(raw), "Mapped algebraic proof changed")
    work = read(checked(case["workloads"]))
    require(work["map"] == case["mapped_netlist"], "Wrong functional map")
    for tag in ("source", "final", "mutation"):
        sim = work[tag]
        require((sim["checks"], sim["status"]) == ((1, "counterexample") if tag == "mutation" else (1024, "passed")), "Workload missed a result")
        for field in ("bench", "vectors"):
            checked(sim[field])
        for field in ("build", "simulation"):
            job = sim[field]
            p = checked(case["workloads"]).parent / job["log"]
            require(ref(p)["sha256"] == job["log_sha256"], "Workload log changed")
        if tag == "mutation":
            require("CRC_MISMATCH" in (checked(case["workloads"]).parent / sim["simulation"]["log"]).read_text(), "No observed mutation")
    for field in ("functional_cells", "mutated_physical", "stimulus"):
        checked(work[field])
    sy = read(checked(case["synthesis"]))
    tm = read(checked(case["timing"]))
    v, m = tm["verification"], case["metrics"]
    require(tm["measurement_status"] == "measured" and tm["constraints"] == parent_policy, "Mismatch in physical setup")
    require(ref(checked(case["mapped_netlist"]))["sha256"] == sy["output_sha256"]["mapped.v"] == v["specification"]["mapped_verilog_sha256"],
            "Timed netlist differs")
    require(ref(Path(v["run_dir"]) / "timing-data.txt")["sha256"] == v["output_sha256"]["timing-data.txt"], "STA raw data changed")
    require(not any(int(v["timing_data"][n + "_violation_count"]) for n in ("max_slew", "max_capacitance", "max_fanout"))
            and not v["timing_data"]["clock_check_violations"], "OpenSTA violations remain")
    for field, receipt in (("area", "cell_area_library_units"), ("cells", "cell_count"), ("flops", "ff_count")):
        require(m[field] == sy["metrics"][receipt], "Area/resource disagreement")
    for field, receipt in (("operating_period_ns", "operating_period_ns"), ("estimated_min_period_ns", "estimated_min_period_ns"),
                           ("setup_slack_ns", "verified_setup_slack_ns"), ("hold_slack_ns", "verified_hold_slack_ns")):
        require(m[field] == tm["metrics"][receipt], "Timing disagreement")
    require(min(m["setup_slack_ns"], m["hold_slack_ns"]) >= 0 and m["latency_cycles"] == m["ii_cycles"] == 1
            and m["latency_ns"] == m["operating_period_ns"] and math.isclose(m["bytes_per_second"], 1e9/m["latency_ns"]),
            "Operating point or service metric disagreement")
    return m


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--campaign", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    f = a.campaign.resolve() / "result.json"
    r = read(f)
    frozen = read(checked(r["protocol"]))
    for n in ("driver", "evaluator", "grammar", "protocol", "gnn_readout", "source_preflight", "incumbent_receipt"):
        checked(frozen[n])
    scores = read(checked(frozen["scores"]))["candidates"]
    inc = read(checked(frozen["incumbent_receipt"]))["candidates"]
    policy = read(checked(inc["LOOP"]["timing"]))["constraints"]
    require(policy == read(checked(inc["REDUCTION"]["timing"]))["constraints"], "Incumbents differ")
    cases = {k: validate_case(read(checked(v)), policy) for k, v in r["evaluations"].items()}
    ledger = [json.loads(l) for l in checked(r["ledger"]).read_text().splitlines()]
    require(len(ledger) == 120 and sorted(e["id"] for e in ledger if not e["cache_hit"]) == sorted(cases), "Wrong physical/allocated count")
    incumbents = {k: (read(checked(v["synthesis"]))["metrics"]["cell_area_library_units"],
                      read(checked(v["timing"]))["metrics"]["operating_period_ns"]) for k,v in inc.items()}
    for k, area, period in r["incumbents"]:
        require((area, period) == incumbents[k], "Incorrect incumbent")
    base_area = min(v[0] for v in incumbents.values())
    verified = {}
    for method, summary in r["summaries"].items():
        best_area = []
        for seed in (11, 23, 37, 53, 71):
            events = [e for e in ledger if e["method"] == method and e["seed"] == seed]
            require([e["slot"] for e in events] == list(range(4)), "Budget differs")
            rng = random.Random(seed)
            seen = []
            for entry in events:
                choices = [c for c in DOMAIN if c not in seen]
                if method in ("gnn", "transformer"):
                    expected = min(choices, key=lambda c: (-scores[key(c)][method+"_scores"][0], c))
                elif method == "balanced":
                    expected = min(choices, key=lambda c: (abs(c[0]-4), c))
                elif method == "source_complexity":
                    expected = min(choices, key=lambda c: (scores[key(c)]["source_operators"], abs(c[0]-4), c))
                elif method == "evolutionary" and len(seen) >= 2 and any(cases[key(c)] for c in seen):
                    parent = min((c for c in seen if cases[key(c)]), key=lambda c: (cases[key(c)]["area"], c))
                    options = [c for c in choices if sum(a != b for a,b in zip(c,parent)) == 1 and abs(c[0]-parent[0]) <= 1]
                    expected = rng.choice(options or choices)
                else:
                    expected = rng.choice(choices)
                require(expected == tuple(entry["choice"]) and entry["id"] == key(expected) and entry["program"] == emit(expected),
                        "Decision differs from declared policy")
                require(entry["charged"] == 1 and entry["receipt"] == r["evaluations"][key(expected)]
                        and entry["metrics"] == cases[key(expected)], "Invalid charge or label")
                seen.append(expected)
            best = min([base_area] + [cases[key(c)]["area"] for c in seen if cases[key(c)]])
            require(best == summary["by_seed"][str(seed)]["best_area"], "Wrong best area")
            best_area.append(best)
        require(summary["raw"] == summary["charged"] == 20 and statistics.mean(best_area) == summary["mean_best_area"], "Invalid aggregate")
        verified[method] = best_area
    save(a.out, {"status": "passed", "driver": ref(Path(__file__)), "campaign": ref(f),
                 "distinct_hardware_receipts": len(cases), "charged_decisions_checked": len(ledger),
                 "qualified_count": sum(v is not None for v in cases.values()), "verified_best_area_per_seed": verified})
    print(len(cases), "real hardware campaigns and", len(ledger), "decisions audited")


if __name__ == "__main__":
    main()
