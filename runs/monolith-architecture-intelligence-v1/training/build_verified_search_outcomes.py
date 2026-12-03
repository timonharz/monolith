"""Export audited held-out edit outcomes without admitting descendants as authentic source examples."""
import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUN / "source-expansion/matrix-transition-equivalence"))
from close_contract import checked, read, ref, save
from monolith.architecture_extraction import extract_search_candidate


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_replayed(receipt):
    replay = read(receipt)
    require(replay["status"] == "passed" and len(replay["campaigns"]) == len(replay["audits"]) == 2,
            "The original and a separate audited hardware replay are required")
    for campaign, audit in zip(replay["campaigns"], replay["audits"]):
        record = read(checked(audit))
        require(record["status"] == "passed" and record["campaign"] == campaign, "Audit/campaign mismatch")
        checked(campaign)
    require(replay["campaigns"][0]["path"] != replay["campaigns"][1]["path"], "Identical replay directories")
    campaign = read(checked(replay["campaigns"][0]))
    require(campaign["charged_hardware_slots"] == replay["matched_charged_decisions"]
            and campaign["status"] == "complete", "Incomplete replay")
    return replay, campaign, read(checked(campaign["protocol"]))


def metrics(case, uart):
    data = case["metrics"]
    values = {k: data[k] for k in ("area", "cells", "estimated_min_period_ns", "operating_period_ns",
                                    "setup_slack_ns", "hold_slack_ns", "latency_ns", "power_watts")}
    values["flip_flops"] = data["flip_flops" if uart else "flops"]
    values["latency_cycles"] = data["frame_latency_cycles" if uart else "latency_cycles"]
    values["initiation_interval_cycles"] = data["initiation_interval_cycles" if uart else "ii_cycles"]
    values["bytes_per_second"] = data["sustained_bytes_per_second" if uart else "bytes_per_second"]
    require(min(values["setup_slack_ns"], values["hold_slack_ns"]) >= 0 and values["power_watts"] is None,
            "Unqualified timing or unsupported power label")
    require(math.isclose(values["latency_ns"], values["latency_cycles"] * values["operating_period_ns"])
            and math.isclose(values["bytes_per_second"], 1e9 / (values["initiation_interval_cycles"] * values["operating_period_ns"])),
            "Incorrect service metric")
    return values


def against(candidate, reference):
    p = reference["performance"]
    dims = {"area": "mapped_area_library_units_after_buffer_repair", "operating_period_ns": "operating_period_ns",
            "latency_ns": "mean_latency_ns", "initiation_interval_cycles": "mean_initiation_interval_cycles",
            "bytes_per_second": "mean_sustained_operations_per_second"}
    preference = {}
    for name, old in dims.items():
        new, base = candidate[name], p[old]
        if math.isclose(new, base, rel_tol=1e-12):
            preference[name] = "tie"
        elif (new > base) == (name == "bytes_per_second"):
            preference[name] = "edit"
        else:
            preference[name] = "incumbent"
    winners = set(preference.values()) - {"tie"}
    relation = {frozenset(): "equal", frozenset({"edit"}): "edit_dominates",
                frozenset({"incumbent"}): "incumbent_dominates"}.get(frozenset(winners), "tradeoff")
    return {"incumbent": reference["candidate_id"], "objective_preferences": preference, "pareto_relation": relation}


def candidate_graph(case, proposal, sources, parent, target):
    observed = read(checked(proposal.get("architecture") or proposal["graph"]))
    evidence = read(checked(proposal["elaboration"]))
    require(proposal["hierarchy"] == case["hierarchy"], "The scored and evaluated hierarchies differ")
    description = {**observed["provenance"], "top": observed["source_top"],
                   "source_repository": parent["repository"], "source_commit": parent["source_commit"],
                   "license_spdx": parent["license_spdx"], "configuration_origin": "verified generated search outcome"}
    graph = extract_search_candidate(description, evidence)
    require(all(graph[part] == observed[part] for part in ("nodes", "edges", "hierarchy")),
            "Export changed structural inputs used by the search policy")
    require(sorted(r["sha256"] for r in graph["provenance"]["source_files"]) == sorted(s["sha256"] for s in sources)
            and graph["provenance"]["hierarchical_json_sha256"] == case["hierarchy"]["sha256"],
            "The graph did not come from the evaluated RTL")
    require(graph["provenance"]["augmentation"] and not graph["provenance"]["authentic_source"]
            and not graph["independent_architecture"] and not graph["training_eligible"], "Generated provenance lost")
    save(target, graph)
    return ref(target)


def export_family(name, replay_path, pair, out):
    uart = name == "uart"
    replay, campaign, frozen = load_replayed(replay_path)
    scores = read(checked(frozen["transformer_and_shared_graphs" if uart else "scores"]))
    evaluations = campaign["evaluated_widths" if uart else "evaluations"]
    controls = set(frozen["methods"])
    ledger = [json.loads(line) for line in checked(campaign["ledger"]).read_text().splitlines()]
    event_counts = Counter((e["method"], e["seed"]) for e in ledger)
    require(set(event_counts) == {(m, seed) for m in controls for seed in frozen["seeds"]}
            and set(event_counts.values()) == {4}, "Unmatched evaluation budget")
    references = [r for r in pair["candidates"] if not uart or r["candidate_id"] == "zipcpu_wbuart32__lite_8n1_div8"]
    require(len(references) == (1 if uart else 2), "Missing common incumbent")
    parent = references[0]
    comparison = checked(parent["outcome_artifact"])
    rows = []
    for key, receipt in sorted(evaluations.items()):
        case = read(checked(receipt))
        require(case["status"] == "qualified" and case["training_eligible"] is False, "Unqualified outcome or wrong tier")
        require(case["functional_pass" if uart else "correct"] and case["timing_qualified" if uart else "qualified"],
                "Missing correctness or timing qualification")
        value = metrics(case, uart)
        netlist = case["netlist" if uart else "mapped_netlist"]
        timing = read(checked(case["timing"]))
        library = pair["technology"]["library_artifact"]
        specification = timing["verification"]["specification"]
        require(specification["mapped_verilog_sha256"] == ref(checked(netlist))["sha256"]
                and specification["liberty_sha256"] == ref(checked(library))["sha256"], "Measured map/library differs")
        sources = [case["source"], case["wrapper"]] if uart else case["sources"]
        proofs = case["proofs"] if uart else {k: case[k] for k in ("source_certificate", "source_native", "final_algebra",
                                                                  "final-native", "mutated-native")}
        workloads = case["waveforms"] if uart else {"workload_and_negative_control": case["workloads"]}
        for artifact in [*sources, *proofs.values(), *workloads.values(), case["hierarchy"], case["synthesis"]]:
            checked(artifact)
        id_ = name + "-" + key
        graph = candidate_graph(case, scores["candidates"][key], sources, parent, out / "graphs" / (id_ + ".json"))
        row = {"id": id_, "provenance_tier": "generated_verified_held_out_search", "authentic_source": False,
               "training_eligible": False, "independent_family_increment": 0, "source_family": parent["source_family"],
               "upstream_repository": parent["repository"], "upstream_commit": parent["source_commit"],
               "license_spdx": parent["license_spdx"], "source_manifest": parent["source_manifest"],
               "task": pair["functional_task_group"], "functional_contract": pair["functional_contract"],
               "authentic_comparison_id": pair["comparison_id"], "authentic_support": ref(comparison),
               "split_group": pair["study_group"], "family_task_component": pair["source_family_task_connected_component"],
               "program": case["program"], "sources": sources, "graph": graph, "hierarchy": case["hierarchy"],
               "source_and_final_proofs": proofs, "functional_workloads": workloads, "final_netlist": netlist,
               "synthesis": case["synthesis"], "timing": case["timing"], "technology": pair["technology"],
               "verification_passed": True, "operating_point_qualified": True, "metrics": value,
               "evaluation_runtime_seconds": case["elapsed_seconds"], "physical_receipt": receipt,
               "incumbent_comparisons": [against(value, r) for r in references]}
        require(row["evaluation_runtime_seconds"] > 0, "Missing elapsed time")
        rows.append(row)
    require(len(rows) == replay["matched_netlists_and_complete_measurements"], "Unreproduced hardware row")
    methods = {}
    for method, summary in campaign["summaries"].items():
        require(summary["qualified"] == summary["legal"] == summary["correct"] == 4 * len(frozen["seeds"]),
                "Qualification count differs")
        methods[method] = {"per_seed_best_area": {seed: item["best_area_including_parent" if uart else "best_area"]
                                                for seed, item in summary["by_seed"].items()},
                           "mean_best_area": summary["mean_best_area"], "mean_best_period_ns": summary["mean_best_period"],
                           "distinct_programs": summary["unique_programs"], "qualified_slots": summary["qualified"]}
    stats = {"qualified_measured_edits": len(rows), "raw_menu": len(frozen["shared_raw_candidate_menu"]),
             "charged_decisions": len(ledger), "seeds": frozen["seeds"], "raw_emissions_per_policy_seed": 4,
             "charged_evaluations_per_policy_seed": 4, "methods": methods, "original_and_replay": ref(replay_path),
             "incumbent_ids": [r["candidate_id"] for r in references],
             "measured_front_including_incumbents": campaign["qualified_measured_front_including_parent" if uart else "pareto_measured_including_incumbents"]}
    return rows, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=RUN / "dataset/verified-architecture-comparisons-v20")
    for name in ("uart-replay", "crc-replay", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    a = parser.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "graphs").mkdir()
    data = a.dataset.resolve()
    pairs = [json.loads(line) for line in (data / "comparisons.jsonl").read_text().splitlines()]
    tasks = {"uart": "uart_transmit_fixed_8n1", "crc": "crc32_iso_hdlc_byte_stream"}
    rows, families = [], {}
    for name, path in (("uart", a.uart_replay), ("crc", a.crc_replay)):
        matches = [p for p in pairs if p["functional_task_group"] == tasks[name] and p["label_eligible"]]
        require(len(matches) == 1, "Ambiguous authentic task identity")
        cases, families[name] = export_family(name, path.resolve(), matches[0], out)
        rows.extend(cases)
    require(len({r["id"] for r in rows}) == len({r["final_netlist"]["sha256"] for r in rows}) == len(rows),
            "Duplicate candidate or physical outcome")
    path = out / "outcomes.jsonl"
    path.write_text("".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in rows))
    save(out / "summary.json", {"status": "verified", "tier": "generated_search_outcomes", "families": families,
          "generated_qualified_rows": len(rows), "charged_decisions": sum(f["charged_decisions"] for f in families.values()),
          "additional_authentic_pairs": 0, "additional_independent_components": 0, "allowed_for_current_benchmark_training": False,
          "use": "Measured held-out hardware outcomes. Preserve parent and author groups in any future study.",
          "metrics_scope": "Nangate45 typical pre-layout synthesis and ideal-clock STA, no power measurement",
          "authentic_dataset": ref(data / "comparisons.jsonl"), "authentic_quality_audit": ref(data / "quality-audit.json"),
          "outcomes": ref(path), "driver": ref(Path(__file__))})
    print(len(rows), "unique hardware outcomes with both source and final-map verification")


if __name__ == "__main__":
    main()
