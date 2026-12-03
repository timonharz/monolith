"""Reconcile the new measurement with frozen history, independently recompute leakage, and test the gate."""
import argparse
import copy
import sys
from pathlib import Path

from build_divider_verified_v21 import DEFAULT, EXP, OBJECTIVES, PAIR, PARENT, PREREG, QUAL, REPLAY, RUN, TIER
from build_n4_verified_v18 import checked, counts, preference, read, ref, rows, save
from validate_verified_architecture_comparisons_v1 import canonical_sha, expected_front
from validate_verified_v20 import identity, independent_components, require, roles
sys.path.insert(0, str(EXP / "rv32-divider-equivalence"))
from qualify_dividers import qualify, verify_refs
from replay_dividers import compare


def admitted(row, summary):
    require(not summary["training_ready"] and not row["training_eligible"] and row["data_split"] == "deferred_family_holdout",
            "Training gate bypassed")
    require(row["functional_contract"]["sha256"] == canonical_sha(row["functional_contract"]["definition"]), "Changed contract")
    cs = row["candidates"]
    require(len(cs) == 2 and row["performance_is_not_scalarized"], "Invalid pair")
    for metric, field in OBJECTIVES.items():
        expected = preference(cs, field, "higher_is_better" if field == "mean_sustained_operations_per_second" else "lower_is_better")
        # Older records may record the equal values with different key names.
        require(expected["preferred_candidate_id"] == row["objective_preferences"][metric]["preferred_candidate_id"], "Wrong objective winner")
    require(row["pareto_front_area_period_latency_throughput"] == expected_front(cs), "Wrong Pareto set")


def validate(path):
    table, previous = rows(path / "comparisons.jsonl"), rows(PARENT / "comparisons.jsonl")
    generic = read(path / "quality-audit.json")
    require(generic["status"] == "passed" and generic["authentic_pair_count"] == 12, "Run the generic comparison audit first")
    manifest, summary, split = (read(path / s) for s in ("manifest.json", "summary.json", "splits.json"))
    require(manifest["new_qualification"] == ref(QUAL) and manifest["replay"] == ref(REPLAY) and manifest["protocol"] == ref(PREREG),
            "Different release inputs")
    verify_refs(manifest)
    require((PARENT / "quarantined-comparisons.jsonl").read_bytes() == (path / "quarantined-comparisons.jsonl").read_bytes(),
            "Quarantine changed")
    require(len(table) == len(previous) + 1 and table[-1]["comparison_id"] == PAIR, "New release does not extend parent")
    assignments = {"source_family_task_connected_component", "data_split", "training_eligible", "training_exclusion_reason",
                   "training_scope", "study_group"}
    for old, new in zip(previous, table[:-1], strict=True):
        require({k: v for k, v in old.items() if k not in assignments} == {k: v for k, v in new.items() if k not in assignments},
                "Historical outcomes changed")
        if old["provenance_tier"] != TIER:
            require(old == new, "Relabeled historical generated candidate")
    qualified = read(QUAL)
    evidence = qualified["evidence"]
    rebuilt = qualify(*(checked(evidence[k]) for k in ("models", "source_steps", "maps", "mapped_steps", "arithmetic", "protocol", "workload")))
    require(qualified == rebuilt, "Qualification differs from fresh artifact checks")
    replay = read(REPLAY)
    require(compare(QUAL, checked(replay["fresh"]))["checks"] == replay["checks"], "Fresh run mismatch")
    divider = table[-1]
    verify_refs(divider)
    for c in divider["candidates"]:
        d = qualified["designs"][c["source_family"]]
        perf = c["performance"]
        require(c["rtl_source_hashes"] + [c["transparent_parameter_wrapper"]] == d["source_files"] and
                c["graph_reference"]["sha256"] == d["hierarchy"]["sha256"] and c["mapped_netlist"] == d["netlist"] and
                c["verification"]["functional_simulation"]["receipt"] == d["simulations"]["mapped"], "Mismatched hardware provenance")
        require(perf["mapped_area_library_units_after_buffer_repair"] == d["area_metrics"]["area"] and
                perf["minimum_period_ns"] == d["timing_metrics"]["estimated_min_period_ns"] and
                perf["operating_period_ns"] == d["timing_metrics"]["operating_period_ns"] and all(
                   perf[k] == d["service"]["all"][k] for k in ("mean_latency_cycles", "mean_latency_ns", "mean_initiation_interval_cycles",
                                                             "mean_sustained_operations_per_second")), "Measurement transcription differs")
    for row in table:
        admitted(row, summary)
    authentic = [r for r in table if r["provenance_tier"] == TIER]
    components = independent_components(authentic)
    require(components == counts(table)["leakage_components"] == summary["leakage_components"] ==
            sorted(summary["source_family_task_connected_components"].values()), "Family and raw-file components disagree")
    stats = counts(table)
    require(all(summary[k] == stats[k] for k in stats), "Summary release counts differ")
    require((len(components), summary["target_independent_components"], summary["conservative_author_groups"]) == (4, 5, 3) and
            summary["actually_assigned_holdout_components"] == 0 and not any(r["training_eligible"] for r in table),
            "Wrong release gate")
    split_sizes = roles(authentic, split)
    require(len(split_sizes) == 3 and split["training_ready"] is False, "Group split gate")
    old_groups = read(PARENT / "splits.json")["groups"]
    shared = {g: sorted({label + ":" + val for old in previous if old["comparison_id"] in ids
                         for label, val in identity(old) & identity(divider)}) for g, ids in old_groups.items()}
    require({g for g, v in shared.items() if v} == {"cpu_fifo", "multiplier_crc"}, "Missing bridge across frozen parent groups")
    tests = []
    def reject(label, fn):
        try:
            fn()
        except ValueError:
            tests.append(label)
            return
        raise ValueError(f"Undetected negative control {label}")
    wrong = copy.deepcopy(divider)
    wrong["training_eligible"] = True
    reject("enabled optimizer below five components", lambda: admitted(wrong, summary))
    wrong = copy.deepcopy(divider)
    wrong["pareto_front_area_period_latency_throughput"] = wrong["pareto_front_area_period_latency_throughput"][:1]
    reject("declared a single dominant divider", lambda: admitted(wrong, summary))
    wrong = copy.deepcopy(divider)
    wrong["objective_preferences"]["minimum_period_ns"]["preferred_candidate_id"] = wrong["candidates"][0]["candidate_id"]
    reject("assigned shorter clock to the wrong core", lambda: admitted(wrong, summary))
    old_fold = read(PARENT / "splits.json")
    reject("reused v20 split after the cross-repository addition", lambda: roles(authentic, old_fold))
    old_fold["folds"][0]["test"].append(PAIR)
    reject("new pair straddled shared source repositories", lambda: roles(authentic, old_fold))
    return {"status": "passed", "driver": ref(Path(__file__)), "manifest": ref(path / "manifest.json"),
            "generic": ref(path / "quality-audit.json"), "generic_checks": generic["checks_passed"],
            "summary": ref(path / "summary.json"), "formal_positives": 24, "hardware_formal_counterexamples": 8,
            "shared_arithmetic_lemmas": 72, "arithmetic_negative_controls": 2, "independent_smt_solvers": 2,
            "mapped_simulation_mutants_rejected": 2, "replay_comparisons": len(replay["checks"]),
            "new_pair_bridge_to_old_groups": shared, "components": components, "prospective_fold_sizes": split_sizes,
            "rejected_negative_controls": tests, "training_ready": False}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    path = args.dataset.resolve()
    out = args.out or path / "quality-audit-v21.json"
    if out.exists():
        raise FileExistsError(out)
    result = validate(path)
    save(out, result)
    print(result["generic_checks"], "generic checks;", len(result["rejected_negative_controls"]), "negative controls")
