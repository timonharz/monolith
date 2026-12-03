"""Publish the fixed-8N1 pair and pinned grouped folds in a fresh v20 dataset."""
import argparse
import copy
import sys
from pathlib import Path

from build_n4_verified_v18 import OBJECTIVES, ROOT, RUN, checked, counts, line, preference, read, ref, rows, save
from validate_verified_architecture_comparisons_v1 import canonical_sha, expected_front

sys.path.insert(0, str(RUN / "source-expansion/uart-source-comparison"))
from inputs import CORES, FRAME, RECOVERY
from qualify import verify_checks

PARENT = RUN / "dataset/verified-architecture-comparisons-v19"
QUAL = RUN / "source-expansion/uart-qualification-v1/result.json"
PROTOCOL = RUN / "training/v20-ranking-protocol.md"
FAMILY = "zipcpu_wbuart32"
TASK = "uart_transmit_fixed_8n1"
PAIR = FAMILY + "__full_vs_lite__8n1_div8"
TIER = "A_authentic_open_source_same_spec_architecture_pair"
GROUP_ORDER = ("uart", "matrix", "multiplier_crc", "cpu_fifo")
CONTRACT = {
    "format": "eight-clock start, 8 LSB-first eight-clock data bits, one eight-clock stop, idle high",
    "accept": "sample wr and !busy on a rising edge with synchronous reset inactive",
    "reset": "abort, drive high and keep busy until recovery; each implementation deasserts busy within 129 released edges",
    "data": "arbitrary data and write before and after acceptance, including while busy",
    "service": "an accepted byte occupies 80 clocks, back-to-back frames may start 80 clocks apart",
    "scope": "fixed divisor 8, no parity, no break and no flow control; correctly ordered accepted frames"}


def block(row):
    family = set(row["source_family_identity"])
    if FAMILY in family:
        return "uart"
    if family & {"bgordeev_int8_matmul", "anthony_systolic_array"}:
        return "matrix"
    if family & {"alexforencich_verilog_lfsr", "alexforencich_dsp", "picorv32"}:
        return "multiplier_crc"
    if family & {"ibex", "pulp_common_cells_in_cva6", "cva6", "serv"}:
        return "cpu_fifo"
    raise ValueError(f"Unassigned provenance group {family}")


def make_folds(authentic):
    allocation = {g: sorted(r["comparison_id"] for r in authentic if block(r) == g) for g in GROUP_ORDER}
    if not all(allocation.values()):
        raise ValueError("Missing intended group")
    folds = []
    for i, test in enumerate(GROUP_ORDER):
        valid = GROUP_ORDER[(i + 1) % len(GROUP_ORDER)]
        train = [g for g in GROUP_ORDER if g not in (valid, test)]
        folds.append({"test_group": test, "validation_group": valid, "train_groups": train,
                      "train": sorted(pid for g in train for pid in allocation[g]),
                      "validation": allocation[valid], "test": allocation[test]})
    return {"protocol": ref(PROTOCOL), "groups": allocation, "folds": folds, "primary_test_group": "uart"}


def candidate(name, design, pins, qualification):
    timing = read(checked(design["timing"]))
    m = design["metrics"]
    policy = timing["constraints"]
    v = timing["verification"]
    if v["specification"]["mapped_verilog_sha256"] != design["netlist"]["sha256"]:
        raise ValueError("Final netlist/timing mismatch")
    if policy["reset_port"] is not None or timing["measurement_status"] != "measured":
        raise ValueError("Missing synchronous-reset timing qualification")
    tdata = Path(v["run_dir"]) / "timing-data.txt"
    if ref(tdata)["sha256"] != v["output_sha256"]["timing-data.txt"]:
        raise ValueError("Rechecked STA raw data changed")
    sim = read(checked(design["correctness"]["mapped"]["simulation"]))
    synth = read(checked(design["synthesis"]))
    facts = {n + "_violation_count": int(v["timing_data"][n + "_violation_count"])
             for n in ("max_slew", "max_capacitance", "max_fanout")}
    if any(facts.values()) or min(m["verified_setup_slack_ns"], m["verified_hold_slack_ns"]) < 0:
        raise ValueError("Unclosed operating point")
    library = qualification["library"]
    return {"candidate_id": FAMILY + "__" + name + "_8n1_div8", "architecture_name": CORES[name],
            "source_family": FAMILY, "architecture_fingerprint": design["hierarchy"]["sha256"],
            "functional_contract_id": "fixed-8n1-div8-v1", "functional_contract_sha256": canonical_sha(CONTRACT),
            "source_commit": pins["commit"], "repository": pins["repository"], "license_spdx": pins["license_spdx"],
            "rtl_source_hashes": [design["source"]], "transparent_parameter_wrapper": design["wrapper"],
            "source_manifest": qualification["pins"], "outcome_artifact": ref(QUAL),
            "graph_reference": {"kind": "yosys_hierarchical_graph", **design["hierarchy"]},
            "technology": {"name": "Nangate45 typical", "library_sha256": library["sha256"], "library_artifact": library},
            "provenance_tier": TIER, "pair_result_eligible": True, "mapped_netlist": design["netlist"],
            "synthesis_receipt": design["synthesis"], "source_elaboration": design["elaboration"],
            "timing": {"qualification_status": "qualified", "timing_receipt": design["timing"], "timing_policy": policy,
                       "timing_policy_sha256": timing["constraints_digest"], "reference_clock_period_ns": policy["clock_period_ns"],
                       "physical_parasitics": False, "electrical_violations": facts, "setup_slack_ns": m["verified_setup_slack_ns"],
                       "hold_slack_ns": m["verified_hold_slack_ns"], "minimum_period_ns": m["estimated_min_period_ns"],
                       "operating_period_ns": m["operating_period_ns"], "period_role": "independently rechecked operating period"},
            "verification": {"source_to_mapped": {"status": "pass", "receipt": qualification["proof"],
                             "scope": "source and exact final map prove the same full frame, reset and ready contract by induction"},
                             "functional_simulation": {"status": "passed", "receipt": design["correctness"]["mapped"]["simulation"]},
                             "evidence_artifacts": [f for ev in design["correctness"].values() for f in ev.values()]},
            "performance": {"mapped_area_library_units_after_buffer_repair": m["area"], "minimum_period_ns": m["estimated_min_period_ns"],
                            "operating_period_ns": m["operating_period_ns"], "mean_latency_cycles": m["frame_duration_cycles"],
                            "mean_latency_ns": m["frame_duration_ns"], "mean_initiation_interval_cycles": m["initiation_interval_cycles"],
                            "mean_sustained_operations_per_second": m["sustained_bytes_per_second"], "power_watts": None,
                            "reset_release_to_ready_cycles": m["reset_release_to_ready_cycles"]},
            "evaluation_runtime_seconds": {"elaboration": read(checked(design["elaboration"]))["elapsed_seconds"],
                        "synthesis": synth["elapsed_seconds"], "timing": timing["elapsed_seconds"], "mapped_simulation": sim["run"]["elapsed_seconds"],
                        "native_sat": sum(case["solver"]["elapsed_seconds"] for side in ("source", "mapped", "mapped_mutant")
                            for case in read(checked(design["correctness"][side]["proof"]))["cases"].values())}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=RUN / "dataset/verified-architecture-comparisons-v20")
    out = p.parse_args().out.resolve()
    before = read(PARENT / "manifest.json")
    for key in ("records", "summary", "quarantine"):
        checked({"path": before[key + "_path"], "sha256": before[key + "_sha256"]})
    if read(PARENT / "quality-audit.json")["status"] != "passed":
        raise ValueError("Predecessor did not pass its audit")
    prior = rows(PARENT / "comparisons.jsonl")
    qual = read(QUAL)
    if qual["status"] != "qualified":
        raise ValueError("UART is not qualified")
    pins = read(checked(qual["pins"]))
    formal, workload = (read(checked(qual[key])) for key in ("proof", "workload"))
    candidates = []
    for name in CORES:
        design = qual["designs"][name]
        if verify_checks(design, name, formal, workload) != design["correctness"]:
            raise ValueError("Underlying qualification evidence differs")
        candidates.append(candidate(name, design, pins, qual))
    if len({c["architecture_fingerprint"] for c in candidates}) != 2:
        raise ValueError("UART source hierarchies coincide")
    row = {"schema_version": prior[-1]["schema_version"], "comparison_id": PAIR, "comparison_status": "qualified_same_spec_comparison",
           "provenance_tier": TIER, "source_family_identity": [FAMILY], "functional_task_group": TASK, "family_split_group": FAMILY,
           "source_family_task_connected_component": "source_family_task_component_5", "technology": candidates[0]["technology"],
           "functional_contract": {"contract_id": "fixed-8n1-div8-v1", "definition": CONTRACT, "sha256": canonical_sha(CONTRACT)},
           "timing_comparison_policy": {"policy_sha256": canonical_sha(candidates[0]["timing"]["timing_policy"]),
                        "reference_clock_period_ns": 100.0, "candidate_operating_periods_are_derived_separately": True},
           "pair_formal_equivalence": {"status": "pass", "receipt": qual["proof"],
                        "scope": "same waveform for every accepted byte, bounded design-specific recovery"},
           "candidates": candidates, "scope": "Two upstream transmitter implementations specialized to fixed 8N1 and a common divisor",
           "objective_preferences": {k: preference(candidates, v, "higher_is_better" if "operations_per_second" in v else "lower_is_better")
                                     for k, v in OBJECTIVES.items()},
           "pareto_front_area_period_latency_throughput": expected_front(candidates), "performance_is_not_scalarized": True, "label_eligible": True}
    table = copy.deepcopy(prior) + [row]
    authentic = [r for r in table if r["provenance_tier"] == TIER]
    split = make_folds(authentic)
    for r in authentic:
        r.update(data_split="component_cross_validation", training_eligible=True, study_group=block(r),
                 training_scope="only the training partition of each declared v20 exploratory ranking fold")
        r.pop("training_exclusion_reason", None)
    stats = counts(table)
    if (stats["authentic_pair_count"], stats["source_family_task_connected_component_count"]) != (11, 5):
        raise ValueError("V20 family/task gate failed")
    out.mkdir(parents=True, exist_ok=False)
    save(out / "splits.json", split)
    summary = read(PARENT / "summary.json")
    summary.update(stats, dataset_id=out.name, status="qualified_for_grouped_exploratory_ranking",
         addition={"qualification": ref(QUAL)}, training_ready=True, actually_assigned_holdout_components=1,
         distinct_holdout_components_across_folds=5, conservative_author_groups=4,
         primary_training_pairs=8, primary_validation_pairs=2, primary_test_pairs=1, split_manifest=ref(out / "splits.json"),
         training_readiness_reason="11 same-spec pairs across 5 source-family/task components pass the small ranking-pilot gate.",
         training_split_policy="Four fixed cross-validation folds block shared provenance and the Forencich authorship connection.",
         qualification_note="UART adds a disjoint source repository, upstream author and functional task. Recovery is implementation-specific.",
         reproduction_command="./.venv/bin/python " + str(Path(__file__).resolve().relative_to(ROOT)))
    summary["shared_author_sensitivity"]["components_if_grouped_by_author"] = 4
    summary["source_family_task_connected_components"][row["source_family_task_connected_component"]] = [PAIR]
    (out / "comparisons.jsonl").write_text("".join(line(r) for r in table))
    (out / "quarantined-comparisons.jsonl").write_bytes((PARENT / "quarantined-comparisons.jsonl").read_bytes())
    save(out / "summary.json", summary)
    builder = ref(Path(__file__))
    manifest = {"schema_version": before["schema_version"], "dataset_id": out.name, "record_count": len(table),
                "parent_artifacts": [ref(PARENT / n) for n in ("manifest.json", "summary.json", "comparisons.jsonl",
                    "quarantined-comparisons.jsonl", "quality-audit.json")],
                "builder_path": builder["path"], "builder_sha256": builder["sha256"], "new_qualification": ref(QUAL),
                "split_manifest": ref(out / "splits.json"), "protocol": ref(PROTOCOL)}
    for key, name in (("records", "comparisons.jsonl"), ("summary", "summary.json"), ("quarantine", "quarantined-comparisons.jsonl")):
        file = ref(out / name)
        manifest[key + "_path"], manifest[key + "_sha256"] = file["path"], file["sha256"]
    save(out / "manifest.json", manifest)
    print(len(authentic), "verified pairs", len(split["folds"]), "author-grouped folds")


if __name__ == "__main__":
    main()
