"""Add the fully verified Secworks encipher pair and restore the exploratory gate on audited disjoint groups."""
import argparse
import copy
from pathlib import Path
from build_n4_verified_v18 import OBJECTIVES, ROOT, RUN, checked, counts, line, preference, read, ref, rows, save
from validate_verified_architecture_comparisons_v1 import canonical_sha, expected_front
from validate_verified_v20 import TIER, independent_components, require, roles

EXP = RUN / "source-expansion"
PARENT = RUN / "dataset/verified-architecture-comparisons-v21"
DEFAULT = RUN / "dataset/verified-architecture-comparisons-v22"
QUAL = EXP / "secworks-encipher-qualification-v1/result.json"
REPLAY = RUN / "regression/secworks-encipher-clean-replay-v1/comparison.json"
PROTOCOL = RUN / "training/v22-ranking-protocol.md"
PAIR = "secworks_aes__lookup_vs_cmt__aes128_encipher"
FAMILY = "secworks_aes"
ORDER = ("uart", "matrix", "processor_multiplier_crc", "aes")


def new_row():
    q, rb = read(QUAL), read(REPLAY)
    require(q["status"] == "qualified" and rb["status"] == "matched" and rb["primary"] == ref(QUAL), "AES release not qualified")
    checked(rb["fresh"])
    contract = {"algorithm": "AES-128 block encipher for arbitrary plaintext and eleven externally supplied round keys",
                "interface": q["contract"], "measurement": "latency includes accept; next request may be accepted on the following ready edge"}
    cid = "aes128-encipher-external-roundkeys-v1"
    cs = []
    for name in ("rom", "cmt"):
        d = q["designs"][name]
        t = read(checked(d["timing"]))
        pin = read(checked(q["pins"]))[name]
        raw = t["verification"]["timing_data"]
        metrics = d["metrics"]
        candidate = {"candidate_id": FAMILY + "__aes128_encipher_" + name,
            "architecture_name": "Secworks AES-128 encipher with " + ("lookup-table S-box" if name == "rom" else "CMT Boolean S-box"),
            "source_family": FAMILY, "architecture_fingerprint": d["hierarchy"]["sha256"], "functional_contract_id": cid,
            "functional_contract_sha256": canonical_sha(contract), "source_commit": pin["commit"], "repository": pin["repository"],
            "license_spdx": pin["license_spdx"], "source_license": pin["license"], "rtl_source_hashes": pin["rtl"],
            "transparent_parameter_wrapper": d["adapter"], "source_manifest": q["pins"], "outcome_artifact": ref(QUAL),
            "graph_reference": {"kind": "yosys_hierarchical_graph", **d["hierarchy"]}, "mapped_netlist": d["netlist"],
            "synthesis_receipt": d["synthesis"], "source_elaboration": d["elaboration"], "area_receipt": d["area"],
            "technology": {"name": "Nangate45 typical", "library_sha256": q["library"]["sha256"], "library_artifact": q["library"]},
            "provenance_tier": TIER, "pair_result_eligible": True, "timing": {"qualification_status": "qualified",
                "timing_receipt": d["timing"], "timing_policy": t["constraints"], "timing_policy_sha256": t["constraints_digest"],
                "reference_clock_period_ns": t["constraints"]["clock_period_ns"], "physical_parasitics": False,
                "electrical_violations": {k+"_violation_count": int(raw[k+"_violation_count"]) for k in ("max_slew", "max_capacitance", "max_fanout")},
                "setup_slack_ns": t["metrics"]["verified_setup_slack_ns"], "hold_slack_ns": t["metrics"]["verified_hold_slack_ns"],
                "minimum_period_ns": metrics["minimum_period_ns"], "operating_period_ns": metrics["operating_period_ns"],
                "period_role": "independently rechecked steady-state operating period"},
            "verification": {"source_to_mapped": {"status": "pass", "receipt": ref(QUAL),
                    "scope": "all source and final gate transitions independently refine the 10-round transaction and reset specification"},
                "functional_simulation": {"status": "passed", "receipt": d["simulations"]["mapped"]},
                "evidence_artifacts": [*d["source_cases"].values(), *d["mapped_cases"].values(), *d["simulations"].values(),
                                       d["waveform"], ref(REPLAY)]}, "repair_provenance": d["repairs"],
            "performance": metrics, "resources": d["area_metrics"], "evaluation_runtime_seconds": d["evaluation_runtime_seconds"]}
        cs.append(candidate)
    return {"schema_version": "monolith-verified-architecture-comparison-v1", "comparison_id": PAIR,
            "comparison_status": "qualified_same_spec_comparison", "provenance_tier": TIER, "source_family_identity": [FAMILY],
            "functional_task_group": "aes128_encipher_external_round_keys", "family_split_group": FAMILY,
            "source_family_task_connected_component": "source_family_task_component_6", "study_group": "aes",
            "functional_contract": {"contract_id": cid, "definition": contract, "sha256": canonical_sha(contract)},
            "technology": cs[0]["technology"], "timing_comparison_policy": {"policy_sha256": canonical_sha(cs[0]["timing"]["timing_policy"]),
                "reference_clock_period_ns": 100.0, "candidate_operating_periods_are_derived_separately": True},
            "pair_formal_equivalence": {"status": "pass", "receipt": ref(QUAL), "scope": "arbitrary sequences of ordered AES-128 encipher transactions"},
            "scope": "Two upstream encipher datapaths each with its own four-byte substitution circuit; key memory and expansion are external",
            "candidates": cs, "objective_preferences": {k: preference(cs, v, "higher_is_better" if "operations_per_second" in v else "lower_is_better")
                                                       for k,v in OBJECTIVES.items()},
            "pareto_front_area_period_latency_throughput": expected_front(cs), "performance_is_not_scalarized": True, "label_eligible": True}


def build(out):
    require(not out.exists(), "Use a fresh destination")
    parent = read(PARENT / "manifest.json")
    for k in ("records", "summary", "quarantine"):
        checked({"path": parent[k + "_path"], "sha256": parent[k + "_sha256"]})
    for filename in ("quality-audit.json", "quality-audit-v21.json"):
        require(read(PARENT / filename)["status"] == "passed", "Predecessor audit failed")
    row = new_row()
    table = copy.deepcopy(rows(PARENT / "comparisons.jsonl")) + [row]
    authentic = [r for r in table if r["provenance_tier"] == TIER]
    for r in authentic:
        r.update(data_split="component_cross_validation", training_eligible=True, training_scope="training partition of a declared v22 fold only")
        r.pop("training_exclusion_reason", None)
    groups = {g: sorted(r["comparison_id"] for r in authentic if r["study_group"] == g) for g in ORDER}
    folds = []
    for i, test in enumerate(ORDER):
        valid = ORDER[(i+1) % len(ORDER)]
        train = [g for g in ORDER if g not in (valid, test)]
        folds.append(dict(test_group=test, validation_group=valid, train_groups=train, test=groups[test], validation=groups[valid],
                          train=sorted(p for g in train for p in groups[g])))
    split = dict(protocol=ref(PROTOCOL), training_ready=True, groups=groups, folds=folds, primary_test_group="uart")
    roles(authentic, split)
    stats = counts(table)
    components = independent_components(authentic)
    require(len(components) == 5 and [PAIR] in components and stats["leakage_components"] == components, "No independent AES component")
    out.mkdir(parents=True, exist_ok=False)
    (out / "comparisons.jsonl").write_text("".join(line(r) for r in table))
    (out / "quarantined-comparisons.jsonl").write_bytes((PARENT / "quarantined-comparisons.jsonl").read_bytes())
    save(out / "splits.json", split)
    s = read(PARENT / "summary.json")
    s.update(stats, dataset_id="verified-architecture-comparisons-v22", status="qualified_for_grouped_exploratory_ranking",
             addition={"qualification": ref(QUAL), "clean_replay": ref(REPLAY)}, training_ready=True,
             training_readiness_reason="Thirteen authenticated pairs across five source/task components pass the small pilot gate.",
             training_split_policy="Four rotating folds block file, repository, task and previously identified authorship overlap.",
             conservative_author_groups=4, distinct_holdout_components_across_folds=5, actually_assigned_holdout_components=1,
             primary_training_pairs=len(folds[0]["train"]), primary_validation_pairs=len(folds[0]["validation"]), primary_test_pairs=len(folds[0]["test"]),
             split_manifest=ref(out / "splits.json"), qualification_note="Secworks AES adds one new sequential component. Its standalone AES S-box cohort shares provenance and is excluded.",
             reproduction_command="./.venv/bin/python " + str(Path(__file__).resolve().relative_to(ROOT)))
    s["shared_author_sensitivity"]["components_if_grouped_by_author"] = 4
    s["source_family_task_connected_components"][row["source_family_task_connected_component"]] = [PAIR]
    save(out / "summary.json", s)
    builder = ref(Path(__file__))
    m = {"schema_version": parent["schema_version"], "dataset_id": s["dataset_id"], "record_count": len(table),
         "parent_artifacts": [ref(PARENT / k) for k in ("manifest.json", "summary.json", "comparisons.jsonl", "quarantined-comparisons.jsonl",
                                                        "quality-audit.json", "quality-audit-v21.json", "splits.json")], "new_qualification": ref(QUAL),
         "replay": ref(REPLAY), "split_manifest": ref(out / "splits.json"), "protocol": ref(PROTOCOL),
         "builder_path": builder["path"], "builder_sha256": builder["sha256"]}
    for k, f in (("records", "comparisons.jsonl"), ("summary", "summary.json"), ("quarantine", "quarantined-comparisons.jsonl")):
        art = ref(out / f)
        m[k+"_path"], m[k+"_sha256"] = art["path"], art["sha256"]
    save(out / "manifest.json", m)
    print(s["authentic_pair_count"], len(components), len(folds))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DEFAULT)
    build(p.parse_args().out.resolve())
