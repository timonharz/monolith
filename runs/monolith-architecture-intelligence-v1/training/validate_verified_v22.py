"""Audit every v22 label, source and physical reference and all held-out memberships before fitting."""
import argparse
import copy
import sys
from pathlib import Path
from build_secworks_verified_v22 import DEFAULT, EXP, OBJECTIVES, PAIR, PARENT, PROTOCOL, QUAL, REPLAY, RUN, TIER
from build_n4_verified_v18 import checked, counts, preference, read, ref, rows, save
from validate_verified_architecture_comparisons_v1 import canonical_sha, check_artifact, expected_front, validate_candidate
from validate_verified_v20 import identity, independent_components, require, roles
sys.path.insert(0, str(EXP / "secworks-encipher-comparison"))
from qualify_encipher import qualify, verify_refs
from replay_encipher import compare


def audit(path):
    manifest, summary, split = (read(path / s) for s in ("manifest.json", "summary.json", "splits.json"))
    require(manifest["protocol"] == split["protocol"] == ref(PROTOCOL) and manifest["new_qualification"] == ref(QUAL) and
            manifest["replay"] == ref(REPLAY) and manifest["split_manifest"] == ref(path / "splits.json"), "Wrong v22 experiment")
    checks = []
    for k in ("records", "summary", "quarantine"):
        ptr = {"path": manifest[k+"_path"], "sha256": manifest[k+"_sha256"]}
        check_artifact(ptr, k, checks)
        require(checked(ptr).parent == path, "Artifact outside release")
    for ptr in [*manifest["parent_artifacts"], manifest["split_manifest"], manifest["protocol"], manifest["replay"], ref(QUAL),
                {"path": manifest["builder_path"], "sha256": manifest["builder_sha256"]}]:
        check_artifact(ptr, ptr["path"], checks)
    require((PARENT / "quarantined-comparisons.jsonl").read_bytes() == (path / "quarantined-comparisons.jsonl").read_bytes(),
            "Quarantined labels changed")
    table, previous = rows(path / "comparisons.jsonl"), rows(PARENT / "comparisons.jsonl")
    require(len(table) == manifest["record_count"] == len(previous) + 1 and table[-1]["comparison_id"] == PAIR and
            len({r["comparison_id"] for r in table}) == len(table), "Bad comparison count")
    fields = {"data_split", "training_eligible", "training_scope", "training_exclusion_reason"}
    for old, new in zip(previous, table[:-1], strict=True):
        require({k:v for k,v in old.items() if k not in fields} == {k:v for k,v in new.items() if k not in fields}, "Old measurement changed")
        if old["provenance_tier"] != TIER:
            require(old == new, "Generated data relabeled")
    corpus = rows(RUN / "dataset/source-architecture/graphs.jsonl")
    gmap = {g["record_id"]: g for g in corpus}
    for r in table:
        cs = r["candidates"]
        require(r["performance_is_not_scalarized"] and len(cs) == 2 and r["functional_contract"]["sha256"] ==
                canonical_sha(r["functional_contract"]["definition"]), "Invalid pair contract")
        if "pair_formal_equivalence" in r:
            require(r["pair_formal_equivalence"]["status"] == "pass", "Incomplete paired verification")
            check_artifact(r["pair_formal_equivalence"]["receipt"], "pair equivalence", checks)
        require(len({c["functional_contract_sha256"] for c in cs}) == len({c["technology"]["library_sha256"] for c in cs}) ==
                len({(c["timing"]["timing_policy_sha256"], c["timing"]["reference_clock_period_ns"]) for c in cs}) == 1, "Unmatched measurements")
        for c in cs:
            validate_candidate(c, r["provenance_tier"], checks, gmap)
        for k, field in OBJECTIVES.items():
            pred = preference(cs, field, "higher_is_better" if field == "mean_sustained_operations_per_second" else "lower_is_better")
            require(pred["preferred_candidate_id"] == r["objective_preferences"][k]["preferred_candidate_id"], "Incorrect objective")
        require(expected_front(cs) == r["pareto_front_area_period_latency_throughput"], "Incorrect Pareto label")
        if r["provenance_tier"] == TIER:
            require(r["label_eligible"] and r["training_eligible"] and r["data_split"] == "component_cross_validation", "Wrong assignment")
        else:
            require(not r["training_eligible"] and r["provenance_tier"].startswith("D_"), "Invalid generated admission")
    q, rb = read(QUAL), read(REPLAY)
    rebuilt = qualify([checked(q["evidence"][k]) for k in ("models", "source", "maps", "mapped", "source_sim", "mapped_sim")])
    require(canonical_sha(q) == canonical_sha(rebuilt) and
            compare(QUAL, checked(rb["fresh"]))["checks"] == rb["checks"], "Underlying AES proof or replay changed")
    aes = table[-1]
    verify_refs(aes)
    for c, name in zip(aes["candidates"], ("rom", "cmt"), strict=True):
        d = q["designs"][name]
        require(c["performance"] == d["metrics"] and c["mapped_netlist"] == d["netlist"] and c["graph_reference"]["sha256"] ==
                d["hierarchy"]["sha256"] and c["rtl_source_hashes"]+[c["transparent_parameter_wrapper"]] == d["source_files"] and
                c["verification"]["functional_simulation"]["receipt"] == d["simulations"]["mapped"], "Transcribed AES evidence differs")
    authentic = [r for r in table if r["provenance_tier"] == TIER]
    components, stats = independent_components(authentic), counts(table)
    require(components == stats["leakage_components"] == summary["leakage_components"] ==
            sorted(summary["source_family_task_connected_components"].values()) and [PAIR] in components, "Component graph differs")
    require(all(stats[k] == summary[k] for k in stats if k not in ("training_ready", "actually_assigned_holdout_components")) and
            len(components) >= 5 and len(authentic) >= 10 and summary["training_ready"] and split["training_ready"], "Pilot gate closed")
    role_sizes = roles(authentic, split)
    require(len(role_sizes) == 4 and len(summary["authentic_source_families"]) >= 5 and len(summary["authentic_functional_task_groups"]) >= 5,
            "Insufficient group/label diversity")
    controls = []
    for label in ("duplicate", "omitted", "stale v20 roles"):
        bad = copy.deepcopy(split)
        if label == "duplicate":
            bad["folds"][0]["train"].append(bad["folds"][0]["test"][0])
        elif label == "omitted":
            bad["folds"][0]["validation"].pop()
        else:
            bad = read(RUN / "dataset/verified-architecture-comparisons-v20/splits.json")
        try:
            roles(authentic, bad)
        except ValueError:
            controls.append(label)
            continue
        raise ValueError(f"Undetected negative control {label}")
    prior = read(RUN / "training/source-architecture-conditioned-pilot/summary.json")["independent_families_by_split"]
    require(sorted({g["provenance"]["family"] for g in corpus if g["split"]=="train"}) == sorted(prior["train"]), "Encoder ancestry changed")
    aliases = {"secworks_aes": "aes"}
    exposure = {r["comparison_id"]: sorted(set(prior["train"]) & {aliases.get(f, f) for f in r["source_family_identity"]}) for r in authentic}
    require(not exposure[PAIR] and "aes" in prior["test"] and not any(identity(aes)&identity(r) for r in authentic if r["comparison_id"] != PAIR),
            "Secworks folds or pretrained family attribution incorrect")
    return {"status":"passed", "driver":ref(Path(__file__)), "manifest":ref(path/"manifest.json"), "checks":checks, "checks_passed":len(checks),
            "checks_failed":0, "training_ready":True, "authentic_pair_count":len(authentic), "components":components, "conservative_folds":role_sizes,
            "rejected_negative_controls":controls, "prior_structural_family_overlap_by_pair":exposure, "pretrained_ancestry":prior,
            "structural_family_aliases":aliases, "scope":"small exploratory retrospective head on five repository/task components",
            "aes_source_and_gate_formal_obligations":100, "aes_formal_mutations":8, "aes_simulation_mutations":4,
            "aes_replay_comparisons":len(rb["checks"])}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    path = a.dataset.resolve()
    out = a.out or path / "quality-audit.json"
    if out.exists():
        raise FileExistsError(out)
    res = audit(path)
    save(out, res)
    print(res["checks_passed"], "artifact checks", len(res["components"]), "components")
