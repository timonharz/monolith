"""Audit source labels, physical artifacts, historical rows and component-held-out roles."""
import argparse
import copy
import itertools
from pathlib import Path

from build_n4_verified_v18 import OBJECTIVES, RUN, checked, counts, preference, read, ref, rows, save
from build_uart_verified_v20 import PAIR, PARENT, PROTOCOL, QUAL, TIER
from validate_verified_architecture_comparisons_v1 import canonical_sha, check_artifact, expected_front, validate_candidate


def require(condition, message):
    if not condition:
        raise ValueError(message)


def identity(row):
    items = {("family", x) for x in row["source_family_identity"]}
    items.add(("task", row["functional_task_group"]))
    for candidate in row["candidates"]:
        items.add(("repository", candidate["repository"].lower().rstrip("/")))
        items.add(("candidate", candidate["candidate_id"]))
        items.update(("source_sha", file["sha256"]) for file in candidate["rtl_source_hashes"])
    return items


def independent_components(authentic):
    pending = {r["comparison_id"]: identity(r) for r in authentic}
    components = []
    while pending:
        first = next(iter(pending))
        shared = pending.pop(first)
        ids = [first]
        while True:
            neighbors = [i for i in pending if shared & pending[i]]
            if not neighbors:
                break
            for i in neighbors:
                shared.update(pending.pop(i))
                ids.append(i)
        components.append(sorted(ids))
    return sorted(components)


def roles(authentic, split):
    pairs = {r["comparison_id"]: r for r in authentic}
    heldout = []
    for f in split["folds"]:
        names = ("train", "validation", "test")
        for n in names:
            require(f[n] and len(set(f[n])) == len(f[n]), "Empty or duplicated partition")
        joined = [p for n in names for p in f[n]]
        require(sorted(joined) == sorted(pairs), "Overlapping, missing or unqualified pair in fold")
        blocks = {n: {pairs[p]["study_group"] for p in f[n]} for n in names}
        require(blocks["train"] == set(f["train_groups"]) and blocks["validation"] == {f["validation_group"]}
                and blocks["test"] == {f["test_group"]}, "Study groups overlap roles")
        for a, b in itertools.combinations(names, 2):
            left = set().union(*(identity(pairs[p]) for p in f[a]))
            right = set().union(*(identity(pairs[p]) for p in f[b]))
            require(not (left & right) and not (blocks[a] & blocks[b]), "Candidate, RTL, repository, task or group leakage")
        for n in names:
            forencich = [p for p in f[n] if any("github.com/alexforencich/" in c["repository"] for c in pairs[p]["candidates"])]
            require(len(forencich) in (0, 2), "Forencich related repositories straddle roles")
        heldout.extend(f["test"])
    require(sorted(heldout) == sorted(pairs), "Need one held-out prediction per authentic pair")
    require(split["primary_test_group"] == "uart", "Primary held-out family changed")
    return {f["test_group"]: {n: len(f[n]) for n in ("train", "validation", "test")} for f in split["folds"]}


def audit(path):
    manifest = read(path / "manifest.json")
    checks = []
    for key in ("records", "summary", "quarantine"):
        pointer = {"path": manifest[key + "_path"], "sha256": manifest[key + "_sha256"]}
        check_artifact(pointer, key, checks)
        require(checked(pointer).parent == path, "Artifact located outside requested release")
    check_artifact({"path": manifest["builder_path"], "sha256": manifest["builder_sha256"]}, "builder", checks)
    for pointer in [*manifest["parent_artifacts"], manifest["split_manifest"], manifest["protocol"], manifest["new_qualification"]]:
        check_artifact(pointer, pointer["path"], checks)
    require(manifest["protocol"] == ref(PROTOCOL) and manifest["new_qualification"] == ref(QUAL), "Wrong release protocol")
    table = rows(path / "comparisons.jsonl")
    pre = rows(PARENT / "comparisons.jsonl")
    require(len(table) == manifest["record_count"] == len(pre) + 1 and table[-1]["comparison_id"] == PAIR,
            "Release has unexpected rows")
    metadata = {"data_split", "training_eligible", "training_exclusion_reason", "training_scope", "study_group"}
    for previous, current in zip(pre, table[:-1], strict=True):
        require({k: v for k, v in previous.items() if k not in metadata} ==
                {k: v for k, v in current.items() if k not in metadata}, "Historical evidence changed")
        if previous["provenance_tier"] != TIER:
            require(previous == current, "Generated diagnostic was changed")
    require((PARENT / "quarantined-comparisons.jsonl").read_bytes() == (path / "quarantined-comparisons.jsonl").read_bytes(),
            "Quarantine changed")
    require(len({r["comparison_id"] for r in table}) == len(table), "Duplicate pair")
    all_graphs = rows(RUN / "dataset/source-architecture/graphs.jsonl")
    graph_map = {g["record_id"]: g for g in all_graphs}
    authentic = [r for r in table if r["provenance_tier"] == TIER]
    for r in table:
        cs = r["candidates"]
        require(len(cs) == 2 and r["performance_is_not_scalarized"], "Invalid comparison")
        require(canonical_sha(r["functional_contract"]["definition"]) == r["functional_contract"]["sha256"], "Contract changed")
        if "pair_formal_equivalence" in r:
            require(r["pair_formal_equivalence"]["status"] == "pass", "Failed pair proof")
            check_artifact(r["pair_formal_equivalence"]["receipt"], "pair proof", checks)
        require(len({c["functional_contract_sha256"] for c in cs}) == 1 and
                len({c["technology"]["library_sha256"] for c in cs}) == 1 and
                len({(c["timing"]["timing_policy_sha256"], c["timing"]["reference_clock_period_ns"]) for c in cs}) == 1,
                "Unmatched contract, technology or timing")
        for c in cs:
            validate_candidate(c, r["provenance_tier"], checks, graph_map)
        for k, metric in OBJECTIVES.items():
            direction = "higher_is_better" if "operations_per_second" in metric else "lower_is_better"
            correct = preference(cs, metric, direction)
            require(correct["preferred_candidate_id"] == r["objective_preferences"][k]["preferred_candidate_id"],
                    "Incorrect objective preference")
        require(expected_front(cs) == r["pareto_front_area_period_latency_throughput"], "Incorrect Pareto label")
        if r["provenance_tier"] == TIER:
            require(r["training_eligible"] and r["label_eligible"] and r["data_split"] == "component_cross_validation",
                    "Unaudited supervised label")
        else:
            require(r["provenance_tier"] == "D_verified_generated_descendant_diagnostic_only" and not r["training_eligible"],
                    "Invalid diagnostic admission")
    independent = independent_components(authentic)
    summary = read(path / "summary.json")
    strict = counts(table)
    for key in ("authentic_pair_count", "authentic_source_families", "authentic_functional_task_groups",
                "distinct_authentic_architectures", "pareto_dominant_authentic_pairs", "pareto_tradeoff_authentic_pairs"):
        require(strict[key] == summary[key], f"Count mismatch for {key}")
    require(independent == sorted(summary["leakage_components"]) == sorted(strict["leakage_components"]), "Split graph changed")
    require(len(authentic) >= 10 and len(independent) >= 5 and len(summary["authentic_source_families"]) >= 5
            and len(summary["authentic_functional_task_groups"]) >= 5 and summary["training_ready"] is True, "Pilot gate closed")
    split = read(checked(manifest["split_manifest"]))
    sized = roles(authentic, split)
    for wrong in ("leak", "omit"):
        corrupt = copy.deepcopy(split)
        if wrong == "leak":
            corrupt["folds"][0]["train"].append(corrupt["folds"][0]["test"][0])
        else:
            corrupt["folds"][0]["validation"].pop()
        try:
            roles(authentic, corrupt)
        except ValueError:
            continue
        raise ValueError("Split audit accepted a corrupted fold")
    prior_families = sorted({g["provenance"]["family"] for g in all_graphs if g["split"] == "train"})
    checkpoint_summary = read(RUN / "training/source-architecture-conditioned-pilot/summary.json")
    require(prior_families == sorted(checkpoint_summary["independent_families_by_split"]["train"]), "Encoder provenance differs")
    overlap = {r["comparison_id"]: sorted(set(prior_families) & set(r["source_family_identity"])) for r in authentic}
    require(not overlap[PAIR], "Primary UART family appears in pretrained encoder data")
    return {"status": "passed", "driver": ref(Path(__file__)), "manifest": ref(path / "manifest.json"),
            "checks_passed": len(checks), "checks_failed": 0, "checks": checks, "training_ready": True,
            "scope": "small component-held-out ranking head only", "authentic_pair_count": len(authentic),
            "independent_components": independent, "conservative_folds": sized, "negative_split_controls_rejected": 2,
            "pretrained_encoder_structural_train_families": prior_families, "prior_structural_family_overlap_by_pair": overlap}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    dataset = args.dataset.resolve()
    target = args.out or (dataset / "quality-audit.json")
    result = audit(dataset)
    if target.exists():
        raise FileExistsError(target)
    save(target, result)
    print(result["checks_passed"], "artifact checks", len(result["independent_components"]), "repository/task components")
