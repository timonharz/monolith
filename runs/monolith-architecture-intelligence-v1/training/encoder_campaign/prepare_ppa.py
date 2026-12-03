"""Admit existing verified labels, preserving task/technology and missing-target masks."""
import argparse
import itertools
import math
from collections import Counter
from pathlib import Path
from common import RUN, HERE, checked, read, ref, save, digest
from build_n4_verified_v18 import rows
from source_outcome_development import load, original_graph, _universal_candidate
from circuit_semantics_v4 import extract

TARGETS = ("area", "period", "latency_cycles", "throughput", "combinational_delay")


def all_refs(obj):
    if isinstance(obj, dict):
        if "path" in obj and "sha256" in obj: checked(obj)
        for value in obj.values(): all_refs(value)
    elif isinstance(obj, list):
        for value in obj: all_refs(value)


def top_of(raw):
    modules = raw["modules"]
    tops = [name for name, m in modules.items() if int(str(m.get("attributes", {}).get("top", "0")), 2)]
    if not tops:
        subs = {c["type"] for m in modules.values() for c in m.get("cells", {}).values()}
        tops = sorted(set(modules) - subs)
    if len(tops) != 1: raise ValueError("Ambiguous source graph top")
    return tops[0]


def main(out):
    manifest, index, source, old, raw_old, programs = load()
    observations = manifest["observations"]
    examples = manifest["examples"]
    evidence = list(manifest["original_data"])
    repositories = {}
    for folder in ("verified-combinational-comparisons-v3", "verified-arbiter-comparisons-v2"):
        path = RUN / "dataset" / folder
        audit = read(path / "quality-audit.json")
        if audit["status"] != "passed": raise ValueError("Qualified-outcome gate closed")
        evidence += [ref(path / "comparisons.jsonl"), ref(path / "quality-audit.json")]
        for pair in rows(path / "comparisons.jsonl"):
            all_refs(pair)
            combinational = "combinational" in folder
            if combinational and not pair["label_eligible"]: raise ValueError("Unqualified combinational labels")
            ids = []
            for c in pair["candidates"]:
                if "repository" in c: repositories[c["source_family"], c["source_commit"]] = c["repository"]
                key = c["candidate_id"]; ids.append(key)
                if key in observations: raise ValueError("Unreconciled duplicate candidate identity")
                hierarchy = c["graph_reference"] if combinational else c["hierarchical_netlist"]
                raw = read(checked(hierarchy)); top = top_of(raw)
                provenance = {"family": c["source_family"], "source_commit": c["source_commit"], "license_spdx": c["license_spdx"]}
                source[key] = extract(raw, top, key, provenance)
                # The inverse-S-box schema stores repository URLs in its shared
                # pinned source manifest instead of repeating them per candidate.
                adapted = dict(c)
                if combinational and "repository" not in adapted:
                    adapted["repository"] = repositories[c["source_family"], c["source_commit"]]
                if not combinational:
                    same_commit_repos = {repo for (family, commit), repo in repositories.items() if commit == c["source_commit"]}
                    if len(same_commit_repos) != 1: raise ValueError("Ambiguous arbiter source repository")
                    adapted.update(repository=next(iter(same_commit_repos)), graph_reference=hierarchy, rtl_source_hashes=[c["original_module"]])
                raw_old[key] = original_graph(adapted)[0]
                old[key] = _universal_candidate(raw_old[key], key)
                old[key]["condition"] = {"values": {}}; old[key]["measurement_labels"] = {}
                if combinational:
                    p = c["performance"]
                    if c["timing"]["qualification_status"] != "qualified" or any(c["timing"]["electrical_violations"].values()):
                        raise ValueError("Combinational timing is not electrical-clean")
                    observations[key] = {"area": p["mapped_area_library_units"], "combinational_delay": p["combinational_critical_path_ns"],
                        "period": None, "latency_cycles": None, "throughput": None, "receipt": c["outcome_artifact"]}
                else:
                    if c["source_to_final_map"]["status"] != "pass" or any(c["electrical_violations"].values()):
                        raise ValueError("Arbiter qualification failed")
                    observations[key] = {"area": c["area_library_units"], "period": c["operating_period_ns"],
                        "combinational_delay": None, "latency_cycles": None, "throughput": None, "receipt": pair["qualification_receipt"]}
            # One stored orientation per pair; the trainer may use the exact
            # measured inverse as augmentation, always within this contract.
            for parent, candidate in itertools.combinations(ids, 2):
                examples.append({"id": "extra-" + parent + "--" + candidate, "parent": parent, "candidate": candidate,
                    "component": "aes", "task": pair["functional_task_group"], "tier": "authentic_source",
                    "cohort": "combinational" if combinational else "sequential_arbiter",
                    "admission": "Exploratory training under user request; verified labels retained in their own target channel. Original flags unchanged.",
                    "original_exclusion": pair["training_exclusion_reason"]})
    out.mkdir(parents=True, exist_ok=False); (out / "graphs").mkdir()
    graph_refs = {}
    for i, key in enumerate(sorted(source)):
        source[key]["condition"] = {"values": {}}; source[key]["measurement_labels"] = {}
        graph_refs[key] = {}
        for name, view in (("source", source[key]), ("old", old[key])):
            p = out / "graphs" / f"{i:03d}-{name}.json"; save(p, view); graph_refs[key][name] = ref(p)
        graph_refs[key]["nodes_source"] = len(source[key]["nodes"])
        graph_refs[key]["nodes_old"] = len(old[key]["nodes"])
    for ex in examples:
        parent, candidate = observations[ex["parent"]], observations[ex["candidate"]]
        ex["split"] = "validation" if ex["component"] == "uart" else "train"
        ex["target"] = [math.log(candidate[k] / parent[k]) if candidate.get(k) is not None and parent.get(k) is not None else None for k in TARGETS]
        ex["target_mask"] = [v is not None for v in ex["target"]]
        ex["constraints"] = [math.log(parent["area"]), math.log(parent.get("period") or parent["combinational_delay"])]
        ex["cohort"] = ex.get("cohort", "sequential_transaction")
        t = 1 if ex["target"][1] is not None else 4
        delta = [ex["target"][0], ex["target"][t]]
        ex["timing_feasible"] = delta[1] <= 0
        ex["pareto_class"] = 0 if all(v <= 0 for v in delta) and any(v < 0 for v in delta) else 2 if all(v >= 0 for v in delta) and any(v > 0 for v in delta) else 1
        ex["program"] = programs.get(ex["candidate"])
        ex["functional_group"] = ex["parent"]
    for obs in observations.values(): all_refs(obs)
    save(out / "manifest.json", {"status": "qualified_exploratory_training", "driver": ref(Path(__file__)),
        "protocol": ref(HERE / "protocol.md"), "previous_admission": {k: v for k, v in manifest.items() if k not in {"examples", "observations"}},
        "evidence": evidence, "graphs": graph_refs, "observations": observations, "examples": examples, "targets": list(TARGETS),
        "counts": {"architectures": len(source), "relative_outcomes": len(examples), "by_split": dict(Counter(e["split"] for e in examples)),
            "by_component": dict(Counter(e["component"] for e in examples)), "by_cohort": dict(Counter(e["cohort"] for e in examples)),
            "known_targets": {k: sum(e["target_mask"][i] for e in examples) for i, k in enumerate(TARGETS)}},
        "excluded": {"unpaired_real1_measurements": "41 records have no paired correctness result; structure only.",
            "generated_N2_pilot": "Separate generated proof scope; not admitted to this authentic-source policy study.",
            "sha3": "All 26 outcomes reserved for label-held-out development scoring; earlier inspection explicitly disclosed."},
        "power_labels": 0, "original_files_modified": False})
    print("Prepared", len(source), "measured architectures and", len(examples), "relative verified outcomes", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
