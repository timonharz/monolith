"""Bind existing edit programs to real source regions and deduplicate within contracts."""
import copy
from collections import Counter, defaultdict
from pathlib import Path
import networkx as nx
from common import RUN, HERE, checked, read, ref, save
from prepare_structure_v4 import semantic_graph, incidence
from typed_source_edits import development_bindings, bind_operations

base = RUN / "dataset/encoder-ppa-training-v1/manifest.json"
out = RUN / "dataset/encoder-ppa-training-v2"
manifest = read(base)
index = read(RUN / "dataset/verified-circuit-inputs-v5/index.json")
out.mkdir(parents=True, exist_ok=False); (out / "conditioned").mkdir()
fingerprints = {}; graphs = {}; duplicate_examples = []; admitted = []; seen = defaultdict(list)
for i, (key, entry) in enumerate(manifest["graphs"].items()):
    view = read(checked(entry["source"]))
    g = semantic_graph(view)
    fingerprint = nx.weisfeiler_lehman_graph_hash(g, node_attr="label", edge_attr="label", iterations=4)
    fingerprints[key] = fingerprint; graphs[key] = g
    entry["source_semantic_fingerprint"] = fingerprint
for i, ex in enumerate(manifest["examples"]):
    key = ex["candidate"]
    bucket = (ex["parent"], ex["task"], ex["cohort"], fingerprints[key])
    duplicate = None
    for previous in seen[bucket]:
        if nx.vf2pp_is_isomorphic(incidence(graphs[key]), incidence(graphs[previous["candidate"]]), node_label="label"):
            duplicate = previous; break
    if duplicate:
        if ex["target"] != duplicate["target"]: raise ValueError("Structurally identical candidate has inconsistent measured labels")
        duplicate_examples.append({"example": ex["id"], "representative": duplicate["id"]}); continue
    seen[bucket].append(ex); admitted.append(ex)
    if ex["program"]:
        view = read(checked(manifest["graphs"][key]["source"]))
        raw = read(checked(index["graphs"][key]["source_hierarchy"]))
        conditioned = bind_operations(view, raw, development_bindings(view, raw, ex["program"]))
        target = out / "conditioned" / f"{i:03d}.json"; save(target, conditioned)
        manifest["graphs"][key]["source"] = ref(target)
        ex["edit_features"] = conditioned["edit_condition"]["values"]
        ex["edit_region_nodes"] = len(conditioned["edit_condition"]["affected_nodes"])
    else:
        ex["edit_features"] = [0.] * 16; ex["edit_region_nodes"] = 0
manifest.update(driver=ref(Path(__file__)), derived_from=ref(base), examples=admitted,
                structural_duplicates=duplicate_examples, counts={**manifest["counts"], "relative_outcomes": len(admitted),
                "by_split": dict(Counter(e["split"] for e in admitted))})
save(out / "manifest.json", manifest)
print("Bound source edit regions; retained", len(admitted), "outcomes after", len(duplicate_examples), "exact duplicates", flush=True)
