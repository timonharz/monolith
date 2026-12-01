"""Authentic-source hierarchical learning and auditable graph composition.

Observed source graphs supervise the VAE; generated/executable graphs are never
admitted. The compiler-action bridge reuses supervised node, parent, edge and
observed-count distributions, with no independently untrained action heads.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import resource
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from .architecture_model import ArchitectureModelConfig, HierarchicalArchitectureVAE
from .learning import parameter_count, resolve_device, seed_everything
from .real_learning import _digest, _save, _write

VERSION = "monolith-architecture-learner-v03"
FEATURES = ("width", "depth", "latency", "read_ports", "write_ports", "signed", "input_width", "output_width", "payload_bits")
CONDITIONS = ("matrix_size", "input_width", "accumulator_width", "signed", "compute_units", "banks", "storage_bits", "objective_latency", "objective_area")
DEFAULT_SPLITS = {"nvdla_cmac": "train", "voldemoriarty_matmul": "train", "alexforencich_dsp": "test"}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _attribute(node, name):
    aliases = {"input_width":"input_bits", "output_width":"output_bits"}
    return node.get(name, node.get(aliases.get(name,""), node.get("attributes", {}).get(name)))


def _number(value):
    return float(value) if isinstance(value, (int, float, bool)) and math.isfinite(float(value)) else None


def _features(node):
    result = []
    for name in FEATURES:
        value = _number(_attribute(node, name))
        result.append(value if value is None or name == "signed" else math.log1p(max(0, value)))
    return result


def _condition(record=None, workload=None, constraints=None):
    record, workload, constraints = record or {}, workload or {}, constraints or {}
    source_workload = record.get("workload") or {}
    arithmetic = record.get("arithmetic", record.get("observed_arithmetic", {})) or {}
    values = {"matrix_size": workload.get("size", workload.get("N", workload.get("matrix_size", source_workload.get("size", source_workload.get("N", source_workload.get("matrix_size")))))),
              "input_width": workload.get("input_bits", arithmetic.get("input_bits", arithmetic.get("input_width"))),
              "accumulator_width": workload.get("accumulator_bits", workload.get("acc_bits", arithmetic.get("accumulator_bits", arithmetic.get("accumulator_width")))),
              "signed": workload.get("signed", arithmetic.get("signed")),
              "compute_units": min([constraints[key] for key in ("max_units","max_compute_units") if key in constraints],default=None), "banks": constraints.get("max_banks"),
              "storage_bits": min([constraints[key] for key in ("max_storage_bits","max_register_bits") if key in constraints],default=None),
              "objective_latency": None, "objective_area": None}
    if record:
        nodes = record["nodes"]
        arithmetic_nodes = [node for node in nodes if node["kind"] in {"mul","mac"}]
        for condition_name, feature_name in (("input_width","payload_bits"),("signed","signed")):
            observed = {_number(_attribute(node,feature_name)) for node in arithmetic_nodes}
            if values[condition_name] is None and len(observed)==1 and None not in observed:
                values[condition_name] = next(iter(observed))
        arithmetic_groups = {group["id"] for group in _groups(record) if group.get("kind") in {"mac_region","dot_product"}}
        sum_widths = [_number(_attribute(node,"output_width")) for node in nodes if node["kind"]=="add" and node.get("parent") in arithmetic_groups]
        if values["accumulator_width"] is None and sum_widths and all(width is not None for width in sum_widths):
            values["accumulator_width"] = max(sum_widths)
        values.update(compute_units=sum(node["kind"] in {"mul", "mac", "add"} for node in nodes),
                      banks=sum(node["kind"] == "bank" for node in nodes))
        banks = [node for node in nodes if node["kind"] == "bank"]
        sizes = [(_number(_attribute(node, "width")), _number(_attribute(node, "depth"))) for node in banks]
        values["storage_bits"] = sum(w * d for w, d in sizes) if sizes and all(w is not None and d is not None for w, d in sizes) else None
    # No training source claims an optimization objective. Runtime objectives
    # remain explicitly extrapolative conditioning, never fabricated labels.
    objective = constraints.get("objective")
    if objective in ("latency", "area", "balanced"):
        values["objective_latency"] = float(objective in ("latency", "balanced"))
        values["objective_area"] = float(objective in ("area", "balanced"))
    result = []
    for name in CONDITIONS:
        value = _number(values[name])
        result.append(value if value is None or name in {"signed", "objective_latency", "objective_area"} else math.log1p(max(0, value)))
    return result


def _normalizer(rows):
    width = len(rows[0])
    mean, std, count = [], [], []
    for i in range(width):
        values = [row[i] for row in rows if row[i] is not None]
        mean.append(float(np.mean(values)) if values else 0.)
        std.append(max(float(np.std(values)), 1e-3) if values else 1.)
        count.append(len(values))
    return {"mean": mean, "std": std, "observed_counts": count, "fit_split": "train"}


def _normalize(values, stats):
    # Never activate random, never-supervised input weights for dimensions
    # absent from every training source. The contract still enforces N/budgets.
    known = np.asarray([value is not None and stats["observed_counts"][i] > 0 for i, value in enumerate(values)], dtype=bool)
    raw = np.asarray([value if value is not None else stats["mean"][i] for i, value in enumerate(values)])
    result = ((raw - stats["mean"]) / stats["std"]).astype(np.float32)
    result[~known] = 0
    return result, known


def _family(record):
    return str(record.get("provenance", {}).get("family", record.get("family", "")))


def _groups(record):
    groups = copy.deepcopy(record.get("hierarchy") or [])
    if not groups:
        # A bookkeeping root is not an invented hardware component.
        groups = [{"id": "__observed_root__", "kind": "module", "parent": None}]
    return groups


def _edge_kind(edge):
    return str(edge.get("kind", edge.get("role", edge.get("port", "data"))))


def _pair_transfers(record):
    """Preserve parallel typed ports as a complete sorted compound category."""
    pairs = defaultdict(list)
    for edge in record.get("edges",[]):
        pairs[edge["src"],edge["dst"]].append(edge)
    result = []
    for (source,destination),edges in pairs.items():
        components = sorted((_edge_kind(edge),int(edge.get("width",0))) for edge in edges)
        kind = components[0][0] if len(components)==1 else "parallel:"+json.dumps(components,separators=(",",":"))
        result.append({"src":source,"dst":destination,"kind":kind,"width":sum(width for role,width in components),
                       "multiplicity":len(edges),"components":components})
    return result


def _verify_source(record):
    """Validate lineage against pinned upstream blobs and the source manifest."""
    from .architecture_sources import architecture_source_catalog
    provenance = record["provenance"]
    family = _family(record)
    entry = architecture_source_catalog().get(family)
    if not entry or entry.get("training_eligible") is not True:
        raise ValueError("Architecture source family is absent from the reviewed admission catalog")
    if provenance.get("source_commit",provenance.get("commit")) != entry["commit"]:
        raise ValueError("Architecture source commit does not match its pinned upstream catalog")
    for prefix in ("source_manifest","source_preparation"):
        path, digest = provenance.get(prefix+"_path"), provenance.get(prefix+"_sha256")
        if not path or not digest or not Path(path).is_file() or _sha(path) != digest:
            raise ValueError("Architecture source manifest/preparation lineage changed")
    files = provenance.get("source_files", provenance.get("files", []))
    if not isinstance(files,list) or not all(isinstance(value,dict) for value in files):
        raise ValueError("Architecture source provenance needs original file paths and hashes")
    indexed = {value.get("relative_path"):value for value in files}
    if not set(entry["files"]).issubset(indexed):
        raise ValueError("Architecture provenance omits pinned original source files")
    for name,expected_blob in entry["files"].items():
        file = indexed[name]
        path = Path(file["path"])
        if not path.is_file(): raise ValueError("An original architecture source file disappeared")
        raw = path.read_bytes()
        actual_sha = hashlib.sha256(raw).hexdigest()
        blob = hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
        if actual_sha != file.get("sha256") or blob != expected_blob:
            raise ValueError("Original source bytes differ from the pinned architecture manifest")
    hierarchy = provenance.get("hierarchical_json", provenance.get("source_netlist_json"))
    expected = provenance.get("hierarchy_sha256",provenance.get("hierarchical_json_sha256",provenance.get("source_netlist_sha256")))
    if not hierarchy or not expected or not Path(hierarchy).is_file() or _sha(hierarchy) != expected:
        raise ValueError("Observed architecture lacks a verified elaborated source hierarchy")
    job_path = Path(hierarchy).parent / "result.json"
    if not job_path.is_file(): raise ValueError("Observed architecture has no source elaboration manifest")
    job = json.loads(job_path.read_text())
    if job.get("status") != "complete" or job.get("output_sha256",{}).get(Path(hierarchy).name) != expected:
        raise ValueError("Source hierarchy does not match its completed elaboration manifest")
    for path,digest in job.get("specification",{}).get("source",{}).get("dependency_sha256",{}).items():
        if not Path(path).is_file() or _sha(path) != digest:
            raise ValueError("An original elaboration dependency changed")
    if any(not node.get("source_reference") for node in record["nodes"]):
        raise ValueError("Observed components must retain their exact source references")
    # Provenance alone cannot make a mutated graph authentic. Reconstruct the
    # observation independently from verified upstream elaboration artifacts.
    from .architecture_extraction import extract_observed_architecture, architecture_source_views
    preparation = json.loads(Path(provenance["source_preparation_path"]).read_text())
    designs = [design for design in preparation["designs"] if design["design_id"] == provenance.get("design_id")]
    if len(designs) != 1 or designs[0]["family"] != family or designs[0].get("training_eligible") is not True:
        raise ValueError("Observed design is not admitted by its original source preparation")
    reconstructed = extract_observed_architecture(designs[0],source_preparation=provenance["source_preparation_path"])
    return {view["source_group"]:view for view in architecture_source_views(reconstructed)}


def _assert_observed_record(record, original_views):
    original = original_views.get(record.get("source_group"))
    if original is None: raise ValueError("Architecture is not an observed source-defined hierarchy region")
    fields = ("schema_version","mode","nodes","edges","hierarchy","boundary","source_top","source_group",
              "complete_parent_design","extraction_method","view_id","workload","program","arithmetic","observed_arithmetic")
    if _digest({key:record.get(key) for key in fields}) != _digest({key:original.get(key) for key in fields}):
        raise ValueError("Architecture content differs from deterministic authentic source extraction; mutations are not pretraining records")


def _read_corpus(corpus, family_splits=None):
    if isinstance(corpus, (str, Path)):
        path = Path(corpus)
        value = [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.suffix == ".jsonl" else json.loads(path.read_text())
    else:
        value = copy.deepcopy(corpus)
    if isinstance(value, dict):
        if "records_path" in value or "graphs_path" in value:
            return _read_corpus(value.get("records_path",value.get("graphs_path")), family_splits)
        value = value.get("graphs", value.get("records", [value]))
    records, excluded, checked_sources = [], [], {}
    splits = {**DEFAULT_SPLITS, **(family_splits or {})}
    for source in value:
        record = copy.deepcopy(source)
        provenance = record.get("provenance", {})
        if record.get("training_eligible") is not True:
            excluded.append({"family": _family(record), "reason": "training_eligible is not explicitly true"})
            continue
        if (record.get("mode") != "observed" or provenance.get("authentic_source") is not True
                or provenance.get("augmentation") or provenance.get("ai_generated")
                or provenance.get("inference_only") or record.get("program")):
            raise ValueError("Architecture training accepts only provenance-admitted authentic observed source graphs")
        if not record.get("nodes") or not _family(record):
            raise ValueError("Observed architecture needs nodes and source-family provenance")
        source_identity = _digest({key:provenance.get(key) for key in ("family","source_commit","commit","source_files","files","hierarchical_json","source_netlist_json","hierarchy_sha256","source_netlist_sha256")})
        if source_identity not in checked_sources:
            checked_sources[source_identity] = _verify_source(record)
        _assert_observed_record(record,checked_sources[source_identity])
        record["split"] = record.get("split") or splits.get(_family(record))
        if record["split"] not in {"train", "validation", "test"}:
            raise ValueError("Every admitted source family needs an explicit whole-family split")
        record["observation_id"] = str(record.get("observation_id", record.get("view_id", record.get("graph_id", record.get("id", _digest(record))))))
        records.append(record)
    if not records or not any(record["split"] == "train" for record in records):
        raise ValueError("No eligible authentic architecture training records")
    family_sides, parent_sides = defaultdict(set), defaultdict(set)
    for record in records:
        family_sides[_family(record)].add(record["split"])
        parent = record["provenance"].get("parent_design", _family(record))
        parent_sides[parent].add(record["split"])
    if any(len(sides) > 1 for sides in [*family_sides.values(), *parent_sides.values()]):
        raise ValueError("A source family or parent leaks across architecture splits")
    if len({record["observation_id"] for record in records}) != len(records):
        raise ValueError("Repeated architecture observation IDs would silently upsample source data")
    return records, excluded


def _label(record, name):
    value = record.get("labels", {}).get(name)
    if (not isinstance(value, dict) or record.get("complete_source_hierarchy") is not True
            or value.get("scope") != "complete_observed_architecture"
            or value.get("scope_id") != record.get("observation_id")
            or value.get("evidence_class") not in {"eda_measurement", "eda_derived", "physical_measurement"}
            or not value.get("source_evaluation_id") or not value.get("unit")
            or (value["evidence_class"] != "physical_measurement" and not value.get("tool"))):
        return None
    return _number(value.get("value"))


def _fit(records, seed, hidden):
    training = [record for record in records if record["split"] == "train"]
    nodes = [node for record in training for node in record["nodes"]]
    labels = sorted({name for record in training for name in record.get("labels", {}) if _label(record, name) is not None})
    label_stats, contexts = {}, {}
    for name in labels:
        entries = [record["labels"][name] for record in training if _label(record, name) is not None]
        keys = ("evidence_class", "tool", "unit", "technology", "conditions_id")
        unique = {_digest({key: value.get(key) for key in keys}) for value in entries}
        if len(unique) != 1:
            raise ValueError("Incompatible source measurement contexts cannot supervise one target")
        contexts[name] = {key: entries[0].get(key) for key in keys}
        values = [value["value"] for value in entries]
        label_stats[name] = {"mean": float(np.mean(values)), "std": max(float(np.std(values)), 1e-3), "observed_count": len(values)}
    vocabulary = {"node_kinds": sorted({node["kind"] for node in nodes}),
                  "group_kinds": sorted({group.get("kind", "module") for record in training for group in _groups(record)}),
                  "edge_kinds": sorted({edge["kind"] for record in training for edge in _pair_transfers(record)}) or ["data"]}
    counts = [[len(record["nodes"]), len(_groups(record)), sum(node["kind"] == "bank" for node in record["nodes"])] for record in training]
    motif_edges = Counter()
    motif_groups = []
    for record in training:
        node_map = {node["id"]: node for node in record["nodes"]}
        for edge in record.get("edges", []):
            motif_edges[node_map[edge["src"]]["kind"], node_map[edge["dst"]]["kind"], _edge_kind(edge)] += 1
        for group in _groups(record):
            members = [node for node in record["nodes"] if node.get("parent") == group["id"]]
            if members:
                member_ids = {node["id"] for node in members}
                links = [edge for edge in record.get("edges",[]) if edge["src"] in member_ids and edge["dst"] in member_ids]
                adjacency = {identifier:set() for identifier in member_ids}
                for edge in links:
                    adjacency[edge["src"]].add(edge["dst"]); adjacency[edge["dst"]].add(edge["src"])
                while member_ids:
                    start = min(member_ids)
                    connected, pending = set(), [start]
                    while pending:
                        current = pending.pop()
                        if current in connected: continue
                        connected.add(current); pending.extend(adjacency[current]-connected)
                    member_ids -= connected
                    selected = [node for node in members if node["id"] in connected]
                    if not any(node["kind"] in {"mul","mac","add","subtract"} for node in selected): continue
                    positions = {node["id"]:index for index,node in enumerate(selected)}
                    motif_groups.append({"observation_id":record["observation_id"],"family":_family(record),"source_group":group["id"],
                        "motif_id":_digest([record["observation_id"],group["id"],sorted(connected)]),
                        "kind_counts":dict(Counter(node["kind"] for node in selected)),"node_count":len(selected),
                        "node_kinds":[node["kind"] for node in selected],"parent_kind":group.get("kind","module"),
                        "edges":[{"src":positions[edge["src"]],"dst":positions[edge["dst"]],"kind":_edge_kind(edge),"width":edge.get("width")}
                                 for edge in links if edge["src"] in connected and edge["dst"] in connected]})
    return {"version": VERSION, "schema_version": "monolith-architecture-v03", "vocabulary": vocabulary,
            "model_config": ArchitectureModelConfig(len(vocabulary["node_kinds"]), len(vocabulary["edge_kinds"]), len(vocabulary["group_kinds"]),
                                                     hidden=hidden, features=len(FEATURES), label_targets=len(labels)).to_dict(),
            "feature_names": list(FEATURES), "condition_names": list(CONDITIONS),
            "feature_normalizer": _normalizer([_features(node) for node in nodes]),
            "condition_normalizer": _normalizer([_condition(record) for record in training]),
            "node_frequencies": dict(Counter(node["kind"] for node in nodes)),
            "edge_frequencies": dict(Counter(edge["kind"] for record in training for edge in _pair_transfers(record))),
            "edge_representation":"Directed pair presence plus transfer category; parallel ports retain the complete sorted (role,width) multiset in a compound category and summed width, never last-edge overwrite.",
            "observed_count_vectors": counts, "empirical_motifs": {"groups": motif_groups,
                "typed_edges": [{"source_kind": a, "destination_kind": b, "edge_kind": c, "count": count} for (a,b,c),count in sorted(motif_edges.items())]},
            "label_targets": labels, "label_normalizers": label_stats, "label_contexts": contexts,
            "seed_map": {"initialization": seed, "shuffle": seed + 1009, "latent_sampling": seed + 2003},
            "scope": "Authentic observed graph reconstruction; execution schedules and matrix decompositions are never fabricated training labels."}


def encode_architectures(records, metadata):
    vocab = metadata["vocabulary"]
    b, n, g = len(records), max(len(record["nodes"]) for record in records), max(len(_groups(record)) for record in records)
    f, c = len(FEATURES), len(CONDITIONS)
    result = {"types": np.full((b, n), len(vocab["node_kinds"]) + 1, np.int64),
              "features": np.zeros((b, n, 2*f), np.float32), "feature_targets": np.zeros((b, n, f), np.float32),
              "feature_mask": np.zeros((b, n, f), bool), "mask": np.zeros((b, n), bool),
              "type_targets": np.full((b, n), -1, np.int64), "parent_targets": np.zeros((b, n), np.int64),
              "membership": np.zeros((b, n, g), np.float32), "adjacency": np.zeros((b, n, n), np.float32),
              "edge_types": np.full((b, n, n), len(vocab["edge_kinds"]), np.int64),
              "edge_targets": np.full((b, n, n), -1, np.int64), "edge_width": np.zeros((b, n, n), np.float32),
              "edge_multiplicity": np.zeros((b,n,n),np.int64),
              "group_types": np.full((b, g), len(vocab["group_kinds"]) + 1, np.int64),
              "group_targets": np.full((b, g), -1, np.int64), "group_mask": np.zeros((b, g), bool),
              "group_parent_targets": np.full((b, g), -1, np.int64), "group_adjacency": np.zeros((b, g, g), np.float32),
              "condition": np.zeros((b, 2*c), np.float32), "counts": np.zeros((b, 3), np.float32),
              "labels": np.zeros((b, len(metadata["label_targets"])), np.float32),
              "label_mask": np.zeros((b, len(metadata["label_targets"])), bool)}
    for row, record in enumerate(records):
        groups = _groups(record)
        group_ids = {group["id"]: i for i, group in enumerate(groups)}
        node_ids = {node["id"]: i for i, node in enumerate(record["nodes"])}
        if len(node_ids) != len(record["nodes"]) or len(group_ids) != len(groups):
            raise ValueError("Duplicate observed node/hierarchy IDs")
        for i, group in enumerate(groups):
            kind = group.get("kind", "module")
            index = vocab["group_kinds"].index(kind) if kind in vocab["group_kinds"] else len(vocab["group_kinds"])
            result["group_types"][row, i], result["group_mask"][row, i] = index, True
            if index < len(vocab["group_kinds"]): result["group_targets"][row, i] = index
            if group.get("parent") is not None:
                if group["parent"] not in group_ids: raise ValueError("Observed hierarchy references an absent parent")
                parent = group_ids[group["parent"]]
                result["group_parent_targets"][row, i] = parent
                result["group_adjacency"][row, parent, i] = 1
        for i, node in enumerate(record["nodes"]):
            kind = node["kind"]
            index = vocab["node_kinds"].index(kind) if kind in vocab["node_kinds"] else len(vocab["node_kinds"])
            result["types"][row, i], result["mask"][row, i] = index, True
            if index < len(vocab["node_kinds"]): result["type_targets"][row, i] = index
            parent = group_ids.get(node.get("parent"), 0)
            if node.get("parent") is not None and node["parent"] not in group_ids: raise ValueError("Observed node references an absent hierarchy parent")
            result["parent_targets"][row, i] = parent
            result["membership"][row, i, parent] = 1
            values, known = _normalize(_features(node), metadata["feature_normalizer"])
            result["features"][row, i] = np.concatenate((values, known))
            result["feature_targets"][row, i], result["feature_mask"][row, i] = values, known
        for edge in _pair_transfers(record):
            if edge["src"] not in node_ids or edge["dst"] not in node_ids: raise ValueError("Observed transfer references an absent component")
            src, dst = node_ids[edge["src"]], node_ids[edge["dst"]]
            kind = edge["kind"]
            index = vocab["edge_kinds"].index(kind) if kind in vocab["edge_kinds"] else len(vocab["edge_kinds"])
            result["adjacency"][row, src, dst] = 1
            result["edge_types"][row, src, dst] = index
            result["edge_multiplicity"][row,src,dst] = edge["multiplicity"]
            if index < len(vocab["edge_kinds"]): result["edge_targets"][row, src, dst] = index
            result["edge_width"][row, src, dst] = math.log1p(max(0, float(edge.get("width", 0))))
        values, known = _normalize(_condition(record), metadata["condition_normalizer"])
        result["condition"][row] = np.concatenate((values, known))
        result["counts"][row] = np.log1p([len(record["nodes"]), len(groups), sum(node["kind"] == "bank" for node in record["nodes"])])
        for column, name in enumerate(metadata["label_targets"]):
            value = _label(record, name)
            label = record.get("labels", {}).get(name, {})
            if value is not None and all(label.get(key) == expected for key, expected in metadata["label_contexts"][name].items()):
                stats = metadata["label_normalizers"][name]
                result["labels"][row, column] = (value-stats["mean"])/stats["std"]
                result["label_mask"][row, column] = True
    return {key: torch.from_numpy(value) for key, value in result.items()}


def _device(batch, device):
    return {key: value.to(device) for key, value in batch.items()}


def architecture_loss(output, batch, beta=.01):
    zero = output["node_logits"].sum()*0
    valid = batch["type_targets"] >= 0
    node = F.cross_entropy(output["node_logits"][valid], batch["type_targets"][valid]) if valid.any() else zero
    parent = F.cross_entropy(output["parent_logits"][batch["mask"]], batch["parent_targets"][batch["mask"]])
    known_groups = batch["group_targets"] >= 0
    group = F.cross_entropy(output["group_logits"][known_groups], batch["group_targets"][known_groups]) if known_groups.any() else zero
    parent_groups = batch["group_parent_targets"] >= 0
    if parent_groups.any():
        group = group + F.cross_entropy(output["group_parent_logits"][parent_groups], batch["group_parent_targets"][parent_groups])
    pairs = batch["mask"][:, :, None] & batch["mask"][:, None, :]
    positive = pairs & batch["adjacency"].bool()
    negative = pairs & ~batch["adjacency"].bool()
    edge = zero
    if positive.any(): edge = edge + .5*F.softplus(-output["edge_presence_logits"][positive]).mean()
    if negative.any(): edge = edge + .5*F.softplus(output["edge_presence_logits"][negative]).mean()
    known_edges = positive & (batch["edge_targets"] >= 0)
    if known_edges.any(): edge = edge + F.cross_entropy(output["edge_kind_logits"][known_edges], batch["edge_targets"][known_edges])
    if positive.any(): edge = edge + .1*F.smooth_l1_loss(output["edge_width_prediction"][positive], batch["edge_width"][positive])
    features = F.smooth_l1_loss(output["feature_prediction"][batch["feature_mask"]], batch["feature_targets"][batch["feature_mask"]]) if batch["feature_mask"].any() else zero
    counts = F.smooth_l1_loss(output["log_count_prediction"], batch["counts"])
    kl_global = -.5*(1 + output["global_logvar"] - output["global_mean"].square() - output["global_logvar"].exp()).mean()
    local = -.5*(1 + output["local_logvar"] - output["local_mean"].square() - output["local_logvar"].exp()).mean(-1)
    kl_local = local[batch["group_mask"]].mean()
    label = F.smooth_l1_loss(output["label_prediction"][batch["label_mask"]], batch["labels"][batch["label_mask"]]) if batch["label_mask"].any() else zero
    loss = node + parent + group + edge + .25*features + .25*counts + beta*(kl_global+kl_local) + label
    return loss, {"node": float(node.detach().cpu()), "parent": float(parent.detach().cpu()), "hierarchy": float(group.detach().cpu()),
                  "edge": float(edge.detach().cpu()), "features": float(features.detach().cpu()), "counts": float(counts.detach().cpu()),
                  "kl": float((kl_global+kl_local).detach().cpu()), "engineering_label": float(label.detach().cpu()), "loss": float(loss.detach().cpu())}


def load_architecture_model(checkpoint, device="auto"):
    saved = torch.load(Path(checkpoint), map_location="cpu", weights_only=False)
    if saved.get("version") != VERSION: raise ValueError("Unsupported architecture checkpoint")
    model = HierarchicalArchitectureVAE(ArchitectureModelConfig(**saved["model_config"]))
    model.load_state_dict(saved["state_dict"])
    model.to(resolve_device(device)).eval()
    return model, saved


@torch.no_grad()
def _evaluate(model, metadata, records, device):
    model.eval()
    examples = []
    prior = max(metadata["node_frequencies"], key=metadata["node_frequencies"].get)
    for record in records:
        batch = _device(encode_architectures([record], metadata), device)
        output = model(batch, sample=False)
        predicted = output["node_logits"].argmax(-1)[0]
        targets = batch["type_targets"][0]
        known = targets >= 0
        edges = batch["adjacency"].bool()[0]
        scores = output["edge_presence_logits"][0]
        examples.append({"observation_id": record["observation_id"], "family": _family(record), "split": record["split"],
                         "nodes": len(record["nodes"]), "known_nodes": int(known.sum()), "unknown_nodes": int((~known).sum()),
                         "correct_nodes": int(((predicted == targets) & known).sum()),
                         "frequency_correct_nodes": sum(node["kind"] == prior for node in record["nodes"]),
                         "parent_correct": int((output["parent_logits"].argmax(-1) == batch["parent_targets"]).sum()),
                         "positive_edges": int(edges.sum()), "negative_edges": int((~edges).sum()),
                         "observed_typed_transfers":int(batch["edge_multiplicity"].sum()),"parallel_transfer_pairs":int((batch["edge_multiplicity"]>1).sum()),
                         "edge_true_positive": int(((scores > 0) & edges).sum()),
                         "edge_true_negative": int(((scores <= 0) & ~edges).sum())})
    def summarize(group):
        total = Counter()
        for row in group:
            total.update({key: value for key, value in row.items() if isinstance(value, int)})
        return {"observations": len(group), **dict(total), "node_accuracy": total["correct_nodes"]/max(1,total["nodes"]),
                "known_node_accuracy": total["correct_nodes"]/max(1,total["known_nodes"]),
                "frequency_node_accuracy": total["frequency_correct_nodes"]/max(1,total["nodes"]),
                "parent_accuracy": total["parent_correct"]/max(1,total["nodes"]),
                "edge_balanced_accuracy": .5*(total["edge_true_positive"]/max(1,total["positive_edges"])+total["edge_true_negative"]/max(1,total["negative_edges"]))}
    return {"by_split": {split: summarize([row for row in examples if row["split"] == split]) for split in sorted({row["split"] for row in examples})},
            "by_family": {family: summarize([row for row in examples if row["family"] == family]) for family in sorted({row["family"] for row in examples})},
            "examples": examples, "scope": "Deterministic posterior graph reconstruction, not masked recovery, prior generation quality, or functional correctness."}


def train_architecture_model(corpus, run_dir, *, epochs=20, device="auto", seed=11, hidden=96,
                             batch_size=2, learning_rate=1e-3, resume=True, family_splits=None):
    """Train only admitted observed architectures; fixed epochs, no test tuning."""
    import fcntl
    if epochs < 1 or batch_size < 1: raise ValueError("epochs and batch_size must be positive")
    records, excluded = _read_corpus(corpus, family_splits)
    root = Path(run_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".architecture-training.lock").open("a+") as lock:
        try: fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error: raise RuntimeError("Another architecture training process owns this run") from error
        return _train(records, excluded, root, epochs, device, seed, hidden, batch_size, learning_rate, resume)


def _train(records, excluded, root, epochs, device, seed, hidden, batch_size, learning_rate, resume):
    checkpoint = root / "architecture-checkpoints/latest.pt"
    initial = root / "architecture-checkpoints/initial.pt"
    summary_path = root / "architecture-training/summary.json"
    chosen = resolve_device(device)
    digest = _digest(records)
    config = dict(seed=seed, hidden=hidden, batch_size=batch_size, learning_rate=learning_rate)
    code = {"architecture_learning":_sha(__file__),"architecture_model":_sha(Path(__file__).with_name("architecture_model.py"))}
    start_epoch, updates, history, base_seconds = 0, 0, [], 0.
    if checkpoint.exists():
        if not resume: raise ValueError("Refusing to overwrite architecture checkpoint")
        model, metadata = load_architecture_model(checkpoint, str(chosen))
        if metadata["dataset_digest"] != digest or metadata["training_configuration"] != config or metadata.get("code_sha256") != code:
            raise ValueError("Architecture corpus or training configuration changed")
        if not initial.exists() or _sha(initial) != metadata["initial_checkpoint_sha256"]:
            raise ValueError("Paired untrained architecture checkpoint changed or disappeared")
        start_epoch, updates, history = metadata["epoch"], metadata["gradient_updates"], metadata["history"]
        base_seconds = metadata["training_total_seconds"]
        if epochs < start_epoch: raise ValueError("Cannot resume to an earlier epoch")
        if epochs == start_epoch and summary_path.exists():
            saved_summary = json.loads(summary_path.read_text())
            if (saved_summary.get("epochs")==start_epoch and saved_summary.get("dataset_digest")==digest
                    and saved_summary.get("checkpoint_sha256")==_sha(checkpoint)
                    and saved_summary.get("training_configuration")==config and saved_summary.get("code_sha256")==code):
                return {**saved_summary,"new_gradient_updates":0}
    else:
        seed_everything(seed)
        metadata = _fit(records, seed, hidden)
        model = HierarchicalArchitectureVAE(ArchitectureModelConfig(**metadata["model_config"])).to(chosen)
        metadata.update(dataset_digest=digest, training_configuration=config, initial_checkpoint=str(initial),
                        state_dict=model.state_dict(), epoch=0, gradient_updates=0, history=[], control="untrained",code_sha256=code)
        if initial.exists():
            prior = torch.load(initial, map_location="cpu", weights_only=False)
            if prior["dataset_digest"] != digest or prior["training_configuration"] != config or prior.get("code_sha256")!=code:
                raise ValueError("Existing initialization belongs to another architecture study")
            model.load_state_dict(prior["state_dict"])
        else: _save(initial, metadata)
        metadata["initial_checkpoint_sha256"] = _sha(initial)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    shuffle = np.random.default_rng(seed + 1009)
    if start_epoch:
        optimizer.load_state_dict(metadata["optimizer_state"])
        shuffle.bit_generator.state = metadata["rng_state"]["shuffle"]
        torch.set_rng_state(metadata["rng_state"]["torch_cpu"])
        if chosen.type == "mps" and metadata["rng_state"].get("torch_mps") is not None:
            torch.mps.set_rng_state(metadata["rng_state"]["torch_mps"])
    else: seed_everything(seed + 2003)
    before = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    initial_updates = updates
    training = [record for record in records if record["split"] == "train"]
    started = time.monotonic()
    for epoch in range(start_epoch, epochs):
        model.train()
        values = []
        for indices in np.array_split(shuffle.permutation(len(training)), math.ceil(len(training)/batch_size)):
            batch = _device(encode_architectures([training[int(i)] for i in indices], metadata), chosen)
            optimizer.zero_grad(set_to_none=True)
            loss, diagnostics = architecture_loss(model(batch), batch)
            if not torch.isfinite(loss): raise ValueError("Non-finite architecture reconstruction loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            updates += 1
            values.append(diagnostics)
        history.append({"epoch": epoch+1, "training": {key: float(np.mean([item[key] for item in values])) for key in values[0]}})
        rng = {"shuffle": shuffle.bit_generator.state, "torch_cpu": torch.get_rng_state(),
               "torch_mps": torch.mps.get_rng_state() if chosen.type == "mps" else None}
        metadata.update(state_dict=model.state_dict(), optimizer_state=optimizer.state_dict(), epoch=epoch+1,
                        gradient_updates=updates, history=history, rng_state=rng, control="trained",
                        training_total_seconds=base_seconds+time.monotonic()-started)
        _save(checkpoint, metadata)
        _write(root / "architecture-training/history.json", history)
    controls = {"trained": _evaluate(model, metadata, records, chosen)}
    initial_model, initial_metadata = load_architecture_model(initial, str(chosen))
    controls["untrained"] = _evaluate(initial_model, initial_metadata, records, chosen)
    delta = math.sqrt(sum(float((value.detach().cpu()-before[key]).double().square().sum()) for key,value in model.state_dict().items()))
    initial_state = initial_model.state_dict()
    total_delta = math.sqrt(sum(float((value.detach().cpu()-initial_state[key].detach().cpu()).double().square().sum()) for key,value in model.state_dict().items()))
    unknown_conditions = [name for name,count in zip(CONDITIONS, metadata["condition_normalizer"]["observed_counts"]) if count == 0]
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    summary = {"version": VERSION, "status": "complete", "checkpoint": str(checkpoint), "initial_checkpoint": str(initial),
               "dataset_digest": digest, "epochs": epochs, "gradient_updates": updates, "new_gradient_updates": updates-initial_updates,
               "parameter_count": parameter_count(model), "device": str(chosen), "dtype": "float32",
               "training_total_seconds": metadata["training_total_seconds"], "weights_changed": total_delta>0, "weight_delta_l2": total_delta,
               "weights_changed_this_invocation":delta>0,"checkpoint_sha256":_sha(checkpoint),"code_sha256":code,"training_configuration":config,
               "split_counts": dict(Counter(record["split"] for record in records)),
               "families_by_split": {split: sorted({_family(record) for record in records if record["split"] == split}) for split in sorted({record["split"] for record in records})},
               "independent_training_families": len({_family(record) for record in training}), "excluded_records": excluded,
               "vocabulary": metadata["vocabulary"], "feature_normalizer": metadata["feature_normalizer"],
               "condition_normalizer": metadata["condition_normalizer"], "unobserved_condition_dimensions": unknown_conditions,
               "supervised_measurement_targets": metadata["label_targets"], "seed_map": metadata["seed_map"], "controls": controls,
               "process_lifetime_peak_rss_bytes": int(rss if sys.platform == "darwin" else rss*1024),
               "limitations": ["Few independent real source families; correlated source-module views are not independent architectures.",
                               "No independent validation family is required: epochs are fixed before test evaluation.",
                               "Reconstruction does not establish valid prior generation, function, architectural novelty or performance improvement.",
                               "Unobserved neural condition dimensions are masked; workload and resource limits still constrain the shared compiler grammar.",
                               "Generated candidates never enter the authentic pretraining corpus; MPS bitwise reproducibility is not promised."]}
    _write(summary_path, summary)
    return summary


def _namespace_seed(seed, label):
    return int(_digest([seed, label])[:12], 16)


@torch.no_grad()
def _proposal_surface(checkpoint, workload, constraints, seed, method, device):
    metadata = torch.load(Path(checkpoint), map_location="cpu", weights_only=False)
    if metadata.get("version") != VERSION: raise ValueError("Unsupported architecture checkpoint")
    if method not in {"trained", "untrained", "random", "empirical"}: raise ValueError("Unsupported architecture proposal method")
    output = None
    actual_checkpoint = str(checkpoint)
    slots = 96
    caps = [int(constraints[key]) for key in ("max_units","max_compute_units") if key in constraints]
    size = int(workload.get("size",workload.get("N",workload.get("matrix_size",2))))
    groups = min(8,min(caps) if caps else max(8,size*size))
    if groups < 1: raise ValueError("At least one physical arithmetic unit is required")
    if method in {"trained", "untrained"}:
        actual_checkpoint = metadata["initial_checkpoint"] if method == "untrained" else str(checkpoint)
        if method == "untrained" and _sha(actual_checkpoint) != metadata["initial_checkpoint_sha256"]:
            raise ValueError("Untrained architecture control has changed")
        model, model_metadata = load_architecture_model(actual_checkpoint, device)
        chosen = next(model.parameters()).device
        generator = torch.Generator(device="cpu").manual_seed(_namespace_seed(seed, "shared_prior_latents"))
        global_z = torch.randn((1, model.config.global_latent), generator=generator).to(chosen)
        local_z = torch.randn((1, groups, model.config.local_latent), generator=generator).to(chosen)
        values, known = _normalize(_condition(workload=workload, constraints=constraints), model_metadata["condition_normalizer"])
        condition = torch.tensor(np.concatenate((values, known))[None], dtype=torch.float32, device=chosen)
        decoded = model.decode(global_z, local_z, condition, slots)
        output = {key: value.detach().cpu().numpy()[0] for key,value in decoded.items()
                  if key in {"node_logits", "parent_logits", "edge_presence_logits", "edge_kind_logits", "log_count_prediction"}}
    return metadata, output, slots, groups, actual_checkpoint


def sample_architecture_decisions(matrix_size, seed, method, checkpoint, constraints, *, device="auto",
                                  temporary_bank_scorer=None, surface_provider=None, choice_policy=None):
    """Sample one full shared-grammar decision record; never retry or repair.

    All methods select from exactly the same contract-valid action options.
    Neural scores are reused VAE reconstruction distributions, not labels for
    fabricated source execution schedules. This bridge is an inference policy.

    An optional temporary_bank_scorer receives the current decomposition,
    resource counts, a dependency-ready pair and per-option write capacity.
    It returns one finite score per option. The default preserves the frozen
    policy; the extra input is logged separately from the original VAE scores.
    """
    n = int(matrix_size)
    if n not in {2,4,8} and not (surface_provider is not None and 1 <= n <= 8):
        raise ValueError("The original grammar supports 2, 4 and 8; the explicit scaling interface supports integers 1 through 8")
    constraints = copy.deepcopy(constraints or {})
    unit_caps = [int(constraints[key]) for key in ("max_units","max_compute_units") if key in constraints]
    max_units = min(unit_caps) if unit_caps else max(8,n*n)
    max_banks = int(constraints.get("max_banks",16))
    constraints["max_units"] = max_units
    if max_units < 1 or max_banks < 4: raise ValueError("The shared grammar requires arithmetic capacity and at least A/B/C/temp banks")
    from .architecture_graph import matmul_workload
    workload = matmul_workload(n)
    metadata, surface, slots, max_groups, actual_checkpoint = (
        surface_provider.begin(checkpoint, workload, constraints, seed, method, device) if surface_provider is not None
        else _proposal_surface(checkpoint, workload, constraints, seed, method, device))
    rng = random.Random(_namespace_seed(seed, "shared_grammar_choices"))
    motif_rng = random.Random(_namespace_seed(seed, "empirical_module_motifs"))
    vocabulary = metadata["vocabulary"]["node_kinds"]
    motifs = metadata["empirical_motifs"]["groups"]
    sampled_motifs = [motif_rng.choice(motifs) if motifs else {"kind_counts": metadata["node_frequencies"]} for _ in range(slots)]
    trace = []

    def prepare_surface():
        nonlocal surface
        if surface_provider is not None and method in {"trained", "untrained"}:
            surface = surface_provider.refresh(trace)

    def kind_score(slot, kind):
        if method == "random": return 0.
        if method == "empirical":
            counts = sampled_motifs[slot % slots]["kind_counts"]
            if kind == "mac" and not counts.get("mac"):
                return .5*math.log(counts.get("mul",0)+1)+.3*math.log(counts.get("add",0)+1)+.2*math.log(counts.get("bank",0)+1)
            return math.log(counts.get(kind,0)+1)
        prepare_surface()
        values = surface["node_logits"][slot % slots]
        values = values - np.logaddexp.reduce(values)
        if kind in vocabulary: return float(values[vocabulary.index(kind)])
        if kind == "mac" and "mul" in vocabulary and "add" in vocabulary:
            # An executable MAC is a verified primitive composition of real
            # arithmetic/storage motifs, not a fabricated training example.
            return .5*kind_score(slot,"mul")+.3*kind_score(slot,"add")+.2*kind_score(slot,"bank")
        return -20.

    def edge_score(src, dst, src_kind="mul", dst_kind="add"):
        if method == "random": return 0.
        if method == "empirical":
            motif = sampled_motifs[dst%slots]
            source_kind = "mul" if src_kind=="mac" else src_kind
            destination_kind = "add" if dst_kind=="mac" else dst_kind
            candidates_a = [i for i,kind in enumerate(motif.get("node_kinds",[])) if kind==source_kind]
            candidates_b = [i for i,kind in enumerate(motif.get("node_kinds",[])) if kind==destination_kind]
            if not candidates_a or not candidates_b: return math.log(.1)
            a,b = candidates_a[src%len(candidates_a)],candidates_b[dst%len(candidates_b)]
            matching = sum(edge["src"]==a and edge["dst"]==b for edge in motif["edges"])
            return math.log(matching+.1)
        prepare_surface()
        score = float(surface["edge_presence_logits"][src % slots, dst % slots])
        # Typed-transfer confidence is supervised on observed transfer roles.
        kinds = surface["edge_kind_logits"][src % slots, dst % slots]
        confidence = float(kinds.max()-np.logaddexp.reduce(kinds))
        return -float(np.logaddexp(0., -score)) + .25*confidence

    def count_score(value, column, scale=1.):
        if method == "random": return 0.
        if method == "empirical":
            options = metadata["observed_count_vectors"]
            desired = float(options[_namespace_seed(seed, "count_vector") % len(options)][column])*scale
            expected = math.log1p(max(0,desired))
        else:
            prepare_surface()
            expected = float(surface["log_count_prediction"][column]) + math.log(max(.05,scale))
        return -.5*(math.log1p(value)-expected)**2

    def choose(name, options, scores, heads, context=None, decision_input=None):
        if not options: raise ValueError("No admissible option for " + name)
        if choice_policy is not None:
            scores = list(choice_policy(name, copy.deepcopy(options), list(scores), copy.deepcopy(context), copy.deepcopy(trace)))
            if len(scores) != len(options):
                raise ValueError("Choice policy must score the identical admissible options")
        scores = [float(value) for value in scores]
        if not all(math.isfinite(value) for value in scores): raise ValueError("Non-finite decoder score")
        maximum = max(scores)
        weights = [math.exp(max(-60,score-maximum)) for score in scores]
        index = rng.choices(range(len(options)), weights=weights, k=1)[0]
        trace.append({"decision": name, "context": context, "options": copy.deepcopy(options), "scores": scores,
                      "selected_index": index, "selected": copy.deepcopy(options[index]),
                      "supervised_decoder_heads": heads if method in {"trained","untrained"} else [],
                      "scoring_method": method, "forced_by_contract": len(options)==1,
                      "empirical_scope":"Connected observed module-motif-conditioned composition; not literal source RTL transplantation" if method=="empirical" else None})
        if decision_input is not None:
            trace[-1]["decision_input"] = copy.deepcopy(decision_input)
            trace[-1]["score_source"] = ("external_temporary_bank_scorer" if temporary_bank_scorer is not None
                                         else "unchanged_frozen_decoder_bridge")
        if surface_provider is not None:
            trace[-1]["predecision_context"] = surface_provider.describe(trace[:-1])
            trace[-1]["score_bridge_scope"] = "Source-supervised graph completion scores; not authentic action-choice labels"
        return options[index]

    sizes, orders, trees = [], [], []
    operation_counts = Counter(mul=0,mac=0,add=0)
    logical_slot = 0
    for output in range(n*n):
        remaining, chunks = n, []
        while remaining:
            options = list(range(1,remaining+1))
            scores = [kind_score(logical_slot,"mul" if length==1 else "mac")
                      + (length-1)/max(1,n)*edge_score(logical_slot,logical_slot,"mac","mac") for length in options]
            length = choose("chunk_length",options,scores,["node_logits","edge_presence_logits","edge_kind_logits"],{"output":output,"remaining_k":remaining})
            chunks.append(length)
            remaining -= length
            operation_counts["mul" if length==1 else "mac"] += length
            logical_slot += length
        sizes.append(chunks)
        available, order = list(range(n)), []
        while available:
            previous = order[-1] if order else output
            selected = choose("k_order",available,[edge_score(previous,k,"bank","mul") for k in available],
                              ["edge_presence_logits","edge_kind_logits"],{"output":output,"position":len(order)})
            order.append(selected); available.remove(selected)
        orders.append(order)
        active = [(index,index,"mul" if length==1 else "mac") for index,length in enumerate(chunks)]
        while len(active)>1:
            pairs = [(i,j) for i in range(len(active)) for j in range(i+1,len(active))]
            scores = [edge_score(active[i][1],logical_slot,active[i][2],"add")
                      + edge_score(active[j][1],logical_slot,active[j][2],"add") for i,j in pairs]
            i,j = choose("reduction_pair",pairs,scores,["edge_presence_logits","edge_kind_logits"],{"output":output,"active_terms":len(active)})
            combined = ([active[i][0],active[j][0]],logical_slot,"add")
            active = [value for index,value in enumerate(active) if index not in (i,j)] + [combined]
            logical_slot += 1; operation_counts["add"] += 1
        trees.append(active[0][0])
    used_kinds = [kind for kind in ("mul","mac","add") if operation_counts[kind]]
    if len(used_kinds)>max_units: raise ValueError("Chosen composition needs more primitive kinds than the physical-unit budget permits")
    counts, remaining = {"mul":0,"mac":0,"add":0}, max_units
    for index,kind in enumerate(used_kinds):
        maximum = min(operation_counts[kind],remaining-(len(used_kinds)-index-1))
        options = list(range(1,maximum+1))
        scale = (math.exp(kind_score(index,kind)) if method in {"trained","untrained"} else
                 (metadata["node_frequencies"].get(kind,0)+1)/(sum(metadata["node_frequencies"].values())+len(vocabulary)))
        counts[kind] = choose("unit_count",options,[count_score(value,0,scale) for value in options],["log_count_prediction","node_logits"],{"kind":kind})
        remaining -= counts[kind]
    total_operations = sum(operation_counts.values())
    address_counts = {"A":n*n,"B":n*n,"C":n*n,"temp":total_operations-n*n}
    bank_counts, remaining = {}, max_banks
    for index,tensor in enumerate(("A","B","C","temp")):
        maximum = min(max(1,address_counts[tensor]), remaining-(3-index))
        options = list(range(1,maximum+1))
        scores = [count_score(value,2,.25) for value in options]
        decision_input = None
        if tensor == "temp":
            from .architecture_decision_context import temporary_bank_input
            decision_input = temporary_bank_input(n, sizes, orders, counts, bank_counts, options, scores)
            if temporary_bank_scorer is not None:
                scores = list(temporary_bank_scorer(copy.deepcopy(decision_input)))
                if len(scores) != len(options):
                    raise ValueError("Temporary-bank scorer must return one score per option")
        bank_counts[tensor] = choose("bank_count",options,scores,
                                     ["log_count_prediction"],{"tensor":tensor},decision_input=decision_input)
        remaining -= bank_counts[tensor]
    group_options = list(range(1,min(max_groups,sum(counts.values())+sum(bank_counts.values()))+1))
    group_count = choose("hierarchy_group_count",group_options,[count_score(value,1) for value in group_options],["log_count_prediction"])

    def assignments(name, count, choices, score_function, heads):
        result, unused = [], set(range(choices))
        for index in range(count):
            options = sorted(unused) if count-index == len(unused) else list(range(choices))
            selected = choose(name,options,[score_function(index,option) for option in options],heads,{"index":index,"remaining_unused":len(unused)})
            result.append(selected); unused.discard(selected)
        return result

    unit_assignments = {kind: assignments("unit_assignment_"+kind,operation_counts[kind],counts[kind],
                        lambda index,unit,kind=kind: kind_score(unit,kind)+edge_score(index,unit,kind,kind),
                        ["node_logits","edge_presence_logits","edge_kind_logits"]) if counts[kind] else [] for kind in counts}
    bank_assignments = {tensor: assignments("bank_assignment_"+tensor,address_counts[tensor],bank_counts[tensor],
                        lambda index,bank: kind_score(bank,"bank")+edge_score(bank,index,"bank","mul"),
                        ["node_logits","edge_presence_logits","edge_kind_logits"]) for tensor in bank_counts}
    def parent_score(slot,parent):
        if method == "random": return 0.
        if method == "empirical": return math.log(sampled_motifs[(slot+parent)%slots]["node_count"]+1) if motifs else 0.
        prepare_surface()
        return float(surface["parent_logits"][slot%slots,parent])
    hierarchy = {}
    offset = 0
    for kind,count in [*counts.items(),("bank",sum(bank_counts.values()))]:
        hierarchy[kind] = [choose("hierarchy_parent",list(range(group_count)),[parent_score(offset+i,parent) for parent in range(group_count)],
                                  ["parent_logits"],{"kind":kind,"unit":i}) for i in range(count)]
        offset += count
    decisions = {"chunk_sizes":sizes,"k_orders":orders,"reduction_trees":trees,"unit_counts":counts,
                 "unit_assignments":unit_assignments,"bank_counts":bank_counts,"bank_assignments":bank_assignments,
                 "read_ports":2,"write_ports":1,"hierarchy_groups":group_count,"hierarchy_assignments":hierarchy}
    return {"decisions":decisions,"decision_trace":trace,"provenance":{
        "method":method,"checkpoint":actual_checkpoint,"checkpoint_sha256":_sha(actual_checkpoint),
        "training_dataset_digest":metadata["dataset_digest"],"authentic_source":False,"augmentation":True,"inference_only":True,
        "seed":seed,"latent_seed":_namespace_seed(seed,"shared_prior_latents"),
        "sampled_empirical_motif_ids":[item.get("motif_id") for item in sampled_motifs] if method=="empirical" else [],
        "score_bridge":"Source-supervised component, hierarchy, transfer and observed-count decoder distributions applied to the shared execution grammar; no trained execution-schedule labels.",
        "deterministic_constraints":["Exact signed8/acc32 matrix contract and K coverage","MAC chunks and binary-add reduction semantics",
                                     "Supported primitive kinds and finite resource limits","Every selected physical unit/bank receives a task/address",
                                     "Compiler schedules chosen hardware; no fallback architecture"],
        "unsupported_neural_condition_dimensions":[name for name,count in zip(CONDITIONS,metadata["condition_normalizer"]["observed_counts"]) if count==0]}}


def propose_architectures(checkpoint, workload, constraints, count, seed, *, method="trained", device="auto"):
    """Return exactly count raw successes/errors; never hide rejected proposals."""
    from .architecture_graph import build_architecture
    if count < 1: raise ValueError("A positive raw proposal count is required")
    n = workload.get("size",workload.get("N",workload.get("matrix_size"))) if isinstance(workload,dict) else int(workload)
    records = []
    for index in range(count):
        proposal_seed = _namespace_seed(seed,["proposal",index])
        row = {"proposal":index+1,"method":method,"seed":proposal_seed,"status":"rejected",
               "architecture":None,"decisions":None,"decision_trace":[],"error":None,
               "provenance":{"authentic_source":False,"augmentation":True,"inference_only":True}}
        try:
            sampled = sample_architecture_decisions(n,proposal_seed,method,checkpoint,constraints,device=device)
            row.update(sampled)
            row["architecture"] = build_architecture(workload,sampled["decisions"],constraints=constraints)
            row["status"] = "proposed"
        except (ValueError,KeyError,TypeError,OverflowError) as error:
            row["error"] = str(error)
        records.append(row)
    return records
