"""Train-only, provenance-aware masked learning on real RTL graph regions.

There are no analytical v0 targets here. Missing engineering labels are masked,
and graph regions never count as independently designed processors. Generated
edits require a separate EDA verifier; the neural decoder is not that verifier.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import resource
import sys
import tempfile
import time

import numpy as np
import torch
from torch.nn import functional as F

from .learning import parameter_count, resolve_device, seed_everything
from .real_model import RealMaskedGraphModel, RealModelConfig
from .tensors import Normalizer

VERSION = "monolith-real-masked-v1"
FEATURE_NAMES = ("log_input_width", "log_output_width", "log_input_ports", "log_output_ports", "sequential")
_MODEL_CACHE = {}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        torch.save(value, name)
        with open(name, "rb") as stream:
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _split(record):
    value = record.get("split", "")
    return "validation" if value == "val" else value


def _parent(record):
    provenance = record["provenance"]
    return provenance.get("parent_design", provenance.get("parent_design_id", provenance["design_id"]))


def _kind(node):
    value = str(node.get("cell_type", ""))
    # Hierarchical instance names are source identifiers, not transferable cell
    # semantics. Preserve them in the source graph, but never feed them here.
    return value if value.startswith("$") and not value.startswith("$paramod") else "__module_instance__"


def _role(name):
    value = str(name).upper()
    if value in ("A", "B", "S", "D", "Q", "Y"):
        return value
    if value in ("CLK", "C", "CLOCK") or "CLK" in value or "CLOCK" in value:
        return "CLOCK"
    if "RST" in value or "RESET" in value or value in ("ARST", "SRST"):
        return "RESET"
    if value in ("EN", "E", "CE", "ENABLE") or value.endswith("_EN"):
        return "ENABLE"
    return "OTHER"


def _nodes(record):
    return sorted(record["nodes"], key=lambda node: int(node["id"]))


def _features(node):
    ports = list(node.get("ports", {}).values())
    inputs = [p for p in ports if p.get("direction") in ("input", "inout")]
    outputs = [p for p in ports if p.get("direction") in ("output", "inout")]
    width = lambda p: int(p.get("width", len(p.get("bits", []))))
    return [math.log1p(max(0, float(node.get("input_width", sum(map(width, inputs)))))),
            math.log1p(max(0, float(node.get("output_width", sum(map(width, outputs)))))),
            math.log1p(len(inputs)), math.log1p(len(outputs)), float(bool(node.get("sequential")))]


def _records(records_or_jsonl):
    if isinstance(records_or_jsonl, (str, Path)):
        path = Path(records_or_jsonl)
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    else:
        records = list(records_or_jsonl)
    usable = []
    for record in records:
        if not record.get("trainable", True):
            continue
        if record.get("sample_kind") != "authentic_rtl_view":
            raise ValueError("Real-1 learning accepts authentic_rtl_view records only, never generated candidates")
        provenance = record.get("provenance", {})
        if provenance.get("augmentation") or provenance.get("augmented") or record.get("augmentation"):
            raise ValueError("Augmented variants are excluded from the authentic-source pretraining corpus")
        if not record.get("nodes") or _split(record) not in ("train", "validation", "test"):
            raise ValueError("Every trainable RTL region needs nodes and an explicit train/validation/test split")
        if not provenance.get("family") or not provenance.get("design_id"):
            raise ValueError("Every RTL region requires parent design and family provenance")
        usable.append(record)
    if not usable:
        raise ValueError("No trainable authentic RTL graph records")
    return usable


def _audit(records):
    for field in ("family", "design_id", "parent_design"):
        groups = defaultdict(set)
        for record in records:
            groups[str(_parent(record) if field == "parent_design" else record["provenance"][field])].add(_split(record))
        leaked = {group: sorted(splits) for group, splits in groups.items() if len(splits) > 1}
        if leaked:
            raise ValueError(f"RTL {field} leakage across splits: {leaked}")
    identities = defaultdict(set)
    for record in records:
        identities[str(record.get("view_id", _digest(record)))].add(_split(record))
    if any(len(splits) > 1 for splits in identities.values()):
        raise ValueError("Identical RTL view IDs cross dataset splits")
    return {"passed": True, "family_and_parent_disjoint": True,
            "scope": "Independent parent families, not a claim that shared circuit motifs are absent."}


def _label(record, name):
    item = record.get("labels", {}).get(name)
    if not isinstance(item, dict):
        return None
    evidence = item.get("evidence_class", item.get("quality_tier"))
    complete = record.get("complete_module", record.get("is_complete_module", False))
    if complete is not True or item.get("scope") != "complete_module":
        return None
    if evidence not in ("eda_derived", "eda_measurement", "physical_measurement"):
        return None
    if not item.get("source_evaluation_id") or not item.get("unit"):
        return None
    if evidence != "physical_measurement" and not item.get("tool"):
        return None
    value = item.get("value")
    return float(value) if isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value) else None


def _label_context(record, name):
    item = record["labels"][name]
    return {key: item.get(key) for key in ("evidence_class", "quality_tier", "tool", "unit", "technology", "conditions_id")}


def _fit_metadata(records, seed, hidden):
    training = [r for r in records if _split(r) == "train"]
    if not training:
        raise ValueError("Real-1 requires a nonempty training family split")
    types = Counter(_kind(node) for r in training for node in r["nodes"])
    roles = sorted({_role(e.get(key)) for r in training for e in r.get("edges", []) for key in ("src_port", "dst_port")})
    # An empty-edge corpus still has a known generic port token.
    roles = roles or ["OTHER"]
    source_types = Counter()
    for record in training:
        node_map = {int(node["id"]): node for node in record["nodes"]}
        for edge in record.get("edges", []):
            if int(edge["src"]) in node_map:
                source_types[_kind(node_map[int(edge["src"])])] += 1
    normalizer = Normalizer.fit(np.asarray([_features(node) for r in training for node in r["nodes"]]))
    names = sorted({name for r in training for name in r.get("labels", {}) if _label(r, name) is not None})
    label_stats, label_contexts = {}, {}
    for name in names:
        values = [v for r in training if (v := _label(r, name)) is not None]
        contexts = {_digest(_label_context(r, name)): _label_context(r, name)
                    for r in training if _label(r, name) is not None}
        if len(contexts) != 1:
            raise ValueError(f"Engineering label {name} mixes measurement contexts or units; separate targets or normalize the experiment")
        label_contexts[name] = next(iter(contexts.values()))
        deviation = float(np.std(values))
        label_stats[name] = {"mean": float(np.mean(values)), "std": deviation if deviation > 1e-6 else 1.,
                             "fit_split": "train", "fit_count": len(values)}
    vocabulary = {"cell_types": sorted(types), "port_roles": roles}
    return {"version": VERSION, "vocabularies": vocabulary, "vocabulary": vocabulary,
            "feature_normalizer": normalizer.to_dict(), "feature_names": list(FEATURE_NAMES),
            "type_frequencies": dict(types), "source_type_frequencies": dict(source_types),
            "label_targets": names, "label_normalizers": label_stats, "label_contexts": label_contexts,
            "model_config": RealModelConfig(len(types), len(roles), hidden=hidden, label_targets=len(names)).to_dict(),
            "seed_map": {"initialization": seed, "shuffle": seed + 1009, "mask_sampling": seed + 2003,
                         "evaluation_masks": 7019},
            "eda_supervision": {"eligible_labels": names, "training_observations": sum(s["fit_count"] for s in label_stats.values()),
                "excluded_labels": sum(len(r.get("labels", {})) for r in training) - sum(s["fit_count"] for s in label_stats.values()),
                "reason": ("Only provenance-bearing complete-module engineering measurements are supervised; missing values are masked."
                           if names else "No eligible complete-module engineering labels; training is self-supervised only, not performance prediction.")}}


def encode_records(records, metadata, *, masked_types=None, masked_ports=None):
    """Tensorize semantic information only; source names and raw net IDs are not features."""
    types = metadata["vocabularies"]["cell_types"]
    roles = metadata["vocabularies"]["port_roles"]
    type_ids, role_ids = {v: k for k, v in enumerate(types)}, {v: k for k, v in enumerate(roles)}
    normalizer = Normalizer.from_dict(metadata["feature_normalizer"])
    count, size = len(records), max(len(r["nodes"]) for r in records)
    batch = {"types": torch.full((count, size), len(types) + 2, dtype=torch.long),
             "features": torch.zeros(count, size, len(FEATURE_NAMES)),
             "mask": torch.zeros(count, size, dtype=torch.bool),
             "adjacency": torch.zeros(count, size, size), "edge_width": torch.zeros(count, size, size),
             "src_ports": torch.full((count, size, size), len(roles), dtype=torch.long),
             "dst_ports": torch.full((count, size, size), len(roles), dtype=torch.long),
             "edge_feature_mask": torch.zeros(count, size, size),
             "type_targets": torch.full((count, size), -1, dtype=torch.long),
             "type_loss_mask": torch.zeros(count, size, dtype=torch.bool),
             "label_targets": torch.zeros(count, len(metadata.get("label_targets", []))),
             "label_mask": torch.zeros(count, len(metadata.get("label_targets", [])), dtype=torch.bool)}
    masked_types = masked_types or [set() for _ in records]
    masked_ports = masked_ports or [None for _ in records]
    for row, record in enumerate(records):
        nodes = _nodes(record)
        mapping = {int(node["id"]): index for index, node in enumerate(nodes)}
        batch["mask"][row, :len(nodes)] = True
        values = normalizer.transform(np.asarray([_features(node) for node in nodes]))
        batch["features"][row, :len(nodes)] = torch.tensor(values)
        for index, node in enumerate(nodes):
            identifier = int(node["id"])
            target = type_ids.get(_kind(node), -1)
            batch["types"][row, index] = target if target >= 0 else len(types)
            batch["type_targets"][row, index] = target
            if identifier in masked_types[row]:
                batch["types"][row, index] = len(types) + 1
                batch["features"][row, index] = 0
                batch["type_loss_mask"][row, index] = True
        for edge in record.get("edges", []):
            src, dst = int(edge["src"]), int(edge["dst"])
            if src not in mapping or dst not in mapping:
                continue
            hidden = masked_ports[row]
            if hidden and (dst, str(edge.get("dst_port", ""))) == hidden:
                continue
            a, b = mapping[src], mapping[dst]
            batch["adjacency"][row, a, b] = 1
            batch["edge_width"][row, a, b] += math.log1p(max(0, float(edge.get("width", 1))))
            batch["src_ports"][row, a, b] = role_ids.get(_role(edge.get("src_port")), len(roles))
            batch["dst_ports"][row, a, b] = role_ids.get(_role(edge.get("dst_port")), len(roles))
            batch["edge_feature_mask"][row, a, b] = float(src not in masked_types[row] and dst not in masked_types[row])
        for column, name in enumerate(metadata.get("label_targets", [])):
            value = _label(record, name)
            if value is not None and _label_context(record, name) != metadata.get("label_contexts", {}).get(name):
                # A different technology or constraint set is not a comparable
                # regression target. Its raw source label remains preserved.
                value = None
            if value is not None:
                stats = metadata["label_normalizers"][name]
                batch["label_targets"][row, column] = (value - stats["mean"]) / stats["std"]
                batch["label_mask"][row, column] = True
    return batch


def _edge_choices(record):
    """Only a unique in-region driver for a destination port is a source target."""
    groups = defaultdict(list)
    ids = {int(n["id"]) for n in record["nodes"]}
    for edge in record.get("edges", []):
        if int(edge["src"]) in ids and int(edge["dst"]) in ids:
            groups[int(edge["dst"]), str(edge.get("dst_port", ""))].append(edge)
    result = []
    for key, edges in sorted(groups.items()):
        sources = {int(e["src"]) for e in edges}
        if len(sources) == 1:
            result.append((key[0], key[1], next(iter(sources))))
    return result


def _masks(records, rng=None, seed=7019):
    types, ports, targets, descriptions = [], [], [], []
    for record in records:
        local = rng or np.random.default_rng(int(_digest([seed, record.get("view_id", _digest(record))])[:16], 16))
        ids = [int(n["id"]) for n in _nodes(record)]
        selected = set(int(x) for x in local.choice(ids, size=max(1, round(.2 * len(ids))), replace=False))
        choices = _edge_choices(record)
        edge = choices[int(local.integers(len(choices)))] if choices else None
        types.append(selected)
        ports.append((edge[0], edge[1]) if edge else None)
        targets.append(edge[2] if edge else None)
        descriptions.append({"view_id": record.get("view_id"), "nodes": sorted(selected), "edge": edge})
    return types, ports, targets, descriptions


def _device(batch, device):
    return {key: value.to(device) for key, value in batch.items()}


def _source_queries(records, ports, targets, metadata, device):
    roles = metadata["vocabularies"]["port_roles"]
    selected, destinations, labels, port_ids = [], [], [], []
    for index, (record, port, target) in enumerate(zip(records, ports, targets)):
        if port is None or target is None:
            continue
        positions = {int(n["id"]): j for j, n in enumerate(_nodes(record))}
        selected.append(index)
        destinations.append(positions[port[0]])
        labels.append(positions[target])
        role = _role(port[1])
        port_ids.append(roles.index(role) if role in roles else len(roles))
    tensor = lambda values: torch.tensor(values, dtype=torch.long, device=device)
    return selected, tensor(destinations), tensor(port_ids), tensor(labels)


def _losses(model, records, metadata, device, rng):
    masked_types, masked_ports, edge_targets, _ = _masks(records, rng)
    batch = _device(encode_records(records, metadata, masked_types=masked_types), device)
    output = model(batch)
    selected = batch["type_loss_mask"] & (batch["type_targets"] >= 0)
    type_loss = F.cross_entropy(output["type_logits"][selected], batch["type_targets"][selected])
    edge_loss = type_loss * 0
    edge_batch = _device(encode_records(records, metadata, masked_ports=masked_ports), device)
    indices, destinations, roles, targets = _source_queries(records, masked_ports, edge_targets, metadata, device)
    if indices:
        hidden = model.encode(edge_batch)[indices]
        logits = model.source_logits(hidden, destinations, roles, edge_batch["mask"][indices])
        edge_loss = F.cross_entropy(logits, targets)
    label_loss = type_loss * 0
    if metadata.get("label_targets") and edge_batch["label_mask"].any():
        # Engineering measurements concern the uncorrupted complete graph.
        full = _device(encode_records(records, metadata), device)
        prediction = model(full)["label_prediction"]
        label_loss = F.smooth_l1_loss(prediction[full["label_mask"]], full["label_targets"][full["label_mask"]])
    return type_loss + edge_loss + label_loss, {"node": float(type_loss.detach().cpu()),
                                              "edge": float(edge_loss.detach().cpu()),
                                              "engineering_label": float(label_loss.detach().cpu())}


def _binary_metrics(scores, labels):
    if not scores or not any(labels) or all(labels):
        return None, None
    scores, labels = np.asarray(scores), np.asarray(labels, dtype=int)
    order = np.argsort(scores, kind="stable")
    ranked = scores[order]
    rank_sum, start = 0., 0
    while start < len(order):
        end = start + 1
        while end < len(order) and ranked[end] == ranked[start]:
            end += 1
        rank_sum += labels[order[start:end]].sum() * ((start + 1 + end) / 2)
        start = end
    positive = int(labels.sum())
    negative = len(labels) - positive
    auc = (rank_sum - positive * (positive + 1) / 2) / (positive * negative)
    order = np.argsort(-scores, kind="stable")
    ranked, tp, seen, ap, start = scores[order], 0, 0, 0., 0
    while start < len(order):
        end = start + 1
        while end < len(order) and ranked[end] == ranked[start]:
            end += 1
        new = int(labels[order[start:end]].sum())
        tp += new
        seen += end - start
        ap += new / positive * tp / seen
        start = end
    return float(auc), float(ap)


def _summarize_examples(examples):
    node = [x for e in examples for x in e["node"]]
    known = [x for x in node if x["known"]]
    edges = [e["edge"] for e in examples if e["edge"] is not None]
    auc, ap = _binary_metrics([p for e in edges for p in e["probabilities"]],
                              [int(j == e["target"]) for e in edges for j in range(len(e["probabilities"]))])
    mean = lambda values: float(np.mean(values)) if values else None
    engineering = {}
    for name in sorted({name for example in examples for name in example.get("engineering_labels", {})}):
        measured = [example["engineering_labels"][name] for example in examples if name in example.get("engineering_labels", {})]
        actual = np.asarray([item["actual"] for item in measured])
        predicted = np.asarray([item["predicted"] for item in measured])
        residual = predicted - actual
        variance = float(np.square(actual - actual.mean()).sum())
        engineering[name] = {"count": len(measured), "mae": float(np.abs(residual).mean()),
                             "rmse": float(np.sqrt(np.square(residual).mean())),
                             "r2": 1 - float(np.square(residual).sum()) / variance if variance > 0 else None,
                             "unit": measured[0]["unit"],
                             "scope": "Comparable provenance-bearing complete-module labels only; not inferred workload latency."}
    return {"views": len(examples),
            "engineering_labels": engineering,
            "node": {"masked_targets": len(node), "known_targets": len(known), "unknown_targets": len(node) - len(known),
                     "known_cross_entropy": mean([x["loss"] for x in known]),
                     "known_accuracy": mean([int(x["correct"]) for x in known]),
                     "overall_accuracy": mean([int(x["correct"]) for x in node])},
            "edge": {"targets": len(edges), "source_top1_accuracy": mean([int(e["correct"]) for e in edges]),
                     "source_cross_entropy": mean([e["loss"] for e in edges]),
                     "mean_reciprocal_rank": mean([e["reciprocal_rank"] for e in edges]),
                     "binary_auc": auc, "binary_average_precision": ap,
                     "binary_positive_fraction": (len(edges) / sum(len(e["probabilities"]) for e in edges)) if edges else None,
                     "scope": "One positive source per masked in-region port; AP/AUC use all alternative node drivers."}}


@torch.no_grad()
def _evaluate(model, metadata, records, device, *, frequency=False, batch_size=32):
    model.eval()
    types = metadata["vocabularies"]["cell_types"]
    frequencies = np.asarray([metadata["type_frequencies"].get(kind, 0) + 1 for kind in types], dtype=float)
    frequencies /= frequencies.sum()
    examples, mask_records = [], []
    for start in range(0, len(records), batch_size):
        group = records[start:start + batch_size]
        masks, ports, targets, descriptions = _masks(group, seed=metadata["seed_map"]["evaluation_masks"])
        mask_records.extend(descriptions)
        node_batch = _device(encode_records(group, metadata, masked_types=masks), device)
        node_probs = (None if frequency else model(node_batch)["type_logits"].softmax(-1).cpu().numpy())
        edge_batch = _device(encode_records(group, metadata, masked_ports=ports), device)
        indices, destinations, roles, labels = _source_queries(group, ports, targets, metadata, device)
        edge_probs = {}
        if indices and not frequency:
            hidden = model.encode(edge_batch)[indices]
            result = model.source_logits(hidden, destinations, roles, edge_batch["mask"][indices]).softmax(-1).cpu().numpy()
            edge_probs = {index: result[j, :len(group[index]["nodes"])] for j, index in enumerate(indices)}
        label_batch = None
        label_predictions = None
        if metadata.get("label_targets"):
            label_batch = _device(encode_records(group, metadata), device)
            label_predictions = (np.zeros((len(group), len(metadata["label_targets"]))) if frequency
                                 else model(label_batch)["label_prediction"].cpu().numpy())
        for row, record in enumerate(group):
            nodes = _nodes(record)
            values = []
            for position, node in enumerate(nodes):
                if int(node["id"]) not in masks[row]:
                    continue
                kind = _kind(node)
                known = kind in types
                probabilities = frequencies if frequency else node_probs[row, position]
                target = types.index(kind) if known else -1
                values.append({"known": known, "correct": bool(known and int(np.argmax(probabilities)) == target),
                               "loss": -math.log(max(1e-12, float(probabilities[target]))) if known else None})
            edge = None
            if ports[row] is not None:
                target = next(j for j, node in enumerate(nodes) if int(node["id"]) == targets[row])
                if frequency:
                    probabilities = np.asarray([metadata["source_type_frequencies"].get(_kind(node), 0) + 1 for node in nodes], dtype=float)
                    probabilities /= probabilities.sum()
                else:
                    probabilities = edge_probs[row]
                probability = float(probabilities[target])
                tied = sum(math.isclose(float(p), probability, rel_tol=1e-12, abs_tol=1e-15)
                           for p in probabilities)
                rank = 1 + sum(float(p) > probability and not math.isclose(float(p), probability, rel_tol=1e-12, abs_tol=1e-15)
                               for p in probabilities) + .5 * (tied - 1)
                edge = {"target": target, "probabilities": [float(p) for p in probabilities],
                        "correct": int(np.argmax(probabilities)) == target,
                        "loss": -math.log(max(1e-12, probability)), "reciprocal_rank": 1 / rank}
            engineering = {}
            if label_batch is not None:
                for column, name in enumerate(metadata["label_targets"]):
                    if bool(label_batch["label_mask"][row, column].cpu()):
                        statistics = metadata["label_normalizers"][name]
                        engineering[name] = {"actual": _label(record, name),
                                             "predicted": float(label_predictions[row, column] * statistics["std"] + statistics["mean"]),
                                             "unit": metadata["label_contexts"][name]["unit"]}
            examples.append({"view_id": record.get("view_id"), "split": _split(record),
                             "family": record["provenance"]["family"], "node": values, "edge": edge,
                             "engineering_labels": engineering})
    by_split, by_family = defaultdict(list), defaultdict(list)
    for example in examples:
        by_split[example["split"]].append(example)
        by_family[example["family"]].append(example)
    return {"by_split": {k: _summarize_examples(v) for k, v in by_split.items()},
            "by_family": {k: _summarize_examples(v) for k, v in by_family.items()},
            "masked_test_fingerprint": _digest(sorted(mask_records, key=lambda x: str(x["view_id"]))),
            "mask_protocol": "Fixed hash-seeded 20% cell masks and one unique in-region input-driver target per view; identical across controls. Source MRR uses average ranks for tied scores.",
            "frequency_baseline": frequency,
            "feature_scope": "Semantic cell/port classes, widths, sequential state and connectivity only; no source names, family IDs or raw net identifiers."}


def load_real_checkpoint_metadata(checkpoint):
    saved = torch.load(Path(checkpoint), map_location="cpu", weights_only=False)
    if saved.get("version") != VERSION:
        raise ValueError("Unsupported Real-1 checkpoint version")
    return saved


def load_real_model(checkpoint, device="auto"):
    saved = load_real_checkpoint_metadata(checkpoint)
    model = RealMaskedGraphModel(RealModelConfig(**saved["model_config"]))
    model.load_state_dict(saved["state_dict"], strict=True)
    model.to(resolve_device(device), dtype=torch.float32).eval()
    return model, saved


def evaluate_real_model(checkpoint, records, device="auto"):
    values = _records(records)
    model, metadata = load_real_model(checkpoint, device)
    return _evaluate(model, metadata, values, resolve_device(device))


@torch.no_grad()
def edit_scores(checkpoint, view, node_id, mask_kind="type", dst_port=None, device="auto"):
    """Learned local completion logits; no validation, fallback, repair or EDA call."""
    path = Path(checkpoint).resolve()
    chosen = resolve_device(device)
    key = str(path), path.stat().st_mtime_ns, str(chosen)
    if key not in _MODEL_CACHE:
        _MODEL_CACHE.clear()
        _MODEL_CACHE[key] = load_real_model(path, str(chosen))
    model, metadata = _MODEL_CACHE[key]
    nodes = _nodes(view)
    positions = {int(node["id"]): index for index, node in enumerate(nodes)}
    if int(node_id) not in positions or mask_kind not in ("type", "edge"):
        raise ValueError("Unknown target node or edit mask kind")
    if mask_kind == "edge" and dst_port is None:
        raise ValueError("An edge completion requires the hidden destination port")
    masks = [{int(node_id)}] if mask_kind == "type" else [set()]
    ports = [(int(node_id), str(dst_port))] if mask_kind == "edge" else [None]
    batch = _device(encode_records([view], metadata, masked_types=masks, masked_ports=ports), chosen)
    output = model(batch)
    position = positions[int(node_id)]
    cell_types = {name: float(value) for name, value in zip(metadata["vocabularies"]["cell_types"],
                                                         output["type_logits"][0, position].cpu())}
    sources = {}
    if mask_kind == "edge":
        roles = metadata["vocabularies"]["port_roles"]
        role = _role(dst_port)
        role_id = roles.index(role) if role in roles else len(roles)
        logits = model.source_logits(output["hidden"], torch.tensor([position], device=chosen),
                                     torch.tensor([role_id], device=chosen), batch["mask"])[0].cpu()
        sources = {int(node["id"]): float(logits[j]) for j, node in enumerate(nodes)}
    return {"cell_types": cell_types, "sources": sources, "vocabulary": metadata["vocabularies"],
            "mask": {"node_id": int(node_id), "kind": mask_kind, "dst_port": dst_port,
                     "target_attributes_hidden": mask_kind == "type", "target_port_edges_hidden": mask_kind == "edge"},
            "checkpoint": str(path), "model_version": VERSION}


def score_real_edits(checkpoint, view, target_node, masked_edge=None, device="auto"):
    return edit_scores(checkpoint, view, target_node, mask_kind="edge" if masked_edge else "type",
                       dst_port=masked_edge, device=device)


def train_real_model(records_or_jsonl, run_dir, epochs=20, device="auto", seed=11, hidden=128,
                     batch_size=32, resume=True, learning_rate=1e-3):
    if epochs < 1 or hidden < 8 or batch_size < 1:
        raise ValueError("Positive epochs/batch size and hidden>=8 required")
    records = _records(records_or_jsonl)
    audit = _audit(records)
    digest = _digest(sorted(records, key=lambda r: str(r.get("view_id", _digest(r)))))
    root = Path(run_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    import fcntl
    with (root / ".real-training.lock").open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another Real-1 training process owns this run directory") from exc
        return _train_locked(records, root, epochs, device, seed, hidden, batch_size,
                             resume, learning_rate, digest, audit)


def _train_locked(records, root, epochs, device, seed, hidden, batch_size, resume, learning_rate, digest, audit):
    checkpoint, initial_path = root / "checkpoints/latest.pt", root / "checkpoints/initial.pt"
    summary_path = root / "training/summary.json"
    chosen = resolve_device(device)
    configuration = {"seed": seed, "hidden": hidden, "batch_size": batch_size, "learning_rate": learning_rate}
    base_seconds, start_epoch, updates, history = 0., 0, 0, []
    if checkpoint.exists():
        if not resume:
            raise ValueError("Existing Real-1 checkpoint; use resume or a new output directory")
        model, metadata = load_real_model(checkpoint, str(chosen))
        if metadata["dataset_digest"] != digest:
            raise ValueError("Real-1 dataset digest changed; refusing to mix corpus versions")
        if metadata["training_configuration"] != configuration:
            raise ValueError("Training configuration changed; resume preserves the original protocol")
        if not initial_path.exists():
            raise ValueError("Paired initial checkpoint is missing; cannot replace the untrained control")
        if metadata.get("initial_checkpoint_sha256") and hashlib.sha256(initial_path.read_bytes()).hexdigest() != metadata["initial_checkpoint_sha256"]:
            raise ValueError("Paired initial checkpoint changed; the untrained control provenance is no longer valid")
        start_epoch, updates = metadata["epoch"], metadata["gradient_updates"]
        if epochs < start_epoch:
            raise ValueError("Checkpoint is beyond requested epoch; use a separate run")
        if epochs == start_epoch and summary_path.exists():
            summary = json.loads(summary_path.read_text())
            summary["new_gradient_updates"] = 0
            summary["reused_completed_training"] = True
            summary["weights_changed_this_invocation"] = False
            summary["weight_delta_l2_this_invocation"] = 0.0
            summary["evaluation_seconds_this_invocation"] = 0.0
            return summary
        history = metadata["history"]
        base_seconds = metadata["training_total_seconds"]
    else:
        metadata = _fit_metadata(records, seed, hidden)
        seed_everything(metadata["seed_map"]["initialization"])
        model = RealMaskedGraphModel(RealModelConfig(**metadata["model_config"])).to(chosen)
        metadata.update(dataset_digest=digest, training_configuration=configuration,
                        initial_checkpoint=str(initial_path), epoch=0, gradient_updates=0,
                        history=[], training_total_seconds=0., state_dict=model.state_dict(),
                        control="untrained", dtype="float32")
        if initial_path.exists():
            previous = load_real_checkpoint_metadata(initial_path)
            if previous.get("dataset_digest") != digest or previous.get("training_configuration") != configuration:
                raise ValueError("Existing initial checkpoint belongs to another corpus or training configuration")
        else:
            _save(initial_path, metadata)
        metadata["initial_checkpoint_sha256"] = hashlib.sha256(initial_path.read_bytes()).hexdigest()
    if not initial_path.exists():
        raise ValueError("Paired initial checkpoint is missing; cannot replace the untrained control")
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    shuffle_rng = np.random.default_rng(metadata["seed_map"]["shuffle"])
    mask_rng = np.random.default_rng(metadata["seed_map"]["mask_sampling"])
    if start_epoch:
        optimizer.load_state_dict(metadata["optimizer_state"])
        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.cpu() if key == "step" else value.to(chosen)
        shuffle_rng.bit_generator.state = metadata["rng_state"]["shuffle"]
        mask_rng.bit_generator.state = metadata["rng_state"]["masks"]
        torch.set_rng_state(metadata["rng_state"]["torch"])
        if chosen.type == "mps" and "mps" in metadata["rng_state"]:
            torch.mps.set_rng_state(metadata["rng_state"]["mps"])
    training = [record for record in records if _split(record) == "train"]
    initial_updates = updates
    before = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    started = time.monotonic()
    for epoch in range(start_epoch, epochs):
        model.train()
        order = shuffle_rng.permutation(len(training))
        totals = Counter()
        for start in range(0, len(order), batch_size):
            group = [training[int(index)] for index in order[start:start + batch_size]]
            optimizer.zero_grad(set_to_none=True)
            loss, parts = _losses(model, group, metadata, chosen, mask_rng)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite Real-1 loss; no fallback model substituted")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            if not torch.isfinite(norm):
                raise RuntimeError("Nonfinite Real-1 gradients")
            optimizer.step()
            updates += 1
            totals["loss"] += float(loss.detach().cpu()) * len(group)
            for key, value in parts.items():
                totals[key] += value * len(group)
        history.append({"epoch": epoch + 1, "training": {key: value / len(training) for key, value in totals.items()}})
        rng_state = {"shuffle": shuffle_rng.bit_generator.state, "masks": mask_rng.bit_generator.state,
                     "torch": torch.get_rng_state()}
        if chosen.type == "mps":
            rng_state["mps"] = torch.mps.get_rng_state()
        metadata.update(state_dict=model.state_dict(), optimizer_state=optimizer.state_dict(),
                        epoch=epoch + 1, gradient_updates=updates, history=history,
                        training_total_seconds=base_seconds + time.monotonic() - started,
                        rng_state=rng_state, control="trained", device=str(chosen))
        _save(checkpoint, metadata)
        _write(root / "training/history.json", history)
    # A crash after the final checkpoint can safely rebuild these read-only
    # metrics without another optimizer step.
    model.eval()
    controls = {"trained": _evaluate(model, metadata, records, chosen, batch_size=batch_size)}
    initial_model, initial_metadata = load_real_model(initial_path, str(chosen))
    controls["untrained"] = _evaluate(initial_model, initial_metadata, records, chosen, batch_size=batch_size)
    controls["frequency"] = _evaluate(initial_model, initial_metadata, records, chosen, frequency=True, batch_size=batch_size)
    assert len({result["masked_test_fingerprint"] for result in controls.values()}) == 1
    parents, families = defaultdict(set), defaultdict(set)
    for record in records:
        parents[_split(record)].add(_parent(record))
        families[_split(record)].add(record["provenance"]["family"])
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    delta = math.sqrt(sum(float((value.detach().cpu() - before[name]).double().square().sum())
                          for name, value in model.state_dict().items()))
    summary = {"schema_version": VERSION, "status": "complete", "checkpoint": str(checkpoint),
               "initial_checkpoint": str(initial_path), "parameter_count": parameter_count(model),
               "epochs": epochs, "gradient_updates": updates, "new_gradient_updates": updates - initial_updates,
               "weights_changed_this_invocation": delta > 0, "weight_delta_l2_this_invocation": delta,
               "training_total_seconds": metadata["training_total_seconds"],
               "evaluation_seconds_this_invocation": base_seconds + time.monotonic() - started - metadata["training_total_seconds"],
               "device": str(chosen), "dtype": "float32", "seed_map": metadata["seed_map"],
               "dataset_digest": digest, "training_view_count": len(training),
               "training_node_count": sum(len(r["nodes"]) for r in training),
               "split_counts": dict(Counter(_split(r) for r in records)),
               "independent_parents_by_split": {k: sorted(v) for k, v in parents.items()},
               "families_by_split": {k: sorted(v) for k, v in families.items()},
               "vocabularies": metadata["vocabularies"], "feature_normalizer": metadata["feature_normalizer"],
               "eda_supervision": metadata["eda_supervision"], "split_audit": audit,
               "controls": controls, "history": str(root / "training/history.json"),
               "memory": {"process_lifetime_peak_rss_bytes": int(rss if sys.platform == "darwin" else rss * 1024),
                          "scope": "whole-process lifetime peak RSS, not isolated accelerator peak"},
               "limitations": ["Graph regions are correlated samples from few independent source designs.",
                                "Masked local completion is not whole-processor architecture generation or functional verification.",
                                "Unknown held-out cell types cannot be emitted by the train-only vocabulary and count as incorrect in overall node accuracy.",
                                "MPS seeds are recorded; bitwise cross-device determinism is not promised."]}
    _write(root / "training/controls.json", controls)
    _write(summary_path, summary)
    _MODEL_CACHE.clear()
    return summary
