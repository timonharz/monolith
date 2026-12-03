"""Build the family-split source corpus and run the bounded v1 Stage-A pilot."""
from __future__ import annotations

from collections import Counter, defaultdict
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import resource
import time

import numpy as np
import torch
from torch import nn

from graph_ir import FEATURES, SCHEMA_VERSION, build_corpus
from graph_transformer import GraphTransformerConfig, HierarchicalGraphTransformer
from runtime_device import resolve_training_device


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _parameter_update(initial_state: dict, trained_state: dict) -> dict:
    """Summarize optimizer-induced parameter changes without another training step."""
    if initial_state.keys() != trained_state.keys():
        raise ValueError("Initial and trained checkpoint state dictionaries differ")
    total_elements = 0
    changed_elements = 0
    squared_delta = 0.0
    squared_initial = 0.0
    for name in initial_state:
        # MPS does not support float64 tensors. Copy in the model dtype first,
        # then widen on CPU so the parameter-delta metric keeps its precision.
        initial = initial_state[name].detach().to(device="cpu").to(dtype=torch.float64)
        trained = trained_state[name].detach().to(device="cpu").to(dtype=torch.float64)
        if initial.shape != trained.shape:
            raise ValueError(f"Initial and trained tensor shapes differ for {name}")
        difference = trained - initial
        total_elements += difference.numel()
        changed_elements += int(torch.count_nonzero(difference).item())
        squared_delta += float(torch.sum(difference * difference).item())
        squared_initial += float(torch.sum(initial * initial).item())
    delta_norm = math.sqrt(squared_delta)
    initial_norm = math.sqrt(squared_initial)
    return {
        "state_tensor_elements": total_elements,
        "changed_state_elements": changed_elements,
        "fraction_state_elements_changed": changed_elements / max(total_elements, 1),
        "l2_delta": delta_norm,
        "relative_l2_delta": delta_norm / max(initial_norm, 1e-30),
        "comparison": "initial checkpoint to completed training checkpoint; includes model state tensors",
    }


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _save_checkpoint(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def _condition_values(record):
    names = ("area_limit", "delay_limit", "throughput_target", "clock_period",
             "technology_id", "library_id", "voltage", "temperature")
    values = (record.get("condition") or {}).get("values") or {}
    encoded = np.zeros(len(names), dtype=np.float32)
    mask = np.zeros(len(names), dtype=np.float32)
    for index, name in enumerate(names):
        value = values.get(name)
        if value is None:
            continue
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
            raise ValueError(f"Condition {name!r} must be a finite number or unknown")
        encoded[index] = float(value)
        mask[index] = 1.0
    return encoded, mask


def _paired_relations(record):
    pairs = defaultdict(set)
    for edge in record["edges"]:
        pairs[(edge["src"], edge["dst"])].add(edge["relation"])
    return pairs


def _fit_metadata(records, seed: int) -> dict:
    training = [row for row in records if row["split"] == "train"]
    if not training:
        raise ValueError("The family-held-out corpus has no training records")
    kinds = sorted({node["kind"] for row in training for node in row["nodes"]})
    roles = sorted({node["role"] for row in training for node in row["nodes"]})
    group_kinds = sorted({group["kind"] for row in training for group in row["groups"]})
    relations = set()
    for row in training:
        ids = {node["id"] for node in row["nodes"]}
        for (source, target), labels in _paired_relations(row).items():
            if source not in ids or target not in ids:
                continue
            label = "&".join(sorted(labels))
            relations.add("fwd:" + label)
            relations.add("rev:" + label)
    relation_names = sorted(relations)

    sums = np.zeros(len(FEATURES), dtype=np.float64)
    squares = np.zeros(len(FEATURES), dtype=np.float64)
    counts = np.zeros(len(FEATURES), dtype=np.float64)
    type_counts = Counter()
    for row in training:
        for node in row["nodes"]:
            type_counts[node["kind"]] += 1
            for index, name in enumerate(FEATURES):
                value = node["features"].get(name)
                if value is None:
                    continue
                transformed = math.log1p(float(value)) if name not in {"signed", "sequential"} else float(value)
                sums[index] += transformed
                squares[index] += transformed * transformed
                counts[index] += 1
    means = np.divide(sums, np.maximum(counts, 1))
    variance = np.maximum(np.divide(squares, np.maximum(counts, 1)) - means * means, 0)
    stds = np.sqrt(variance)
    stds[stds < 1e-6] = 1.0

    return {
        "schema_version": "monolith-v1-transformer-vocab-v1",
        "seed": seed,
        "features": list(FEATURES),
        "vocabulary_fit_split": "train",
        "node_kinds": {name: index + 1 for index, name in enumerate(kinds)},
        "node_roles": {name: index + 1 for index, name in enumerate(roles)},
        "edge_relations": {name: index + 1 for index, name in enumerate(relation_names)},
        "group_kinds": {name: index + 1 for index, name in enumerate(group_kinds)},
        "feature_normalizer": {"mean": means.tolist(), "std": stds.tolist(), "observations": counts.astype(int).tolist()},
        "training_type_counts": dict(type_counts.most_common()),
        "condition_dimensions": ["area_limit", "delay_limit", "throughput_target", "clock_period",
                                 "technology_id", "library_id", "voltage", "temperature"],
    }


def _distance_matrix(count: int, pairs: set[tuple[int, int]]) -> np.ndarray:
    result = np.full((count, count), 8, dtype=np.int64)
    neighbors = [set() for _ in range(count)]
    for source, target in pairs:
        neighbors[source].add(target)
        neighbors[target].add(source)
    for origin in range(count):
        distances = {origin: 0}
        queue = [origin]
        for source in queue:
            for target in neighbors[source]:
                if target not in distances:
                    distances[target] = distances[source] + 1
                    queue.append(target)
        for target, distance in distances.items():
            result[origin, target] = min(distance, 7)
    return result


def _encode_record(record, metadata):
    nodes, groups = record["nodes"], record["groups"]
    node_index = {node["id"]: i for i, node in enumerate(nodes)}
    group_index = {group["id"]: i for i, group in enumerate(groups)}
    if len(node_index) != len(nodes) or len(group_index) != len(groups):
        raise ValueError("A graph has duplicate node or hierarchy-group IDs")
    vocab = metadata["node_kinds"]
    kind_ids = np.array([vocab.get(node["kind"], 0) for node in nodes], dtype=np.int64)
    role_ids = np.array([metadata["node_roles"].get(node["role"], 0) for node in nodes], dtype=np.int64)
    feature_values = np.zeros((len(nodes), len(FEATURES)), dtype=np.float32)
    feature_mask = np.zeros_like(feature_values)
    means = np.asarray(metadata["feature_normalizer"]["mean"])
    stds = np.asarray(metadata["feature_normalizer"]["std"])
    for i, node in enumerate(nodes):
        for j, name in enumerate(FEATURES):
            value = node["features"].get(name)
            if value is None:
                continue
            transformed = math.log1p(float(value)) if name not in {"signed", "sequential"} else float(value)
            feature_values[i, j] = (transformed - means[j]) / stds[j]
            feature_mask[i, j] = 1.0

    edge_pairs = defaultdict(set)
    degree_in = np.zeros(len(nodes), dtype=np.int64)
    degree_out = np.zeros(len(nodes), dtype=np.int64)
    for edge in record["edges"]:
        if edge["src"] not in node_index or edge["dst"] not in node_index:
            raise ValueError("A normalized edge is outside its physical node set")
        source, target = node_index[edge["src"]], node_index[edge["dst"]]
        edge_pairs[(source, target)].add(edge["relation"])
        degree_out[source] += 1
        degree_in[target] += 1
    relation_matrix = np.zeros((len(nodes), len(nodes)), dtype=np.int64)
    for (source, target), labels in edge_pairs.items():
        label = "&".join(sorted(labels))
        relation_matrix[source, target] = metadata["edge_relations"].get("fwd:" + label, 0)
        relation_matrix[target, source] = metadata["edge_relations"].get("rev:" + label, 0)

    membership = np.zeros((len(nodes), len(groups)), dtype=np.float32)
    for i, node in enumerate(nodes):
        parent = node.get("parent")
        if parent is None and groups:
            parent = groups[0]["id"]
        if parent not in group_index:
            raise ValueError(f"Node {node['id']!r} has no mapped hierarchy group")
        membership[i, group_index[parent]] = 1.0
    group_relation = np.zeros((len(groups), len(groups)), dtype=np.int64)
    group_pairs = set()
    for parent, child in record["hierarchy_edges"]:
        if parent not in group_index or child not in group_index:
            raise ValueError("Hierarchy edge references a missing group")
        p, c = group_index[parent], group_index[child]
        group_relation[p, c] = 1  # parent-to-child
        group_relation[c, p] = 2  # child-to-parent
        group_pairs.add((p, c))
    for source, target in edge_pairs:
        p, c = int(membership[source].argmax()), int(membership[target].argmax())
        if p != c:
            group_relation[p, c] = max(group_relation[p, c], 3)
            group_relation[c, p] = max(group_relation[c, p], 3)
            group_pairs.add((p, c))

    distance = _distance_matrix(len(nodes), {(a, b) for a, b in edge_pairs})
    group_distance = _distance_matrix(len(groups), group_pairs)
    group_kind_ids = np.array([metadata["group_kinds"].get(group["kind"], 0) for group in groups], dtype=np.int64)
    condition, condition_mask = _condition_values(record)
    return {
        "record": record, "node_kind": kind_ids, "node_role": role_ids,
        "features": feature_values, "feature_mask": feature_mask,
        "edge_relation": relation_matrix, "node_distance": distance,
        "in_degree": degree_in, "out_degree": degree_out,
        "group_kind": group_kind_ids, "group_relation": group_relation,
        "group_distance": group_distance, "membership": membership,
        "condition": condition, "condition_mask": condition_mask,
    }


def _collate(examples, metadata, mask_ids: list[set[int]] | None = None):
    batch_size = len(examples)
    max_nodes = max(len(row["node_kind"]) for row in examples)
    max_groups = max(len(row["group_kind"]) for row in examples)
    feature_count = len(FEATURES)
    batch = {
        "node_kind": np.zeros((batch_size, max_nodes), dtype=np.int64),
        "node_role": np.zeros((batch_size, max_nodes), dtype=np.int64),
        "features": np.zeros((batch_size, max_nodes, feature_count), dtype=np.float32),
        "feature_mask": np.zeros((batch_size, max_nodes, feature_count), dtype=np.float32),
        "node_mask": np.zeros((batch_size, max_nodes), dtype=bool),
        "edge_relation": np.zeros((batch_size, max_nodes, max_nodes), dtype=np.int64),
        "node_distance": np.full((batch_size, max_nodes, max_nodes), 8, dtype=np.int64),
        "in_degree": np.zeros((batch_size, max_nodes), dtype=np.int64),
        "out_degree": np.zeros((batch_size, max_nodes), dtype=np.int64),
        "group_kind": np.zeros((batch_size, max_groups), dtype=np.int64),
        "group_mask": np.zeros((batch_size, max_groups), dtype=bool),
        "group_relation": np.zeros((batch_size, max_groups, max_groups), dtype=np.int64),
        "group_distance": np.full((batch_size, max_groups, max_groups), 8, dtype=np.int64),
        "membership": np.zeros((batch_size, max_nodes, max_groups), dtype=np.float32),
        "condition": np.zeros((batch_size, 8), dtype=np.float32),
        "condition_mask": np.zeros((batch_size, 8), dtype=np.float32),
    }
    target_kind = np.zeros((batch_size, max_nodes), dtype=np.int64)
    target_features = np.zeros((batch_size, max_nodes, feature_count), dtype=np.float32)
    mask_targets = np.zeros((batch_size, max_nodes), dtype=bool)
    for b, row in enumerate(examples):
        n, g = len(row["node_kind"]), len(row["group_kind"])
        for key in ("node_kind", "node_role", "features", "feature_mask", "edge_relation",
                    "node_distance", "in_degree", "out_degree"):
            if key in {"edge_relation", "node_distance"}:
                batch[key][b, :n, :n] = row[key]
            else:
                batch[key][b, :n] = row[key]
        batch["node_mask"][b, :n] = True
        target_kind[b, :n] = row["node_kind"]
        target_features[b, :n] = row["features"]
        for key in ("group_kind",):
            batch[key][b, :g] = row[key]
        batch["group_mask"][b, :g] = True
        batch["group_relation"][b, :g, :g] = row["group_relation"]
        batch["group_distance"][b, :g, :g] = row["group_distance"]
        batch["membership"][b, :n, :g] = row["membership"]
        batch["condition"][b] = row["condition"]
        batch["condition_mask"][b] = row["condition_mask"]
        if mask_ids is not None:
            selected = mask_ids[b]
            for index in selected:
                if 0 <= index < n:
                    batch["node_kind"][b, index] = len(metadata["node_kinds"]) + 1
                    mask_targets[b, index] = True
    tensors = {key: torch.from_numpy(value) for key, value in batch.items()}
    tensors.update({"target_kind": torch.from_numpy(target_kind),
                    "target_features": torch.from_numpy(target_features),
                    "mask_targets": torch.from_numpy(mask_targets),
                    "target_feature_mask": tensors["feature_mask"]})
    return tensors


def _mask_plan(examples, seed: int, fraction: float = 0.15):
    plans = []
    for row in examples:
        count = len(row["node_kind"])
        rng = random.Random(int(hashlib.sha256(f"{row['record']['record_id']}|{seed}".encode()).hexdigest()[:16], 16))
        k = min(count, max(1, int(round(count * fraction))))
        plans.append(set(rng.sample(range(count), k)))
    return plans


def _batches(examples, indices, batch_size, rng):
    buckets = defaultdict(list)
    for index in indices:
        count = len(examples[index]["node_kind"])
        bucket = 1 << max(0, math.ceil(math.log2(max(1, count))))
        # Keep larger graph batches small to bound quadratic attention memory.
        effective_batch = 1 if bucket > 128 else batch_size
        buckets[(bucket, effective_batch)].append(index)
    result = []
    for key, values in buckets.items():
        rng.shuffle(values)
        step = key[1]
        result.extend(values[start:start + step] for start in range(0, len(values), step))
    rng.shuffle(result)
    return result


def _evaluate(model, examples, metadata, device, mask_seed: int, batch_size: int = 4):
    index_rows = [i for i, row in enumerate(examples) if row["record"]["split"] in {"validation", "test"}]
    by_family = defaultdict(list)
    for index in index_rows:
        by_family[examples[index]["record"]["provenance"]["family"]].append(index)
    train_counts = Counter(metadata["training_type_counts"])
    majority = metadata["node_kinds"].get(train_counts.most_common(1)[0][0], 0) if train_counts else 0
    results = {}
    model.eval()
    with torch.no_grad():
        for split in ("validation", "test"):
            split_result = {"trained_or_control": {}, "by_family": {}}
            selected_indices = [i for i in index_rows if examples[i]["record"]["split"] == split]
            mask_lookup = {i: mask for i, mask in zip(selected_indices,
                          _mask_plan([examples[i] for i in selected_indices], mask_seed))}
            totals = Counter()
            for group in _batches(examples, selected_indices, batch_size, random.Random(mask_seed + 1)):
                masks = [mask_lookup[index] for index in group]
                tensors = _collate([examples[i] for i in group], metadata, masks)
                model_input = {key: value.to(device) for key, value in tensors.items()
                               if key not in {"target_kind", "target_features", "mask_targets", "target_feature_mask"}}
                output = model(model_input)
                logits = output["node_kind_logits"].cpu()
                target = tensors["target_kind"]
                masked = tensors["mask_targets"]
                for b, index in enumerate(group):
                    local_mask = masked[b]
                    if not local_mask.any():
                        continue
                    expected = target[b, local_mask]
                    predicted = logits[b, local_mask].argmax(-1)
                    known = expected != 0
                    totals["masked_nodes"] += int(local_mask.sum())
                    totals["unknown_targets"] += int((~known).sum())
                    if known.any():
                        totals["known_targets"] += int(known.sum())
                        totals["correct_known"] += int((predicted[known] == expected[known]).sum())
                        totals["frequency_correct_known"] += int((expected[known] == majority).sum())
                        log_probs = torch.log_softmax(logits[b, local_mask][known], dim=-1)
                        totals["cross_entropy_sum"] += float(-log_probs.gather(1, expected[known, None]).sum())
                    fam = examples[index]["record"]["provenance"]["family"]
                    family = split_result["by_family"].setdefault(fam, Counter())
                    family["masked_nodes"] += int(local_mask.sum())
                    family["unknown_targets"] += int((~known).sum())
                    family["known_targets"] += int(known.sum())
                    family["correct_known"] += int((predicted[known] == expected[known]).sum())
            split_result["trained_or_control"] = {
                "masked_nodes": totals["masked_nodes"], "known_targets": totals["known_targets"],
                "unknown_targets": totals["unknown_targets"],
                "overall_accuracy_unknown_as_wrong": totals["correct_known"] / max(1, totals["masked_nodes"]),
                "known_type_accuracy": totals["correct_known"] / max(1, totals["known_targets"]),
                "training_frequency_known_accuracy": totals["frequency_correct_known"] / max(1, totals["known_targets"]),
                "known_type_cross_entropy": totals["cross_entropy_sum"] / max(1, totals["known_targets"]),
                "frequency_baseline_type_id": majority,
            }
            for family, values in split_result["by_family"].items():
                values = dict(values)
                values["known_type_accuracy"] = values["correct_known"] / max(1, values["known_targets"])
                values["overall_accuracy_unknown_as_wrong"] = values["correct_known"] / max(1, values["masked_nodes"])
                split_result["by_family"][family] = values
            results[split] = split_result
    return results


def _select_device(requested: str) -> torch.device:
    return resolve_training_device(requested)


def train(corpus_path: Path, corpus_manifest_path: Path, output_dir: Path, *, epochs: int,
          batch_size: int, device_name: str, seed: int, threads: int) -> dict:
    output_dir = output_dir.resolve()
    device = _select_device(device_name)
    torch.set_num_threads(max(1, threads))
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    records = [json.loads(line) for line in corpus_path.read_text().splitlines() if line.strip()]
    manifest = json.loads(corpus_manifest_path.read_text())
    corpus_digest = _sha(corpus_path)
    if manifest["corpus_sha256"] != corpus_digest:
        raise ValueError("Universal graph corpus does not match its frozen manifest")
    family_splits = defaultdict(set)
    for row in records:
        if row.get("schema_version") != SCHEMA_VERSION or row.get("admission", {}).get("authentic_source") is not True:
            raise ValueError("Training accepts only authentic, schema-valid source graphs")
        family_splits[row["provenance"]["family"]].add(row["split"])
    if any(len(splits) != 1 for splits in family_splits.values()):
        raise ValueError("Source-family split leakage detected before model fitting")

    metadata = _fit_metadata(records, seed)
    examples = [_encode_record(record, metadata) for record in records]
    config = GraphTransformerConfig(
        node_kinds=len(metadata["node_kinds"]), node_roles=len(metadata["node_roles"]),
        edge_relations=len(metadata["edge_relations"]), group_kinds=len(metadata["group_kinds"]),
        performance_targets=3, edit_kinds=6,
    )
    identity = {"corpus_sha256": corpus_digest, "seed": seed, "batch_size": batch_size,
                "epochs": epochs, "model_config": config.to_dict(), "learning_rate": 1e-4,
                "weight_decay": 1e-4, "mask_fraction": 0.15, "loss": "masked node-kind cross-entropy + 0.1*known-feature MSE"}
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "checkpoint.pt"
    initial_path = output_dir / "initial.pt"
    history_path = output_dir / "history.json"
    summary_path = output_dir / "summary.json"
    started = time.monotonic()

    if checkpoint_path.exists():
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if saved["identity"] != identity:
            raise ValueError("Existing v1 checkpoint belongs to a different corpus or training protocol")
        model = HierarchicalGraphTransformer(config).to(device)
        model.load_state_dict(saved["model_state"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=identity["learning_rate"],
                                      weight_decay=identity["weight_decay"])
        optimizer.load_state_dict(saved["optimizer_state"])
        start_epoch = int(saved["epoch"])
        history = list(saved["history"])
        if start_epoch == epochs and summary_path.exists():
            summary = json.loads(summary_path.read_text())
            initial = torch.load(initial_path, map_location="cpu", weights_only=False)
            summary["parameter_update"] = _parameter_update(initial["model_state"], saved["model_state"])
            _write(summary_path, summary)
            return summary
        if start_epoch > epochs:
            raise ValueError("Checkpoint has more completed epochs than requested")
        metadata = saved["metadata"]
        if not initial_path.is_file() or _sha(initial_path) != saved["initial_sha256"]:
            raise ValueError("Initial model control is missing or changed")
    else:
        model = HierarchicalGraphTransformer(config).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=identity["learning_rate"],
                                      weight_decay=identity["weight_decay"])
        initial_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        _save_checkpoint(initial_path, {"model_state": initial_state, "model_config": config.to_dict(),
                                        "vocabulary": metadata})
        initial_sha = _sha(initial_path)
        start_epoch, history = 0, []

    parameter_count = model.parameter_count(model)
    if not 5_000_000 <= parameter_count <= 20_000_000:
        raise RuntimeError(f"Constructed v1 model has {parameter_count:,} parameters; expected 5–20M")
    training_indices = [i for i, row in enumerate(records) if row["split"] == "train"]
    training_started = time.monotonic()
    for epoch in range(start_epoch, epochs):
        model.train()
        rng = random.Random(seed + 101 * (epoch + 1))
        sums = Counter()
        steps = 0
        for batch_indices in _batches(examples, training_indices, batch_size, rng):
            rows = [examples[i] for i in batch_indices]
            masks = []
            for row in rows:
                count = len(row["node_kind"])
                amount = min(count, max(1, round(count * 0.15)))
                masks.append(set(rng.sample(range(count), amount)))
            tensors = _collate(rows, metadata, masks)
            labels = tensors["target_kind"].to(device)
            mask_targets = tensors["mask_targets"].to(device)
            feature_targets = tensors["target_features"].to(device)
            feature_mask = tensors["target_feature_mask"].to(device) * tensors["node_mask"].to(device)[..., None]
            model_input = {key: value.to(device) for key, value in tensors.items()
                           if key not in {"target_kind", "target_features", "mask_targets", "target_feature_mask"}}
            optimizer.zero_grad(set_to_none=True)
            output = model(model_input)
            known_target = mask_targets & (labels != 0)
            if not known_target.any():
                continue
            node_loss = nn.functional.cross_entropy(output["node_kind_logits"][known_target], labels[known_target])
            feature_error = (output["feature_prediction"] - feature_targets).square() * feature_mask
            feature_loss = feature_error.sum() / feature_mask.sum().clamp_min(1.0)
            loss = node_loss + 0.1 * feature_loss
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite v1 graph-transformer loss")
            loss.backward()
            gradient_norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(gradient_norm):
                raise RuntimeError("Nonfinite v1 graph-transformer gradients")
            optimizer.step()
            sums["loss"] += float(loss.detach().cpu())
            sums["node_type_cross_entropy"] += float(node_loss.detach().cpu())
            sums["feature_mse"] += float(feature_loss.detach().cpu())
            steps += 1
        if not steps:
            raise RuntimeError("No optimizer step completed")
        epoch_row = {"epoch": epoch + 1, "optimizer_steps": steps,
                     "mean_loss": sums["loss"] / steps,
                     "node_type_cross_entropy": sums["node_type_cross_entropy"] / steps,
                     "feature_mse": sums["feature_mse"] / steps}
        history.append(epoch_row)
        saved = {"identity": identity, "model_config": config.to_dict(),
                 "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                 "metadata": metadata, "epoch": epoch + 1, "history": history,
                 "initial_sha256": _sha(initial_path)}
        _save_checkpoint(checkpoint_path, saved)
        _write(history_path, history)
    training_seconds = time.monotonic() - training_started

    # The initial control is evaluated with exactly the same family-held-out
    # masks as the trained model. Neither control feeds back into training.
    initial = torch.load(initial_path, map_location="cpu", weights_only=False)
    untrained_model = HierarchicalGraphTransformer(config).to(device)
    untrained_model.load_state_dict(initial["model_state"])
    trained_eval = _evaluate(model, examples, metadata, device, seed + 7001, batch_size)
    initial_eval = _evaluate(untrained_model, examples, metadata, device, seed + 7001, batch_size)

    split_counts = Counter(row["split"] for row in records)
    families_by_split = defaultdict(set)
    parents_by_split = defaultdict(set)
    for row in records:
        families_by_split[row["split"]].add(row["provenance"]["family"])
        parents_by_split[row["split"]].add(row["provenance"]["parent_design"])
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    summary = {
        "schema_version": "monolith-v1-stage-a-pilot-v1", "status": "complete",
        "model": "HierarchicalGraphTransformer", "model_config": config.to_dict(),
        "parameter_count": parameter_count, "attention_blocks": config.node_layers + config.group_layers,
        "parameter_update": _parameter_update(initial["model_state"], model.state_dict()),
        "hidden_dimension": config.hidden, "attention_heads": config.heads,
        "feedforward_dimension": config.feedforward, "device": str(device),
        "dtype": "float32", "python": platform.python_version(), "torch": torch.__version__,
        "training_epochs": epochs, "gradient_updates": sum(row["optimizer_steps"] for row in history),
        "training_seconds_this_invocation": training_seconds,
        "elapsed_seconds_this_invocation": time.monotonic() - started,
        "training_record_count": split_counts["train"], "record_count_by_split": dict(split_counts),
        "independent_families_by_split": {key: sorted(value) for key, value in families_by_split.items()},
        "independent_parent_designs_by_split": {key: sorted(value) for key, value in parents_by_split.items()},
        "training_type_vocabulary_count": len(metadata["node_kinds"]),
        "unknown_types_in_heldout": True,
        "training_history": str(history_path), "checkpoint": str(checkpoint_path),
        "initial_control_checkpoint": str(initial_path), "corpus_manifest": str(corpus_manifest_path),
        "corpus_sha256": corpus_digest, "source_artifact_hashes": manifest["source_artifacts"],
        "controls": {"trained": trained_eval, "untrained": initial_eval,
                     "training_frequency": "reported in each split result"},
        "head_supervision": {"performance_head_outputs": 3, "performance_label_count": 0,
                             "performance_labels_available_by_target": manifest.get("measurement_label_count_by_target", {}),
                             "performance_head_trained": False, "edit_action_logits": config.edit_kinds,
                             "edit_action_supervision_count": 0, "edit_head_trained": False},
        "self_supervision": {"masked_node_kind_fraction": 0.15,
                             "loss": "masked node-kind cross-entropy + 0.1 * observed node-feature MSE"},
        "resource_measurements": {"process_peak_rss_bytes": int(rss if platform.system() == "Darwin" else rss * 1024),
                                  "scope": "whole-process lifetime RSS; includes corpus loading and evaluation"},
        "limitations": [
            "This is Stage-A representation learning on authentic source graphs, not a measured-PPA predictor.",
            "Graph views within a family are correlated; family held-out counts, not row counts, determine generalization.",
            "The action and performance heads are instantiated but unsupervised and are not used to propose candidates.",
            "The universal IR retains native graph references and attributes; it does not infer undocumented clock/reset semantics.",
            "No placed-and-routed or power labels were available in the admitted local source corpus.",
        ],
    }
    _write(summary_path, summary)
    return summary


def main():
    repo_root = Path(__file__).resolve().parents[3]
    v1_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=v1_root / "dataset/universal-graphs.jsonl")
    parser.add_argument("--corpus-manifest", type=Path, default=v1_root / "dataset/manifest.json")
    parser.add_argument("--output-dir", type=Path, default=v1_root / "training/stage-a-pilot")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="mps")
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--build-data", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("epochs and batch-size must be positive")
    # Fail before data preparation or output creation if the requested device
    # is unavailable. In particular, default MPS requests never become CPU runs.
    _select_device(args.device)
    if not args.corpus.exists() or not args.corpus_manifest.exists():
        if not args.build_data:
            raise FileNotFoundError("Universal graph corpus is missing and --no-build-data was supplied")
        build_corpus(repo_root, args.corpus.parent)
    result = train(args.corpus, args.corpus_manifest, args.output_dir,
                   epochs=args.epochs, batch_size=args.batch_size, device_name=args.device,
                   seed=args.seed, threads=args.threads)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
