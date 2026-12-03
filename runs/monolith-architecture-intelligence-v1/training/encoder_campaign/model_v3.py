"""Checkpoint-compatible model plumbing for the controlled encoder campaign."""
import copy
import random
from collections import defaultdict
import numpy as np
import torch
from common import TRAIN, checked, read
from graph_transformer import GraphTransformerConfig, HierarchicalGraphTransformer
from train_graph_transformer import _encode_record, _collate
import wire_graph_transformer_v8 as source

BASELINE = TRAIN / "source-architecture-conditioned-pilot/checkpoint.pt"


def load_model(value):
    if value.get("representation") == "source" or value.get("model_schema") == source.MODEL_SCHEMA:
        return source.load_checkpoint(value)
    m = HierarchicalGraphTransformer(GraphTransformerConfig(**value["model_config"]))
    m.load_state_dict(value["model_state"], strict=True)
    return m


def pack(model, metadata, representation, **evidence):
    if representation == "source":
        return source.checkpoint(model, metadata, representation=representation, **evidence)
    return {"representation": representation, "model_config": model.config.to_dict(), "metadata": metadata,
            "model_state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, **evidence}


def encode(records, metadata, representation):
    if representation == "source":
        if any(not e.get("connections") for r in records for e in r["edges"]):
            if len(records) != 1 or any(e.get("connections") for e in records[0]["edges"]) or not records[0].get("campaign_scope", "").startswith("Authentic architecture-level"):
                raise ValueError("Mixed or unexpectedly missing source connectivity witnesses")
            # Six authentic architecture-only observations have no port-bit
            # witness. Keep their true topology and mask absent geometry.
            from wire_graph_transformer_v2 import directional_relations
            batch = {k: v for k, v in _collate([_encode_record(records[0], metadata)], metadata).items() if not k.startswith("target_") and k != "mask_targets"}
            indexes = {n["id"]: i for i, n in enumerate(records[0]["nodes"])}
            batch["edge_relation"].zero_()
            for (a, b), label in directional_relations(records[0]).items(): batch["edge_relation"][0, indexes[a], indexes[b]] = metadata["edge_relations"].get(label, 0)
            n = len(indexes)
            batch.update(wire_geometry=torch.zeros(1, n, n, 6), node_wire_geometry=torch.zeros(1, n, 234),
                         edit_mask=torch.zeros(1, n), edit_features=torch.zeros(1, 16))
            return batch
        return source.encode(records, metadata)
    return {k: v for k, v in _collate([_encode_record(r, metadata) for r in records], metadata).items()
            if not k.startswith("target_") and k != "mask_targets"}


def crop(record, rng, maximum=256):
    """Authentic induced subgraphs for unlabeled structure tasks ONLY."""
    r = copy.deepcopy(record)
    if len(r["nodes"]) <= maximum:
        return r
    keys = [n["id"] for n in r["nodes"]]
    neighbors = defaultdict(set)
    for e in r["edges"]:
        neighbors[e["src"]].add(e["dst"]); neighbors[e["dst"]].add(e["src"])
    selected, queue = set(), [rng.choice(keys)]
    while len(selected) < maximum:
        if not queue:
            queue = [rng.choice(sorted(set(keys) - selected))]
        key = queue.pop(0)
        if key in selected: continue
        selected.add(key)
        more = sorted(neighbors[key] - selected); rng.shuffle(more); queue.extend(more)
    r["nodes"] = [n for n in r["nodes"] if n["id"] in selected]
    r["edges"] = [e for e in r["edges"] if e["src"] in selected and e["dst"] in selected]
    groups = {g["id"]: g for g in r["groups"]}
    wanted = {n["parent"] for n in r["nodes"]}
    for key in list(wanted):
        while groups[key].get("parent"):
            key = groups[key]["parent"]; wanted.add(key)
    r["groups"] = [g for g in r["groups"] if g["id"] in wanted]
    r["hierarchy_edges"] = [[a, b] for a, b in r["hierarchy_edges"] if a in wanted and b in wanted]
    r.pop("edit_condition", None)
    return r


def masked_example(record, metadata, representation, rng):
    r = crop(record, rng)
    indexes = {n["id"]: i for i, n in enumerate(r["nodes"])}
    pairs = sorted({(indexes[e["src"]], indexes[e["dst"]]) for e in r["edges"] if e["src"] != e["dst"]})
    hidden = rng.sample(pairs, min(len(pairs), max(1, round(len(pairs) * .15)))) if pairs else []
    hidden_both = {pair for a, b in hidden for pair in ((a, b), (b, a))}
    r["edges"] = [e for e in r["edges"] if (indexes[e["src"]], indexes[e["dst"]]) not in hidden_both]
    if representation == "source":
        from circuit_semantics_v4 import PINS, BASE_FEATURES, geometry
        incoming = defaultdict(list)
        for e in r["edges"]:
            for w in e.get("connections", []):
                if w.get("connection_kind") != "declared_memory_dependency":
                    incoming[e["dst"], w["target_port"]].append(w)
        for n in r["nodes"]:
            for j, pin in enumerate(PINS):
                wires = incoming[n["id"], pin] if n.get("source_reference", {}).get("cell_type") else []
                start = len(BASE_FEATURES) + 7 * j
                n["semantic_features"][start:start + 7] = geometry(wires) + [1.] if wires else [0.] * 7
    batch = encode([r], metadata, representation)
    kinds = batch["node_kind"].clone()
    eligible = [i for i, n in enumerate(r["nodes"]) if kinds[0, i] > 0 and
                (representation == "old" or n["kind"].startswith("rtl:$") or n["kind"] == "rtl:memory_state" or n["kind"].startswith("arch:"))]
    selected = rng.sample(eligible, min(len(eligible), max(1, round(len(eligible) * .15))))
    mask = torch.zeros_like(kinds, dtype=torch.bool); mask[0, selected] = True
    # Hide every direct operation witness, including roles and primitive fields.
    batch["node_kind"][mask] = len(metadata["node_kinds"]) + 1
    batch["node_role"][mask] = 0
    batch["features"][mask] = 0.; batch["feature_mask"][mask] = 0.
    if "node_wire_geometry" in batch: batch["node_wire_geometry"][mask] = 0.
    negatives = []
    known = set(pairs)
    for _ in range(max(100, 20 * len(hidden))):
        a, b = rng.randrange(len(r["nodes"])), rng.randrange(len(r["nodes"]))
        if a != b and (a, b) not in known and (a, b) not in negatives:
            negatives.append((a, b))
        if len(negatives) == len(hidden): break
    n = min(len(hidden), len(negatives)); hidden = hidden[:n]; negatives = negatives[:n]
    return batch, kinds, mask, torch.tensor(hidden + negatives, dtype=torch.long).reshape(-1, 2), torch.tensor([1.] * n + [0.] * n)


def structure_loss(model, example, device):
    batch, kinds, mask, links, labels = example
    batch = {k: v.to(device) for k, v in batch.items()}
    kinds, mask, links, labels = (v.to(device) for v in (kinds, mask, links, labels))
    out = model(batch)
    logits = out["node_kind_logits"][mask]
    op = torch.nn.functional.cross_entropy(logits, kinds[mask]) if mask.any() else out["graph_embedding"].sum() * 0
    correct = int((logits.argmax(-1) == kinds[mask]).sum().detach().cpu())
    if len(links):
        emb = out["node_embedding"][0]
        # Reuse existing reconstruction projections; no larger encoder required.
        q = torch.nn.functional.normalize(model.feature_head[0](emb), dim=-1)
        k = torch.nn.functional.normalize(model.node_kind_head[0](emb), dim=-1)
        score = 4 * (q[links[:, 0]] * k[links[:, 1]]).sum(-1)
        dep = torch.nn.functional.binary_cross_entropy_with_logits(score, labels)
        dep_correct = int(((score > 0) == labels.bool()).sum().detach().cpu())
    else:
        dep = op * 0.; dep_correct = 0
    return op + dep, {"operation_loss": float(op.detach().cpu()), "dependency_loss": float(dep.detach().cpu()),
        "operation_correct": correct, "operation_count": int(mask.sum().cpu()),
        "dependency_correct": dep_correct, "dependency_count": len(labels)}
