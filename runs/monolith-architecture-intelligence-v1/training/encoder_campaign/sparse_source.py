"""Exact sparse execution of the existing v8 two-hop attention, batch size one."""
import math
from collections import defaultdict
from types import MethodType
import torch
from torch.utils.checkpoint import checkpoint


def compress(batch):
    if batch["node_kind"].shape[0] != 1 or not batch["node_mask"].all():
        raise ValueError("Sparse source execution requires one complete unpadded graph")
    result = {k: v for k, v in batch.items() if k not in {"edge_relation", "node_distance", "wire_geometry"}}
    neighbors = (batch["node_distance"][0] <= 2)
    buckets = defaultdict(list)
    for row in range(len(neighbors)):
        indexes = neighbors[row].nonzero().flatten()
        size = 1 << (max(1, len(indexes)) - 1).bit_length()
        buckets[size].append((row, indexes))
    blocks = []
    for size, entries in sorted(buckets.items()):
        # Bound gathered K/V activations by 16,384 directed neighborhood slots.
        width = max(1, 16384 // size)
        for start in range(0, len(entries), width):
            items = entries[start:start + width]; count = len(items)
            rows = torch.tensor([i for i, _ in items]); index = torch.zeros(count, size, dtype=torch.long)
            valid = torch.zeros(count, size, dtype=torch.bool)
            for j, (_, ids) in enumerate(items): index[j, :len(ids)] = ids; valid[j, :len(ids)] = True
            blocks.append({"rows": rows, "neighbors": index, "valid": valid,
                "relations": batch["edge_relation"][0, rows[:, None], index],
                "distances": batch["node_distance"][0, rows[:, None], index],
                "wires": batch["wire_geometry"][0, rows[:, None], index]})
    result["attention_blocks"] = blocks
    result["sparse_schema"] = "v8-exact-two-hop-neighborhood-v1"
    return result


def to_device(batch, device):
    if isinstance(batch, torch.Tensor): return batch.to(device)
    if isinstance(batch, dict): return {k: to_device(v, device) for k, v in batch.items()}
    if isinstance(batch, list): return [to_device(v, device) for v in batch]
    return batch


def local_attention(model, q, k, v, block):
    rows, neighbors = block["rows"], block["neighbors"]
    query = q[rows]; keys, values = k[neighbors], v[neighbors]
    scores = torch.einsum("chd,ckhd->chk", query, keys) / math.sqrt(query.shape[-1])
    relations = block["relations"]
    bias = model.edge_bias(relations) * (relations != 0)[..., None]
    bias = bias + model.distance_bias(block["distances"]) + model.wire_projection(block["wires"])
    scores = (scores + bias.permute(0, 2, 1)).masked_fill(~block["valid"][:, None], -10000.)
    return torch.einsum("chk,ckhd->chd", torch.softmax(scores, dim=-1), values).reshape(len(rows), -1)


def forward(self, batch):
    if batch.get("sparse_schema") != "v8-exact-two-hop-neighborhood-v1": raise ValueError("Unrecognized sparse source schema")
    valid = batch["node_mask"]
    condition = self.condition(torch.cat((batch["condition"], batch["condition_mask"]), dim=-1))
    node = self.node_kind(batch["node_kind"]) + self.node_role(batch["node_role"])
    node = node + self.node_features(torch.cat((batch["features"], batch["feature_mask"]), dim=-1))
    node = node + self.in_degree(batch["in_degree"].clamp_max(64)) + self.out_degree(batch["out_degree"].clamp_max(64))
    node = (node + condition[:, None] + self.node_wire_projection(batch["node_wire_geometry"])) * valid[..., None]
    for layer in self.node_blocks:
        q, k, v = layer.qkv(layer.norm_attention(node))[0].reshape(len(node[0]), 3, layer.heads, layer.head_dim).unbind(1)
        values, indexes = [], []
        for block in batch["attention_blocks"]:
            def calculate(q, k, v, block=block): return local_attention(self, q, k, v, block)
            attended = checkpoint(calculate, q, k, v, use_reentrant=False) if torch.is_grad_enabled() else calculate(q, k, v)
            values.append(attended); indexes.append(block["rows"])
        order = torch.cat(indexes).argsort()
        attention = torch.cat(values)[order][None]
        node = node + layer.dropout(layer.output(attention))
        node = (node + layer.dropout(layer.ffn(layer.norm_ffn(node)))) * valid[..., None]
    membership = batch["membership"] * valid[:, :, None]
    counts = membership.sum(1).clamp_min(1.)
    group = torch.bmm(membership.transpose(1, 2), node) / counts[..., None]
    group = (group + self.group_kind(batch["group_kind"]) + self.group_size(torch.log1p(counts)[..., None]) + condition[:, None]) * batch["group_mask"][..., None]
    bias = self.group_edge_bias(batch["group_relation"]).permute(0, 3, 1, 2) + self.group_distance_bias(batch["group_distance"]).permute(0, 3, 1, 2)
    for layer in self.group_blocks: group = layer(group, bias, batch["group_mask"])
    node = self.node_group_norm(node + torch.bmm(membership, group)) * valid[..., None]
    node_mean = node.sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
    group_mean = group.sum(1) / batch["group_mask"].sum(1, keepdim=True).clamp_min(1)
    graph = torch.cat((node_mean, group_mean), dim=-1)
    edit_mask = batch["edit_mask"] * valid
    local = (node * edit_mask[..., None]).sum(1) / edit_mask.sum(1, keepdim=True).clamp_min(1)
    difference = (local - node_mean) * (edit_mask.sum(1, keepdim=True) > 0).float()
    result = {"node_embedding": node, "group_embedding": group, "graph_embedding": graph,
        "node_kind_logits": self.node_kind_head(node), "feature_prediction": self.feature_head(node), "local_embedding": local,
        "proposal_embedding": graph + .5 * torch.cat((difference, difference), dim=-1) + self.edit_projection(batch["edit_features"])}
    if self.performance_head is not None: result["performance_prediction"] = self.performance_head(graph)
    if self.edit_head is not None: result["edit_logits"] = self.edit_head(node)
    return result


def install(model):
    model.forward = MethodType(forward, model)
    return model
