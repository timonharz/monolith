"""Contract-masked, typed action decoder for N=2 matrix architectures.

This first decoder is deliberately a small Stage-C pilot. Its action arguments
are component configurations observed in Tier-D generated candidates that
passed the finite RTL evaluator. The decoder can combine a datapath/storage
edit with an independently selected hierarchy edit, so a complete proposal can
be new even when its individual action values were observed before. The input
encoder is the frozen Stage-A source-architecture Graph Transformer.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
V1 = ROOT / "runs/monolith-architecture-intelligence-v1"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(V1 / "training"))

from monolith.architecture_graph import (  # noqa: E402
    architecture_fingerprint,
    build_architecture,
    matmul_workload,
    validate_architecture,
)
from graph_transformer import GraphTransformerConfig, HierarchicalGraphTransformer  # noqa: E402
from train_graph_transformer import _collate, _encode_record  # noqa: E402
from train_graph_transformer import _sha as _file_sha  # noqa: E402
from transformer_prior_search import _universal_candidate  # noqa: E402


SET_MACHINE = "set_datapath_and_storage"
SET_HIERARCHY = "set_hierarchy"
STOP = "stop"
BOS = "begin"
OP_IDS = {SET_MACHINE: 0, SET_HIERARCHY: 1, STOP: 2, BOS: 3}
OBJECTIVES = ("area", "cycles")
MACHINE_FIELDS = (
    "chunk_sizes", "k_orders", "reduction_trees", "unit_counts",
    "unit_assignments", "bank_counts", "bank_assignments",
    "read_ports", "write_ports",
)
HIERARCHY_FIELDS = ("hierarchy_groups", "hierarchy_assignments")


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def sha256_file(path: Path) -> str:
    return _file_sha(Path(path))


def machine_payload(decisions: dict) -> dict:
    return {key: deepcopy(decisions[key]) for key in MACHINE_FIELDS if key in decisions}


def hierarchy_payload(decisions: dict) -> dict:
    return {key: deepcopy(decisions[key]) for key in HIERARCHY_FIELDS if key in decisions}


def action_catalog(records: list[dict]) -> dict[str, list[dict]]:
    machine = {canonical(machine_payload(row["decisions"])): machine_payload(row["decisions"])
               for row in records}
    hierarchy = {canonical(hierarchy_payload(row["decisions"])): hierarchy_payload(row["decisions"])
                 for row in records}
    return {
        SET_MACHINE: [machine[key] for key in sorted(machine)],
        SET_HIERARCHY: [hierarchy[key] for key in sorted(hierarchy)],
    }


def load_measured_candidates(search_directory: Path) -> list[dict]:
    """Join generated proposals to their actual evaluator receipts."""
    pool_path = search_directory / "candidate-pools.jsonl"
    evaluation_path = search_directory / "candidate-pool-evaluations.jsonl"
    pools = [json.loads(line) for line in pool_path.read_text().splitlines() if line.strip()]
    evaluations = {row["candidate_id"]: row for row in
                   (json.loads(line) for line in evaluation_path.read_text().splitlines() if line.strip())}
    if len(pools) != 32 or len(evaluations) != 32:
        raise ValueError(f"Expected the frozen 32-row pool and evaluation ledger in {search_directory}")
    result = []
    for row in pools:
        record = evaluations.get(row["candidate_id"])
        if record is None:
            raise ValueError(f"Missing independent evaluation for candidate {row['candidate_id']}")
        evaluation = record.get("evaluation", {})
        measured = record.get("measured", {})
        if (evaluation.get("status") != "complete" or evaluation.get("functional_passed") is not True
                or evaluation.get("synthesized") is not True or measured.get("eligible") is not True):
            continue
        if (not isinstance(measured.get("area"), (int, float))
                or not isinstance(measured.get("cycles"), (int, float))):
            continue
        graph = row["architecture"]
        if graph.get("mode") != "executable" or not validate_architecture(graph).get("valid"):
            raise ValueError("A candidate pool record failed its architecture contract")
        result.append({
            "candidate_id": row["candidate_id"], "architecture": graph,
            "decisions": deepcopy(row["decisions"]), "metrics": deepcopy(measured),
            "evaluation_id": evaluation["evaluation_id"],
            "architecture_fingerprint": row["architecture_fingerprint"],
            "pool_index": row["pool_index"],
            "provenance_tier": record.get("provenance_tier", "D_generated_descendant_inference_only"),
            "training_eligible": False,
        })
    if len(result) < 8:
        raise ValueError("Too few verified and synthesized candidates for a useful action pilot")
    return sorted(result, key=lambda row: row["pool_index"])


def apply_action(decisions: dict, op: str, payload: dict, constraints: dict) -> tuple[dict, dict]:
    """Apply a complete typed edit and accept it only after the IR contract."""
    updated = deepcopy(decisions)
    if op == SET_MACHINE:
        unknown = set(payload) - set(MACHINE_FIELDS)
        if unknown or not payload:
            raise ValueError(f"Invalid machine action fields: {sorted(unknown)}")
        updated.update(deepcopy(payload))
        # Reassign only after the new compute/storage resources are in place.
        updated["hierarchy_assignments"] = {}
    elif op == SET_HIERARCHY:
        if set(payload) != set(HIERARCHY_FIELDS):
            raise ValueError("Hierarchy actions must set the group count and complete memberships")
        updated.update(deepcopy(payload))
    else:
        raise ValueError(f"Unknown typed edit operation {op!r}")
    graph = build_architecture(matmul_workload(2), updated, constraints=constraints)
    report = validate_architecture(graph)
    if report.get("valid") is not True or report.get("symbolic_correct") is not True:
        raise ValueError(f"Contract checker rejected {op}: {report.get('errors')}")
    return updated, graph


def action_valid_options(decisions: dict, op: str, catalog: dict[str, list[dict]],
                         constraints: dict) -> tuple[list[int], list[int]]:
    """Return action arguments admitted by the composer and contract checker."""
    valid, rejected = [], []
    for index, payload in enumerate(catalog[op]):
        try:
            apply_action(decisions, op, payload, constraints)
        except (TypeError, ValueError, KeyError, IndexError):
            rejected.append(index)
        else:
            valid.append(index)
    return valid, rejected


def _select_improved(source: dict, candidates: list[dict], objective: str) -> dict:
    source_value = source["metrics"]["area" if objective == "area" else "cycles"]
    better = [row for row in candidates
              if row["metrics"]["area" if objective == "area" else "cycles"] < source_value]
    if not better:
        # Validation parents can be locally optimal in their own held-out
        # pool. Route them to the best training-pool target without admitting
        # validation arguments into the frozen action vocabulary.
        metric = "area" if objective == "area" else "cycles"
        secondary = "cycles" if objective == "area" else "area"
        return min(candidates, key=lambda row: (row["metrics"][metric],
                                                row["metrics"][secondary], row["candidate_id"]))
    # Use the nearest strict improvement to make the edit labels local and
    # objective-specific. The tie-breaker uses the other measured objective.
    def key(row):
        value = row["metrics"]["area" if objective == "area" else "cycles"]
        secondary = row["metrics"]["cycles" if objective == "area" else "area"]
        return (source_value - value, secondary, row["candidate_id"])
    return min(better, key=key)


def build_examples(sources: list[dict], targets: list[dict], catalogs: dict,
                   constraints: dict, *, split: str) -> list[dict]:
    machine_index = {canonical(value): index for index, value in enumerate(catalogs[SET_MACHINE])}
    hierarchy_index = {canonical(value): index for index, value in enumerate(catalogs[SET_HIERARCHY])}
    examples = []
    for source in sources:
        for objective_id, objective in enumerate(OBJECTIVES):
            target = _select_improved(source, targets, objective)
            state = deepcopy(source["decisions"])
            actions = []
            target_machine = machine_payload(target["decisions"])
            argument = machine_index.get(canonical(target_machine))
            if argument is None:
                raise ValueError("Target datapath payload is absent from the training action catalog")
            # Always emit the machine operation first. Besides changing the
            # datapath/storage, it clears hierarchy memberships so the second
            # operation can rebind them against the final resource counts.
            state, _ = apply_action(state, SET_MACHINE, target_machine, constraints)
            actions.append((OP_IDS[SET_MACHINE], argument))
            target_hierarchy = hierarchy_payload(target["decisions"])
            if canonical(hierarchy_payload(state)) != canonical(target_hierarchy):
                argument = hierarchy_index.get(canonical(target_hierarchy))
                if argument is None:
                    raise ValueError("Target hierarchy payload is absent from the training action catalog")
                state, graph = apply_action(state, SET_HIERARCHY, target_hierarchy, constraints)
                actions.append((OP_IDS[SET_HIERARCHY], argument))
            else:
                graph = build_architecture(matmul_workload(2), state, constraints=constraints)
            if (canonical(machine_payload(state)) != canonical(target_machine)
                    or canonical(hierarchy_payload(state)) != canonical(target_hierarchy)):
                raise ValueError("Action script did not reconstruct the measured target decisions")
            if not validate_architecture(graph).get("valid"):
                raise ValueError("Training target action script failed the N=2 contract")
            actions.append((OP_IDS[STOP], -1))
            examples.append({
                "source_id": source["candidate_id"], "target_id": target["candidate_id"],
                "source_fingerprint": source["architecture_fingerprint"],
                "target_fingerprint": target["architecture_fingerprint"],
                "objective": objective, "objective_id": objective_id,
                "source_metrics": source["metrics"], "target_metrics": target["metrics"],
                "actions": actions, "split": split,
            })
    return examples


class TypedEditDecoder(nn.Module):
    """Small autoregressive action decoder over frozen graph-encoder memory."""

    def __init__(self, *, graph_hidden: int, machine_arguments: int,
                 hierarchy_arguments: int, hidden: int = 256, heads: int = 8,
                 layers: int = 2, dropout: float = 0.1, max_steps: int = 4):
        super().__init__()
        if hidden % heads:
            raise ValueError("Decoder hidden size must be divisible by the attention head count")
        self.hidden, self.max_steps = hidden, max_steps
        self.memory_projection = nn.Linear(graph_hidden, hidden)
        self.op_embedding = nn.Embedding(4, hidden)
        self.objective_embedding = nn.Embedding(len(OBJECTIVES), hidden)
        self.position_embedding = nn.Embedding(max_steps, hidden)
        self.machine_arguments = nn.Embedding(machine_arguments, hidden)
        self.hierarchy_arguments = nn.Embedding(hierarchy_arguments, hidden)
        layer = nn.TransformerDecoderLayer(d_model=hidden, nhead=heads,
                                           dim_feedforward=hidden * 4,
                                           dropout=dropout, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.decoder = nn.TransformerDecoder(layer, num_layers=layers,
                                             norm=nn.LayerNorm(hidden))
        self.op_head = nn.Linear(hidden, 3)
        self.machine_query = nn.Linear(hidden, hidden)
        self.hierarchy_query = nn.Linear(hidden, hidden)

    def forward(self, memory, memory_mask, objective_ids, previous_ops, previous_args):
        batch, steps = previous_ops.shape
        token = self.op_embedding(previous_ops.clamp(0, 3))
        machine_positions = (previous_ops == OP_IDS[SET_MACHINE]) & (previous_args >= 0)
        hierarchy_positions = (previous_ops == OP_IDS[SET_HIERARCHY]) & (previous_args >= 0)
        if machine_positions.any():
            token[machine_positions] += self.machine_arguments(previous_args[machine_positions])
        if hierarchy_positions.any():
            token[hierarchy_positions] += self.hierarchy_arguments(previous_args[hierarchy_positions])
        positions = torch.arange(steps, device=previous_ops.device).clamp_max(self.max_steps - 1)
        token = token + self.position_embedding(positions)[None, :, :]
        token = token + self.objective_embedding(objective_ids)[:, None, :]
        causal = torch.triu(torch.ones((steps, steps), dtype=torch.bool,
                                       device=previous_ops.device), diagonal=1)
        decoded = self.decoder(token, self.memory_projection(memory),
                               tgt_mask=causal,
                               memory_key_padding_mask=~memory_mask)
        op_logits = self.op_head(decoded)
        machine_logits = torch.matmul(self.machine_query(decoded),
                                      self.machine_arguments.weight.T) / self.hidden**0.5
        hierarchy_logits = torch.matmul(self.hierarchy_query(decoded),
                                         self.hierarchy_arguments.weight.T) / self.hidden**0.5
        return {"op_logits": op_logits, "machine_logits": machine_logits,
                "hierarchy_logits": hierarchy_logits}


def load_stage_a_encoder(checkpoint_path: Path, corpus_path: Path, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    corpus_sha = sha256_file(corpus_path)
    if checkpoint.get("identity", {}).get("corpus_sha256") != corpus_sha:
        raise ValueError("Stage-A checkpoint does not match the frozen source-architecture corpus")
    config = GraphTransformerConfig(**checkpoint["model_config"])
    model = HierarchicalGraphTransformer(config)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, checkpoint["metadata"], config, corpus_sha


@torch.no_grad()
def encode_architecture(graph: dict, candidate_id: str, encoder: HierarchicalGraphTransformer,
                        metadata: dict, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    record = _universal_candidate(graph, candidate_id)
    encoded = _encode_record(record, metadata)
    batch = _collate([encoded], metadata)
    model_input = {key: value.to(device) for key, value in batch.items()
                   if key not in {"target_kind", "target_features", "mask_targets", "target_feature_mask"}}
    output = encoder(model_input)
    node_memory, group_memory = output["node_embedding"], output["group_embedding"]
    memory = torch.cat((node_memory, group_memory), dim=1)
    mask = torch.cat((model_input["node_mask"], model_input["group_mask"]), dim=1)
    return memory[0, mask[0]].detach(), torch.ones(int(mask[0].sum()), dtype=torch.bool, device=device)


def pad_memory(rows: list[dict], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    lengths = [int(row["memory"].shape[0]) for row in rows]
    width = max(lengths)
    hidden = int(rows[0]["memory"].shape[-1])
    memory = torch.zeros((len(rows), width, hidden), dtype=torch.float32, device=device)
    mask = torch.zeros((len(rows), width), dtype=torch.bool, device=device)
    for index, row in enumerate(rows):
        length = lengths[index]
        memory[index, :length] = row["memory"].to(device)
        mask[index, :length] = True
    return memory, mask


def batch_targets(rows: list[dict], max_steps: int, device: torch.device):
    batch, length = len(rows), max_steps
    target_ops = torch.full((batch, length), -100, dtype=torch.long, device=device)
    target_args = torch.full((batch, length), -1, dtype=torch.long, device=device)
    objective_ids = torch.tensor([row["objective_id"] for row in rows], dtype=torch.long, device=device)
    for index, row in enumerate(rows):
        if len(row["actions"]) > length:
            raise ValueError("Typed edit action sequence exceeds the decoder horizon")
        for step, (op_id, argument_id) in enumerate(row["actions"]):
            target_ops[index, step] = op_id
            target_args[index, step] = argument_id
    previous_ops = torch.full((batch, length), OP_IDS[BOS], dtype=torch.long, device=device)
    previous_args = torch.full((batch, length), -1, dtype=torch.long, device=device)
    if length > 1:
        previous_ops[:, 1:] = target_ops[:, :-1].clamp_min(0).clamp_max(2)
        previous_args[:, 1:] = target_args[:, :-1]
    return objective_ids, previous_ops, previous_args, target_ops, target_args


def decoder_loss(output: dict, target_ops: torch.Tensor, target_args: torch.Tensor) -> torch.Tensor:
    action_mask = target_ops != -100
    op_loss = F.cross_entropy(output["op_logits"][action_mask], target_ops[action_mask])
    losses = [op_loss]
    machine_mask = action_mask & (target_ops == OP_IDS[SET_MACHINE])
    if machine_mask.any():
        losses.append(F.cross_entropy(output["machine_logits"][machine_mask], target_args[machine_mask]))
    hierarchy_mask = action_mask & (target_ops == OP_IDS[SET_HIERARCHY])
    if hierarchy_mask.any():
        losses.append(F.cross_entropy(output["hierarchy_logits"][hierarchy_mask], target_args[hierarchy_mask]))
    return sum(losses)


@torch.no_grad()
def score_valid_compositions(model: TypedEditDecoder, memory: torch.Tensor,
                             memory_mask: torch.Tensor, objective: str,
                             source_decisions: dict, catalogs: dict[str, list[dict]],
                             constraints: dict) -> list[dict]:
    """Enumerate contract-valid machine/hierarchy pairs and score their scripts.

    This is a small constrained beam expansion over the typed action arguments,
    not a lookup of complete candidate graphs. The two action catalogs are
    scored independently by the autoregressive decoder, then composed and
    checked step by step by the architecture contract.
    """
    if objective not in OBJECTIVES:
        raise ValueError(f"Unknown decoder objective {objective!r}")
    device = next(model.parameters()).device
    objective_id = OBJECTIVES.index(objective)
    source_graph = build_architecture(matmul_workload(2), source_decisions, constraints=constraints)
    source_fingerprint = architecture_fingerprint(source_graph)
    machine_ids, _ = action_valid_options(source_decisions, SET_MACHINE, catalogs, constraints)
    if not machine_ids:
        return []
    bos_ops = torch.tensor([[OP_IDS[BOS]]], dtype=torch.long, device=device)
    bos_args = torch.tensor([[-1]], dtype=torch.long, device=device)
    objective_tensor = torch.tensor([objective_id], dtype=torch.long, device=device)
    first = model(memory[None], memory_mask[None], objective_tensor, bos_ops, bos_args)
    first_ops = [OP_IDS[STOP], OP_IDS[SET_MACHINE]]
    first_scores = torch.log_softmax(first["op_logits"][0, -1, first_ops], dim=-1)
    machine_op_logp = float(first_scores[1].cpu())
    first_arg_logits = first["machine_logits"][0, -1, machine_ids]
    first_arg_logps = torch.log_softmax(first_arg_logits, dim=-1).cpu().tolist()
    scored = []
    machine_rejections = len(catalogs[SET_MACHINE]) - len(machine_ids)

    for machine_position, machine_id in enumerate(machine_ids):
        machine = catalogs[SET_MACHINE][machine_id]
        state, machine_graph = apply_action(source_decisions, SET_MACHINE, machine, constraints)
        hierarchy_ids, _ = action_valid_options(state, SET_HIERARCHY, catalogs, constraints)
        if not hierarchy_ids:
            continue
        previous_ops = torch.tensor([[OP_IDS[BOS], OP_IDS[SET_MACHINE]]],
                                    dtype=torch.long, device=device)
        previous_args = torch.tensor([[-1, machine_id]], dtype=torch.long, device=device)
        second = model(memory[None], memory_mask[None], objective_tensor,
                       previous_ops, previous_args)
        second_ops = [OP_IDS[STOP], OP_IDS[SET_HIERARCHY]]
        second_scores = torch.log_softmax(second["op_logits"][0, -1, second_ops], dim=-1)
        hierarchy_op_logp = float(second_scores[1].cpu())
        hierarchy_arg_logits = second["hierarchy_logits"][0, -1, hierarchy_ids]
        hierarchy_arg_logps = torch.log_softmax(hierarchy_arg_logits, dim=-1).cpu().tolist()
        hierarchy_positions = {value: index for index, value in enumerate(hierarchy_ids)}
        for hierarchy_id in hierarchy_ids:
            hierarchy = catalogs[SET_HIERARCHY][hierarchy_id]
            final_state, final_graph = apply_action(state, SET_HIERARCHY, hierarchy, constraints)
            report = validate_architecture(final_graph)
            if report.get("valid") is not True or report.get("symbolic_correct") is not True:
                raise AssertionError("A contract-masked action pair failed final validation")
            fingerprint = architecture_fingerprint(final_graph)
            machine_arg_logp = float(first_arg_logps[machine_position])
            hierarchy_arg_logp = float(hierarchy_arg_logps[hierarchy_positions[hierarchy_id]])
            scored.append({
                "decisions": final_state, "architecture": final_graph,
                "validation": report, "source_fingerprint": source_fingerprint,
                "candidate_fingerprint": fingerprint,
                "structurally_changed": fingerprint != source_fingerprint,
                "objective": objective, "log_probability": machine_op_logp + machine_arg_logp
                                   + hierarchy_op_logp + hierarchy_arg_logp,
                "action_trace": [
                    {"op": SET_MACHINE, "argument_id": machine_id, "arguments": machine,
                     "allowed_argument_count": len(machine_ids),
                     "result_fingerprint": architecture_fingerprint(machine_graph),
                     "masked_argument_logits": True},
                    {"op": SET_HIERARCHY, "argument_id": hierarchy_id, "arguments": hierarchy,
                     "allowed_argument_count": len(hierarchy_ids),
                     "result_fingerprint": fingerprint,
                     "masked_argument_logits": True},
                    {"op": STOP},
                ],
                "mask_receipts": [
                    {"op": SET_MACHINE, "candidate_arguments": len(catalogs[SET_MACHINE]),
                     "valid_arguments": len(machine_ids), "masked_invalid_arguments": machine_rejections},
                    {"op": SET_HIERARCHY, "candidate_arguments": len(catalogs[SET_HIERARCHY]),
                     "valid_arguments": len(hierarchy_ids),
                     "masked_invalid_arguments": len(catalogs[SET_HIERARCHY])-len(hierarchy_ids)},
                ],
            })
    return scored


@torch.no_grad()
def decode_proposal(model: TypedEditDecoder, memory: torch.Tensor, memory_mask: torch.Tensor,
                    objective: str, source_decisions: dict, catalogs: dict[str, list[dict]],
                    constraints: dict, *, policy: str = "decoder", seed: int = 0) -> dict:
    if objective not in OBJECTIVES:
        raise ValueError(f"Unknown decoder objective {objective!r}")
    if policy not in {"decoder", "decoder_sample", "uniform"}:
        raise ValueError("Proposal policy must be decoder, decoder_sample or uniform")
    device = next(model.parameters()).device
    objective_id = OBJECTIVES.index(objective)
    state = deepcopy(source_decisions)
    prefix_ops, prefix_args = [OP_IDS[BOS]], [-1]
    used = set()
    trace, mask_receipts = [], []
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)

    for _ in range(3):
        previous_ops = torch.tensor([prefix_ops], dtype=torch.long, device=device)
        previous_args = torch.tensor([prefix_args], dtype=torch.long, device=device)
        output = model(memory[None], memory_mask[None],
                       torch.tensor([objective_id], dtype=torch.long, device=device),
                       previous_ops, previous_args)
        step = len(prefix_ops) - 1
        operation_scores = output["op_logits"][0, -1].detach().cpu().clone()
        available = {}
        for op in (SET_MACHINE, SET_HIERARCHY):
            if op in used:
                available[op] = []
                continue
            options, rejected = action_valid_options(state, op, catalogs, constraints)
            available[op] = options
            mask_receipts.append({"step": step, "op": op, "candidate_arguments": len(catalogs[op]),
                                  "valid_arguments": len(options), "masked_invalid_arguments": len(rejected)})
        # The composer first settles the datapath/storage, then its hierarchy.
        # This order keeps the intermediate graph contract-valid after each edit.
        if SET_MACHINE in used:
            machine_allowed = False
        else:
            machine_allowed = bool(available[SET_MACHINE])
        hierarchy_allowed = SET_MACHINE in used and bool(available[SET_HIERARCHY])
        if not machine_allowed and SET_MACHINE not in used:
            hierarchy_allowed = bool(available[SET_HIERARCHY])
        allowed_op_ids = [OP_IDS[STOP]]
        if machine_allowed:
            allowed_op_ids.append(OP_IDS[SET_MACHINE])
        if hierarchy_allowed:
            allowed_op_ids.append(OP_IDS[SET_HIERARCHY])
        masked_ops = torch.full_like(operation_scores, float("-inf"))
        masked_ops[allowed_op_ids] = operation_scores[allowed_op_ids]
        if policy == "uniform":
            non_stop = [value for value in allowed_op_ids if value != OP_IDS[STOP]]
            selected_op = non_stop[int(torch.randint(len(non_stop), (1,), generator=generator))] if non_stop else OP_IDS[STOP]
        elif policy == "decoder_sample":
            probabilities = torch.softmax(masked_ops / 0.8, dim=-1)
            selected_op = int(torch.multinomial(probabilities, 1, generator=generator))
        else:
            selected_op = int(masked_ops.argmax())
        if selected_op == OP_IDS[STOP]:
            trace.append({"op": STOP, "step": step, "allowed_operations": [k for k in (SET_MACHINE, SET_HIERARCHY)
                                                                            if available[k]]})
            break
        op = SET_MACHINE if selected_op == OP_IDS[SET_MACHINE] else SET_HIERARCHY
        candidate_ids = available[op]
        logits = (output["machine_logits"] if op == SET_MACHINE else output["hierarchy_logits"])[0, -1]
        if not candidate_ids:
            raise AssertionError("Masked operation has no contract-valid argument")
        if policy == "uniform":
            argument_id = candidate_ids[int(torch.randint(len(candidate_ids), (1,), generator=generator))]
        elif policy == "decoder_sample":
            option_logits = logits.detach().cpu()[candidate_ids] / 0.8
            probabilities = torch.softmax(option_logits, dim=-1)
            selected = int(torch.multinomial(probabilities, 1, generator=generator))
            argument_id = candidate_ids[selected]
        else:
            option_logits = logits.detach().cpu()[candidate_ids]
            argument_id = candidate_ids[int(option_logits.argmax())]
        payload = catalogs[op][argument_id]
        previous_fingerprint = architecture_fingerprint(
            build_architecture(matmul_workload(2), state, constraints=constraints))
        state, graph = apply_action(state, op, payload, constraints)
        current_fingerprint = architecture_fingerprint(graph)
        trace.append({"op": op, "argument_id": argument_id, "arguments": payload,
                      "allowed_argument_count": len(candidate_ids),
                      "previous_fingerprint": previous_fingerprint,
                      "result_fingerprint": current_fingerprint,
                      "masked_operation_logits": True,
                      "masked_argument_logits": True})
        used.add(op)
        prefix_ops.append(selected_op)
        prefix_args.append(argument_id)

    graph = build_architecture(matmul_workload(2), state, constraints=constraints)
    report = validate_architecture(graph)
    if report.get("valid") is not True or report.get("symbolic_correct") is not True:
        raise ValueError("Final typed edit proposal did not pass the architecture contract")
    source_graph = build_architecture(matmul_workload(2), source_decisions, constraints=constraints)
    return {"decisions": state, "architecture": graph, "validation": report,
            "source_fingerprint": architecture_fingerprint(source_graph),
            "candidate_fingerprint": architecture_fingerprint(graph),
            "structurally_changed": architecture_fingerprint(source_graph) != architecture_fingerprint(graph),
            "objective": objective, "policy": policy, "action_trace": trace,
            "mask_receipts": mask_receipts}

