"""Train the N=2 typed edit decoder from verified Tier-D search outcomes."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
V1 = ROOT / "runs/monolith-architecture-intelligence-v1"
sys.path.insert(0, str(HERE))

from typed_edit_decoder import (  # noqa: E402
    OBJECTIVES,
    SET_HIERARCHY,
    SET_MACHINE,
    TypedEditDecoder,
    batch_targets,
    build_examples,
    canonical,
    encode_architecture,
    load_measured_candidates,
    load_stage_a_encoder,
    pad_memory,
    sha256_file,
)
from runtime_device import resolve_training_device  # noqa: E402


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_torch(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def prepare_examples(rows, catalogs, constraints, encoder, metadata, device):
    encoded = {}
    for row in rows:
        memory, mask = encode_architecture(row["architecture"], row["candidate_id"],
                                           encoder, metadata, device)
        encoded[row["candidate_id"]] = {"memory": memory.cpu(), "memory_mask": mask.cpu()}
    train_rows, valid_rows = rows[:24], rows[24:]
    if len(train_rows) != 24 or len(valid_rows) != 8:
        raise ValueError("The pilot expects the frozen 24/8 source/validation split")
    training = build_examples(train_rows, train_rows, catalogs, constraints, split="train")
    validation = build_examples(valid_rows, train_rows, catalogs, constraints, split="validation")
    for sample in (*training, *validation):
        sample["memory"] = encoded[sample["source_id"]]["memory"]
        sample["memory_mask"] = encoded[sample["source_id"]]["memory_mask"]
    return training, validation


def evaluate_epoch(model, examples, device, *, batch_size=16):
    model.eval()
    total_loss = 0.0
    count = 0
    op_correct = op_total = 0
    machine_correct = machine_total = 0
    hierarchy_correct = hierarchy_total = 0
    with torch.no_grad():
        for start in range(0, len(examples), batch_size):
            rows = examples[start:start + batch_size]
            memory, memory_mask = pad_memory(rows, device)
            objective, previous_ops, previous_args, target_ops, target_args = batch_targets(rows, 3, device)
            output = model(memory, memory_mask, objective, previous_ops, previous_args)
            loss = model_loss(output, target_ops, target_args)
            active = target_ops != -100
            total_loss += float(loss) * len(rows)
            count += len(rows)
            op_correct += int((output["op_logits"].argmax(-1)[active] == target_ops[active]).sum())
            op_total += int(active.sum())
            machine_mask = active & (target_ops == 0)
            if machine_mask.any():
                machine_correct += int((output["machine_logits"].argmax(-1)[machine_mask]
                                        == target_args[machine_mask]).sum())
                machine_total += int(machine_mask.sum())
            hierarchy_mask = active & (target_ops == 1)
            if hierarchy_mask.any():
                hierarchy_correct += int((output["hierarchy_logits"].argmax(-1)[hierarchy_mask]
                                          == target_args[hierarchy_mask]).sum())
                hierarchy_total += int(hierarchy_mask.sum())
    return {
        "loss": total_loss / max(count, 1),
        "examples": count,
        "operation_accuracy_teacher_forced": op_correct / max(op_total, 1),
        "operation_tokens": op_total,
        "machine_argument_accuracy_teacher_forced": machine_correct / max(machine_total, 1),
        "machine_argument_tokens": machine_total,
        "hierarchy_argument_accuracy_teacher_forced": hierarchy_correct / max(hierarchy_total, 1),
        "hierarchy_argument_tokens": hierarchy_total,
    }


def model_loss(output, target_ops, target_args):
    from typed_edit_decoder import decoder_loss
    return decoder_loss(output, target_ops, target_args)


def run(*, epochs: int = 120, seed: int = 1702, device_name: str = "mps",
        output_dir: Path | None = None, learning_rate: float = 3e-4,
        batch_size: int = 16) -> dict:
    if epochs < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("Epochs, batch size and learning rate must be positive")
    output_dir = output_dir or HERE / "typed-edit-decoder-pilot"
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(2)
    device = resolve_training_device(device_name)

    data_dir = V1 / "search/transformer-prior-rerank-pilot"
    source_candidates = load_measured_candidates(data_dir)
    if len(source_candidates) != 32:
        raise ValueError("The seed-11 training pool must contain 32 usable evaluated candidates")
    constraints = deepcopy(source_candidates[0]["architecture"].get("constraints", {}))
    if not constraints:
        raise ValueError("The measured proposal pool does not record architecture constraints")
    train_candidates = source_candidates[:24]
    # Preserve structured payloads in the same deterministic order used by
    # contract-masked inference.
    from typed_edit_decoder import action_catalog
    catalogs = action_catalog(train_candidates)

    stage_a_checkpoint = HERE / "source-architecture-conditioned-pilot/checkpoint.pt"
    source_corpus = V1 / "dataset/source-architecture/graphs.jsonl"
    encoder, metadata, encoder_config, corpus_sha = load_stage_a_encoder(
        stage_a_checkpoint, source_corpus, device)
    examples, validation = prepare_examples(source_candidates, catalogs, constraints,
                                           encoder, metadata, device)
    train_ids = {row["candidate_id"] for row in train_candidates}
    validation_ids = {row["candidate_id"] for row in source_candidates[24:]}
    if train_ids & validation_ids:
        raise ValueError("Candidate source IDs leaked across the seed-11 train/validation split")

    model = TypedEditDecoder(graph_hidden=encoder_config.hidden,
                             machine_arguments=len(catalogs[SET_MACHINE]),
                             hierarchy_arguments=len(catalogs[SET_HIERARCHY]),
                             hidden=256, heads=8, layers=2, dropout=0.1,
                             max_steps=3).to(device)
    initial_state = deepcopy(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    history = []
    best_loss = float("inf")
    best_state = None
    best_optimizer = None
    best_epoch = None
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        order = list(range(len(examples)))
        random.Random(seed + epoch).shuffle(order)
        total, seen = 0.0, 0
        for start in range(0, len(order), batch_size):
            batch = [examples[index] for index in order[start:start + batch_size]]
            memory, memory_mask = pad_memory(batch, device)
            objective, previous_ops, previous_args, target_ops, target_args = batch_targets(batch, 3, device)
            optimizer.zero_grad(set_to_none=True)
            output = model(memory, memory_mask, objective, previous_ops, previous_args)
            loss = model_loss(output, target_ops, target_args)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach()) * len(batch)
            seen += len(batch)
        validation_metrics = evaluate_epoch(model, validation, device, batch_size=batch_size)
        row = {"epoch": epoch, "train_loss": total / max(seen, 1), **validation_metrics}
        history.append(row)
        if validation_metrics["loss"] < best_loss:
            best_loss = validation_metrics["loss"]
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
            best_optimizer = deepcopy(optimizer.state_dict())

    if best_state is None:
        raise RuntimeError("The edit decoder did not produce a checkpoint")
    model.load_state_dict(best_state)
    elapsed = time.perf_counter() - started
    model_params = sum(parameter.numel() for parameter in model.parameters())
    encoder_params = sum(parameter.numel() for parameter in encoder.parameters())
    summary = {
        "protocol": "monolith-v1-typed-edit-decoder-pilot-v1",
        "status": "trained",
        "target": "N=2 signed-int8, wrap32 matrix multiply",
        "source_data": {
            "provenance_tier": "D_generated_descendant_inference_only",
            "candidate_rows": len(source_candidates),
            "train_candidates": len(train_candidates),
            "validation_candidates": len(validation_ids),
            "all_targets_passed_finite_functional_verification": True,
            "all_targets_have_mapped_synthesis": True,
            "formal_proofs": 0,
            "source_architecture_training_eligibility": False,
            "objectives": list(OBJECTIVES),
            "training_examples": len(examples),
            "validation_examples": len(validation),
        },
        "model": {
            "encoder": "frozen Stage-A hierarchical Graph Transformer",
            "encoder_parameters": encoder_params,
            "decoder_parameters": model_params,
            "combined_parameters": encoder_params + model_params,
            "hidden": model.hidden,
            "attention_heads": 8,
            "decoder_layers": 2,
            "machine_argument_values": len(catalogs[SET_MACHINE]),
            "hierarchy_argument_values": len(catalogs[SET_HIERARCHY]),
            "typed_operations": [SET_MACHINE, SET_HIERARCHY, "stop"],
        },
        "training": {"seed": seed, "epochs": epochs, "best_validation_epoch": best_epoch,
                     "best_validation_loss": best_loss, "learning_rate": learning_rate,
                     "batch_size": batch_size, "updates": epochs * ((len(examples)+batch_size-1)//batch_size),
                     "elapsed_seconds": elapsed, "device": str(device)},
        "validation": history[best_epoch - 1],
        "constraints": constraints,
        "identities": {
            "stage_a_checkpoint_sha256": sha256_file(stage_a_checkpoint),
            "source_architecture_corpus_sha256": corpus_sha,
            "seed11_candidate_pool_sha256": sha256_file(data_dir / "candidate-pools.jsonl"),
            "seed11_evaluation_ledger_sha256": sha256_file(data_dir / "candidate-pool-evaluations.jsonl"),
            "split": "seed11 pool_index 0-23 train; 24-31 validation; seed23 held out for proposal evaluation",
        },
        "interpretation": "This bounded imitation pilot learns local typed edits from verified generated descendants. It does not convert them into authentic-source pretraining records or establish generalization to human architectures.",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    save_torch(output_dir / "initial.pt", {"model_state": initial_state,
                                           "machine_argument_values": catalogs[SET_MACHINE],
                                           "hierarchy_argument_values": catalogs[SET_HIERARCHY],
                                           "seed": seed})
    save_torch(output_dir / "checkpoint.pt", {
        "model_state": model.state_dict(), "optimizer_state": best_optimizer,
        "model_config": {"graph_hidden": encoder_config.hidden,
                         "machine_arguments": len(catalogs[SET_MACHINE]),
                         "hierarchy_arguments": len(catalogs[SET_HIERARCHY]),
                         "hidden": 256, "heads": 8, "layers": 2, "dropout": 0.1,
                         "max_steps": 3},
        "catalogs": catalogs, "constraints": constraints,
        "identity": summary["identities"], "summary": summary,
    })
    write_json(output_dir / "history.json", history)
    write_json(output_dir / "summary.json", summary)
    training_rows = [{key: value for key, value in row.items() if key not in {"memory", "memory_mask"}}
                     for row in examples]
    validation_rows = [{key: value for key, value in row.items() if key not in {"memory", "memory_mask"}}
                       for row in validation]
    write_json(output_dir / "action-training-manifest.json", {
        "protocol": "monolith-v1-typed-edit-decoder-actions-v1",
        "train_examples": training_rows,
        "validation_examples": validation_rows,
        "catalogs": catalogs,
        "candidate_provenance": "Tier-D generated descendant pool; training targets require complete finite verification and mapped synthesis; labels are evaluator outcomes, not authentic source data.",
    })
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--seed", type=int, default=1702)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="mps")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    print(json.dumps(run(epochs=args.epochs, seed=args.seed, device_name=args.device,
                         output_dir=args.output_dir, learning_rate=args.learning_rate,
                         batch_size=args.batch_size), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
