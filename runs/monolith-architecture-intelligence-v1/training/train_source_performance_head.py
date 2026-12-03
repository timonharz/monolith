"""Train the Stage-A Transformer's performance head on audited source labels.

The graph encoder is frozen. Only its three-target performance MLP is updated
from exact source-top measurement receipts. Families follow the frozen v1
split: Ibex/PicoRV32 for training, SERV for validation, and AES for test.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
V1 = ROOT / "runs/monolith-architecture-intelligence-v1"
TRAINING = V1 / "training"
CORPUS = V1 / "dataset/source-architecture/graphs.jsonl"
MANIFEST = V1 / "dataset/source-architecture/manifest.json"
MEASUREMENTS = V1 / "measurements/source-baselines/records.jsonl"
STAGE_A = TRAINING / "source-architecture-conditioned-pilot"
STAGE_B = TRAINING / "stage-b-source-baseline-pilot/summary.json"
OUT = TRAINING / "source-performance-head-pilot"
sys.path.insert(0, str(TRAINING))

from graph_transformer import GraphTransformerConfig, HierarchicalGraphTransformer  # noqa: E402
from runtime_device import resolve_training_device  # noqa: E402
from source_performance_linear_probe import (  # noqa: E402
    LAMBDA_GRID, TARGETS, audit_records, encoded_target, graph_embeddings, metrics, ridge_fit, sha,
    write_json,
)


TARGET_NAMES = ("log_area", "log_cell_count", "log_combinational_delay")
VALIDATION_TARGETS = ("log_area", "log_cell_count")
WEIGHT_DECAYS = (1e-4, 1e-3, 1e-2, 1e-1)
MAX_EPOCHS = 500
PATIENCE = 60
SEED = 4101


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _save_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _targets(rows: list[dict]) -> tuple[np.ndarray, np.ndarray, dict]:
    labels = np.full((len(rows), len(TARGET_NAMES)), np.nan, dtype=np.float64)
    mask = np.zeros_like(labels, dtype=bool)
    ids = {name: index for index, name in enumerate(TARGET_NAMES)}
    for row_index, row in enumerate(rows):
        for name, label in (row.get("measurement_labels") or {}).items():
            if name not in ids:
                continue
            labels[row_index, ids[name]] = encoded_target(label)
            mask[row_index, ids[name]] = True
    return labels, mask, ids


def _predict_log(normalized_prediction: np.ndarray, target_mean: np.ndarray,
                 target_std: np.ndarray) -> np.ndarray:
    return normalized_prediction * target_std[None, :] + target_mean[None, :]


def _evaluate_split(prediction: np.ndarray, labels: np.ndarray, mask: np.ndarray,
                    mean_prediction: np.ndarray, split_name: str) -> dict:
    output = {"split": split_name, "targets": {}}
    for target_index, name in enumerate(TARGET_NAMES):
        valid = mask[:, target_index]
        if not valid.any():
            output["targets"][name] = {"count": 0, "status": "no_labels"}
            continue
        output["targets"][name] = {
            "count": int(valid.sum()),
            "metric": TARGETS[name]["metric"],
            "unit": TARGETS[name]["unit"],
            "trained_performance_head": metrics(labels[valid, target_index], prediction[valid, target_index]),
            "training_mean_baseline": metrics(labels[valid, target_index], mean_prediction[valid, target_index]),
        }
    selected = [name for name in VALIDATION_TARGETS if output["targets"][name].get("count", 0) > 0]
    output["selection_score_log_mae"] = (float(np.mean([
        output["targets"][name]["trained_performance_head"]["log_mae"] for name in selected
    ])) if selected else None)
    return output


def train(output_dir: Path = OUT, device_name: str = "mps") -> dict:
    device = resolve_training_device(device_name)
    started = time.monotonic()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    rows, audit = audit_records(CORPUS, MANIFEST, MEASUREMENTS)
    if any(row.get("measurement_scope") != "source_top_baseline" for row in rows):
        raise ValueError("Performance head only accepts exact source-top baseline receipts")
    checkpoint_path = STAGE_A / "checkpoint.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    checkpoint_sha = sha(checkpoint_path)
    config = GraphTransformerConfig(**checkpoint["model_config"])
    if config.performance_targets != len(TARGET_NAMES):
        raise ValueError("Stage-A checkpoint performance-head width does not match the audited targets")
    embedding_map, embedding_checkpoint_sha = graph_embeddings(
        rows, checkpoint["metadata"], config, checkpoint_path, torch.device("cpu"), SEED)
    if checkpoint_sha != embedding_checkpoint_sha:
        raise ValueError("Embedding extractor used a different Stage-A checkpoint")

    split_rows = {split: [row for row in rows if row["split"] == split]
                  for split in ("train", "validation", "test")}
    if not all(split_rows[name] for name in split_rows):
        raise ValueError("Frozen source-family train/validation/test split is incomplete")
    train_rows, val_rows, test_rows = (split_rows[name] for name in ("train", "validation", "test"))
    all_ids = [row["record_id"] for row in rows]
    x_raw_by_id = embedding_map
    train_x_raw = np.stack([x_raw_by_id[row["record_id"]] for row in train_rows])
    val_x_raw = np.stack([x_raw_by_id[row["record_id"]] for row in val_rows])
    test_x_raw = np.stack([x_raw_by_id[row["record_id"]] for row in test_rows])

    x_mean = train_x_raw.mean(axis=0)
    x_std = train_x_raw.std(axis=0)
    x_std[x_std < 1e-6] = 1.0
    train_x = ((train_x_raw - x_mean) / x_std).astype(np.float32)
    val_x = ((val_x_raw - x_mean) / x_std).astype(np.float32)
    test_x = ((test_x_raw - x_mean) / x_std).astype(np.float32)

    train_y, train_mask, _ = _targets(train_rows)
    val_y, val_mask, _ = _targets(val_rows)
    test_y, test_mask, _ = _targets(test_rows)
    target_mean = np.zeros(len(TARGET_NAMES), dtype=np.float64)
    target_std = np.ones(len(TARGET_NAMES), dtype=np.float64)
    for index, name in enumerate(TARGET_NAMES):
        observed = train_mask[:, index]
        if not observed.any():
            raise ValueError(f"No training labels for {name}")
        target_mean[index] = train_y[observed, index].mean()
        observed_std = train_y[observed, index].std()
        target_std[index] = observed_std if observed_std > 1e-6 else 1.0
    train_y_filled = np.where(train_mask, train_y, target_mean[None, :])
    train_y_norm = ((train_y_filled - target_mean) / target_std).astype(np.float32)

    model = HierarchicalGraphTransformer(config)
    model.load_state_dict(checkpoint["model_state"])
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    head = model.performance_head.to(device)
    if head is None:
        raise ValueError("Stage-A model has no performance head")
    for parameter in head.parameters():
        parameter.requires_grad_(True)
    initial_head_state = {key: value.detach().clone() for key, value in head.state_dict().items()}
    random_head_state = deepcopy(initial_head_state)

    train_x_t = torch.from_numpy(train_x).to(device)
    train_y_t = torch.from_numpy(train_y_norm).to(device)
    train_mask_t = torch.from_numpy(train_mask).to(device)
    val_x_t = torch.from_numpy(val_x).to(device)
    test_x_t = torch.from_numpy(test_x).to(device)
    history_rows = []
    best = {"score": math.inf, "weight_decay": None, "epoch": None, "state": None}
    all_runs = []
    for weight_decay in WEIGHT_DECAYS:
        head.load_state_dict(initial_head_state)
        optimizer = torch.optim.AdamW(head.parameters(), lr=0.003, weight_decay=weight_decay)
        local_best = math.inf
        local_best_epoch = 0
        local_best_state = None
        no_improvement = 0
        for epoch in range(1, MAX_EPOCHS + 1):
            head.train()
            optimizer.zero_grad(set_to_none=True)
            prediction = head(train_x_t)
            loss = F.mse_loss(prediction[train_mask_t], train_y_t[train_mask_t])
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite source performance-head loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optimizer.step()

            head.eval()
            with torch.no_grad():
                val_norm = head(val_x_t).detach().cpu().numpy().astype(np.float64)
            val_prediction = _predict_log(val_norm, target_mean, target_std)
            val_metrics = _evaluate_split(val_prediction, val_y, val_mask,
                                          np.broadcast_to(target_mean, val_y.shape), "validation")
            score = val_metrics["selection_score_log_mae"]
            history_rows.append({"weight_decay": weight_decay, "epoch": epoch,
                                 "train_normalized_mse": float(loss.detach().cpu()),
                                 "validation_log_mae": score,
                                 "validation_targets": {name: val_metrics["targets"][name].get("trained_performance_head", {}).get("log_mae")
                                                        for name in TARGET_NAMES}})
            if score < local_best - 1e-10:
                local_best = score
                local_best_epoch = epoch
                local_best_state = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
                no_improvement = 0
            else:
                no_improvement += 1
            if no_improvement >= PATIENCE:
                break
        if local_best_state is None:
            raise RuntimeError("No validation checkpoint was selected for a weight-decay run")
        all_runs.append({"weight_decay": weight_decay, "best_epoch": local_best_epoch,
                         "best_validation_log_mae": local_best})
        if (local_best, weight_decay, local_best_epoch) < (
            best["score"], best["weight_decay"] if best["weight_decay"] is not None else math.inf,
            best["epoch"] if best["epoch"] is not None else math.inf):
            best = {"score": local_best, "weight_decay": weight_decay,
                    "epoch": local_best_epoch, "state": local_best_state}

    head.load_state_dict(best["state"])
    head.eval()
    with torch.no_grad():
        val_prediction = _predict_log(head(val_x_t).detach().cpu().numpy().astype(np.float64), target_mean, target_std)
        test_prediction = _predict_log(head(test_x_t).detach().cpu().numpy().astype(np.float64), target_mean, target_std)
        random_head = deepcopy(head)
        random_head.load_state_dict(random_head_state)
        random_val = _predict_log(random_head(val_x_t).detach().cpu().numpy().astype(np.float64), target_mean, target_std)
        random_test = _predict_log(random_head(test_x_t).detach().cpu().numpy().astype(np.float64), target_mean, target_std)
    val_mean_prediction = np.broadcast_to(target_mean, val_y.shape)
    test_mean_prediction = np.broadcast_to(target_mean, test_y.shape)

    # Reproduce the earlier frozen-embedding ridge comparison under the same audited joins.
    ridge_comparison = {}
    for target_index, target_name in enumerate(TARGET_NAMES):
        if not train_mask[:, target_index].any() or not val_mask[:, target_index].any() or not test_mask[:, target_index].any():
            ridge_comparison[target_name] = {"status": "insufficient_family_split"}
            continue
        tr_x = np.stack([x_raw_by_id[row["record_id"]] for row in train_rows if target_name in (row.get("measurement_labels") or {})])
        va_rows = [row for row in val_rows if target_name in (row.get("measurement_labels") or {})]
        te_rows = [row for row in test_rows if target_name in (row.get("measurement_labels") or {})]
        tr_rows = [row for row in train_rows if target_name in (row.get("measurement_labels") or {})]
        tr_y = np.asarray([encoded_target(row["measurement_labels"][target_name]) for row in tr_rows])
        va_y = np.asarray([encoded_target(row["measurement_labels"][target_name]) for row in va_rows])
        te_y = np.asarray([encoded_target(row["measurement_labels"][target_name]) for row in te_rows])
        va_x = np.stack([x_raw_by_id[row["record_id"]] for row in va_rows])
        te_x = np.stack([x_raw_by_id[row["record_id"]] for row in te_rows])
        scores = []
        for regularization in LAMBDA_GRID:
            pred = ridge_fit(tr_x, tr_y, va_x, regularization)
            scores.append({"regularization": regularization,
                           "validation_log_mse": float(np.mean((pred - va_y) ** 2))})
        chosen = min(scores, key=lambda row: (row["validation_log_mse"], row["regularization"]))
        ridge_test = ridge_fit(tr_x, tr_y, te_x, chosen["regularization"])
        ridge_comparison[target_name] = {
            "selected_regularization": chosen["regularization"],
            "test": metrics(te_y, ridge_test),
            "training_mean_baseline": metrics(te_y, np.full_like(te_y, float(tr_y.mean()))),
        }

    validation_summary = _evaluate_split(val_prediction, val_y, val_mask, val_mean_prediction, "validation")
    test_summary = _evaluate_split(test_prediction, test_y, test_mask, test_mean_prediction, "test")
    random_validation_summary = _evaluate_split(random_val, val_y, val_mask, val_mean_prediction, "validation_random_head")
    random_test_summary = _evaluate_split(random_test, test_y, test_mask, test_mean_prediction, "test_random_head")
    training_summary = {"record_count": len(train_rows), "targets": {}}
    train_prediction = _predict_log(head(train_x_t).detach().cpu().numpy().astype(np.float64), target_mean, target_std)
    for index, name in enumerate(TARGET_NAMES):
        observed = train_mask[:, index]
        training_summary["targets"][name] = {"count": int(observed.sum()),
            "trained_performance_head": metrics(train_y[observed, index], train_prediction[observed, index]),
            "training_mean_baseline": metrics(train_y[observed, index], np.full(int(observed.sum()), target_mean[index]))}

    output_dir.mkdir(parents=True, exist_ok=True)
    final_model = HierarchicalGraphTransformer(config)
    final_model.load_state_dict(checkpoint["model_state"])
    final_model.performance_head.load_state_dict(best["state"])
    saved_model = {
        "schema_version": "monolith-v1-source-performance-head-checkpoint-v1",
        "source_corpus_sha256": audit["corpus_sha256"] if "corpus_sha256" in audit else sha(CORPUS),
        "measurement_records_sha256": audit["measurement_record_sha256"],
        "stage_a_checkpoint_sha256": checkpoint_sha,
        "source_family_splits": audit["source_family_splits"],
        "performance_head_state": best["state"],
        "model_config": config.to_dict(),
        "target_names": list(TARGET_NAMES),
        "target_mean": target_mean.tolist(), "target_std": target_std.tolist(),
        "embedding_mean": x_mean.tolist(), "embedding_std": x_std.tolist(),
        "training_ids": [row["record_id"] for row in train_rows],
        "best_weight_decay": best["weight_decay"], "best_epoch": best["epoch"],
    }
    _save_checkpoint(output_dir / "checkpoint.pt", saved_model)
    write_json(output_dir / "history.json", {"runs": all_runs, "epoch_history": history_rows})
    stage_b = json.loads(STAGE_B.read_text())
    summary = {
        "schema_version": "monolith-v1-source-performance-head-pilot-v1",
        "status": "complete",
        "experiment": "Frozen family-train Stage-A encoder with supervised training of the existing three-target Transformer performance head.",
        "data_audit": audit,
        "source_corpus_sha256": sha(CORPUS),
        "measurement_records_sha256": sha(MEASUREMENTS),
        "stage_a_checkpoint_sha256": checkpoint_sha,
        "model": {"parameter_count_total": HierarchicalGraphTransformer.parameter_count(final_model),
                  "trainable_parameter_count": sum(value.numel() for value in best["state"].values()),
                  "encoder_frozen": True, "performance_head_trained": True,
                  "target_names": list(TARGET_NAMES), "device": str(device), "dtype": "float32"},
        "training": {"seed": SEED, "weight_decay_grid": list(WEIGHT_DECAYS),
                     "learning_rate": 0.003, "maximum_epochs_per_weight_decay": MAX_EPOCHS,
                     "early_stopping_patience": PATIENCE,
                     "selected_weight_decay": best["weight_decay"], "selected_epoch": best["epoch"],
                     "validation_selection_target": "mean log1p MAE of mapped area and mapped cell count on SERV",
                     "runs": all_runs, "history_path": str(output_dir / "history.json"),
                     "device": str(device)},
        "training_metrics": training_summary,
        "validation_metrics": validation_summary,
        "test_metrics": test_summary,
        "random_head_control": {"validation": random_validation_summary, "test": random_test_summary},
        "frozen_embedding_ridge_control": ridge_comparison,
        "previous_stage_b_frozen_probe_test": {
            name: next((row["targets"][name]["test"] for row in stage_b.get("representations", [])
                        if row.get("representation") == "frozen_stage_a_transformer"), {}).get("probe")
            for name in TARGET_NAMES
        },
        "checkpoint": str(output_dir / "checkpoint.pt"),
        "checkpoint_sha256": sha(output_dir / "checkpoint.pt"),
        "elapsed_seconds": time.monotonic() - started,
        "limitations": [
            "Only 19 measured training tops from two source families, 15 SERV validation tops from one family, and 7 AES test tops from one family have area/cell-count labels.",
            "Combinational delay has only four training labels, one validation label, and two test labels; it is too sparse for a reliable timing predictor.",
            "The encoder is frozen and was pretrained only on the source-family training split. The supervised head has about 132k parameters but just 19 area/cell-count examples.",
            "The test family is AES and is evaluated once after validation selected the weight decay and epoch; no family confidence interval is supported.",
            "These labels are Yosys/ABC mapped library estimates and limited pre-layout combinational OpenSTA results, not routed PPA, energy, or silicon measurements.",
            "Generated Tier-D descendants are excluded; this checkpoint trains only from exact, hash-joined authentic source-top measurement receipts.",
        ],
    }
    write_json(output_dir / "summary.json", summary)
    return summary


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="mps")
    args = parser.parse_args()
    summary = train(args.output_dir, args.device)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
