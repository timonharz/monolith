#!/usr/bin/env python3
"""Small family-held-out PPA ranking pilot on verified real-source outcomes.

The pretrained Graph Transformer is frozen. A tiny pairwise rank head is fit
only on within-family comparisons from the frozen source-family train split;
SERV selects stopping and AES is held out for the final report.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
TRACK = ROOT / "runs/monolith-architecture-intelligence-v1"
TRAINING = TRACK / "training"
DATASET = TRACK / "dataset/multi-family-verified-source-outcomes-v2"
GRAPH_CORPUS = TRACK / "dataset/source-architecture/graphs.jsonl"
GRAPH_MANIFEST = TRACK / "dataset/source-architecture/manifest.json"
ENCODER_CHECKPOINT = TRAINING / "source-architecture-conditioned-pilot/checkpoint.pt"
OUTPUT = TRAINING / "real-source-ppa-ranker-mps-v2"
sys.path.insert(0, str(TRAINING))

from graph_transformer import GraphTransformerConfig  # noqa: E402
from runtime_device import resolve_training_device  # noqa: E402
from source_performance_linear_probe import graph_embeddings, sha  # noqa: E402

SEED = 20261122
MAX_EPOCHS = 250
PATIENCE = 35
LEARNING_RATE = 0.01
WEIGHT_DECAY = 0.01


def write_immutable(path: Path, value: dict) -> None:
    payload = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text() != payload:
            raise FileExistsError(f"Refusing to overwrite a different ranker artifact: {path}")
        return
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(payload)
    temp.replace(path)


def load_outcomes() -> tuple[list[dict], dict[str, dict], dict]:
    summary_path = DATASET / "summary.json"
    rows_path = DATASET / "records.jsonl"
    summary = json.loads(summary_path.read_text())
    if summary.get("status") != "complete":
        raise ValueError("Verified real-source outcome dataset is incomplete")
    if summary.get("ranker_admission", {}).get("sequential_prelayout") != "admitted":
        raise ValueError("Dataset did not explicitly admit sequential pre-layout outcomes for this pilot")
    corpus_manifest = json.loads(GRAPH_MANIFEST.read_text())
    if sha(GRAPH_CORPUS) != corpus_manifest.get("corpus_sha256"):
        raise ValueError("Source graph corpus hash does not match its frozen manifest")
    graph_map = {}
    for line in GRAPH_CORPUS.read_text().splitlines():
        if line.strip():
            graph = json.loads(line)
            graph_map[graph["record_id"]] = graph
    rows = [json.loads(line) for line in rows_path.read_text().splitlines() if line.strip()]
    if len(rows) != summary.get("record_count"):
        raise ValueError("Outcome JSONL count differs from dataset summary")
    selected = []
    for row in rows:
        if row.get("ranker_admission") != "sequential_prelayout":
            continue
        graph = graph_map.get(row["graph_record_id"])
        if graph is None or graph["provenance"]["design_id"] != row["design_id"]:
            raise ValueError(f"Exact source graph is missing for {row['design_id']}")
        if row["source_family"] != graph["provenance"]["family"] or row["split"] != graph["split"]:
            raise ValueError(f"Source graph family/split mismatch for {row['design_id']}")
        if row["verification"]["status"] != "pass":
            raise ValueError(f"Unverified row reached ranker admission: {row['design_id']}")
        if row["timing"]["qualification_status"] != "qualified":
            raise ValueError(f"Unqualified timing row reached ranker admission: {row['design_id']}")
        row["graph_record"] = graph
        selected.append(row)
    if not selected:
        raise ValueError("No sequential real-source outcomes passed the formal/timing gates")
    return selected, graph_map, summary


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def encode(records: list[dict], device: torch.device, checkpoint: dict,
           config: GraphTransformerConfig) -> tuple[dict[str, np.ndarray], float]:
    start = time.perf_counter()
    vectors, encoder_hash = graph_embeddings(
        records, checkpoint["metadata"], config, ENCODER_CHECKPOINT, device, SEED)
    _sync(device)
    if encoder_hash != sha(ENCODER_CHECKPOINT):
        raise ValueError("Graph encoder checkpoint changed during embedding extraction")
    return vectors, time.perf_counter() - start


def pair_data(rows: list[dict], ids: list[int], target: str) -> tuple[np.ndarray, np.ndarray]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for index in ids:
        grouped[rows[index]["source_family"]].append(index)
    pair_indices, pair_labels = [], []
    for family in sorted(grouped):
        members = grouped[family]
        for left_pos, left in enumerate(members):
            for right in members[left_pos + 1:]:
                a = float(rows[left]["ppa_outcome"][target])
                b = float(rows[right]["ppa_outcome"][target])
                if math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12):
                    continue
                pair_indices.append((left, right))
                pair_labels.append(1.0 if a < b else 0.0)
    return np.asarray(pair_indices, dtype=np.int64).reshape(-1, 2), np.asarray(pair_labels, dtype=np.float32)


def pair_metrics(scores: np.ndarray, pairs: np.ndarray, labels: np.ndarray) -> dict:
    if len(pairs) == 0:
        return {"pair_count": 0, "pairwise_accuracy": None, "kendall_tau_a": None}
    differences = scores[pairs[:, 0]] - scores[pairs[:, 1]]
    pred = (differences > 1e-12).astype(np.float32)
    ties = np.abs(differences) <= 1e-12
    correct = ((pred == labels) & ~ties).sum()
    tie_count = int(ties.sum())
    accuracy = (float(correct) + 0.5 * tie_count) / len(pairs)
    return {"pair_count": int(len(pairs)), "pairwise_accuracy": float(accuracy),
            "kendall_tau_a": float((2.0 * float(correct) + tie_count) / len(pairs) - 1.0),
            "prediction_ties": tie_count}


def proxy_scores(rows: list[dict], target: str) -> np.ndarray:
    if target == "area_library_units_after_buffer_repair":
        # Lower graph node count predicts better area; return a higher-is-better score.
        return np.asarray([-len(row["graph_record"]["nodes"]) for row in rows], dtype=np.float64)
    # Structural graph size is a deliberately simple timing proxy control.
    return np.asarray([-len(row["graph_record"]["nodes"]) for row in rows], dtype=np.float64)


def fit_head(rows: list[dict], x: np.ndarray, train_pairs: np.ndarray,
             train_labels: np.ndarray, validation_pairs: np.ndarray,
             validation_labels: np.ndarray, device: torch.device,
             seed: int) -> tuple[nn.Module, dict]:
    torch.manual_seed(seed)
    head = nn.Linear(x.shape[1], 1, bias=True).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    x_t = torch.from_numpy(x.astype(np.float32)).to(device)
    train_idx = torch.from_numpy(train_pairs).to(device)
    train_y = torch.from_numpy(train_labels).to(device)
    val_idx = torch.from_numpy(validation_pairs).to(device)
    val_y = torch.from_numpy(validation_labels).to(device)
    best_state, best_loss, best_epoch = None, math.inf, None
    best_accuracy, stale = None, 0
    history = []
    started = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        head.train()
        optimizer.zero_grad(set_to_none=True)
        train_scores = head(x_t).squeeze(-1)
        logits = train_scores[train_idx[:, 0]] - train_scores[train_idx[:, 1]]
        loss = F.binary_cross_entropy_with_logits(logits, train_y)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite pairwise ranking loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        optimizer.step()
        head.eval()
        with torch.no_grad():
            score = head(x_t).squeeze(-1)
            val_logits = score[val_idx[:, 0]] - score[val_idx[:, 1]]
            val_loss = float(F.binary_cross_entropy_with_logits(val_logits, val_y).detach().cpu())
            val_accuracy = float(((val_logits > 0) == (val_y > 0.5)).float().mean().detach().cpu())
        history.append({"epoch": epoch, "training_pairwise_bce": float(loss.detach().cpu()),
                        "validation_pairwise_bce": val_loss, "validation_pairwise_accuracy": val_accuracy})
        if val_loss < best_loss - 1e-8:
            best_loss, best_epoch, best_accuracy = val_loss, epoch, val_accuracy
            best_state = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if stale >= PATIENCE:
            break
    if best_state is None:
        raise RuntimeError("No validation-selected pairwise checkpoint")
    head.load_state_dict(best_state)
    _sync(device)
    return head, {"epochs_run": len(history), "best_epoch": best_epoch,
                  "best_validation_pairwise_bce": best_loss,
                  "best_validation_pairwise_accuracy": best_accuracy,
                  "fit_seconds": time.perf_counter() - started,
                  "history": history, "state_dict": best_state}


def run(output_dir: Path = OUTPUT) -> dict:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing ranker experiment artifacts: {output_dir}")
    device = resolve_training_device("mps")
    if device.type != "mps":
        raise RuntimeError("This experiment must run on Apple MPS; refusing another device")
    torch.set_num_threads(2)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    rows, _, dataset_summary = load_outcomes()
    checkpoint = torch.load(ENCODER_CHECKPOINT, map_location="cpu", weights_only=False)
    config = GraphTransformerConfig(**checkpoint["model_config"])
    graph_records = [row["graph_record"] for row in rows]

    # Device qualification uses the same graph encoder and exact rows on CPU
    # and MPS; ranking-head updates below run on MPS and have a CPU control.
    mps_vectors, mps_embedding_seconds = encode(graph_records, device, checkpoint, config)
    cpu_device = torch.device("cpu")
    cpu_vectors, cpu_embedding_seconds = encode(graph_records, cpu_device, checkpoint, config)
    embedding_diffs = [float(np.max(np.abs(mps_vectors[key] - cpu_vectors[key])))
                       for key in mps_vectors]
    maximum_embedding_abs_error = max(embedding_diffs, default=0.0)
    if maximum_embedding_abs_error > 2e-3:
        raise RuntimeError(f"CPU/MPS Graph Transformer embeddings disagree: {maximum_embedding_abs_error}")

    embedding = np.stack([mps_vectors[row["graph_record_id"]] for row in rows])
    splits = {name: [index for index, row in enumerate(rows) if row["split"] == name]
              for name in ("train", "validation", "test")}
    if not all(splits.values()):
        raise ValueError(f"Frozen source family split is incomplete: { {k: len(v) for k,v in splits.items()} }")
    train_families = sorted({rows[index]["source_family"] for index in splits["train"]})
    validation_families = sorted({rows[index]["source_family"] for index in splits["validation"]})
    test_families = sorted({rows[index]["source_family"] for index in splits["test"]})
    if (train_families != ["ibex", "picorv32"] or validation_families != ["serv"]
            or test_families != ["aes"]):
        raise ValueError(f"Unexpected source-family partition: train={train_families}, validation={validation_families}, test={test_families}")

    # Train-only feature normalization; no PPA values from validation/test
    # families enter the fit.
    x_mean = embedding[splits["train"]].mean(axis=0)
    x_std = embedding[splits["train"]].std(axis=0)
    x_std[x_std < 1e-6] = 1.0
    x = ((embedding - x_mean) / x_std).astype(np.float32)
    targets = {
        "mapped_area": "area_library_units_after_buffer_repair",
        "sequential_min_period": "estimated_min_period_ns",
    }
    target_results = {}
    checkpoint_heads = {}
    histories = {}
    cpu_mps_fit_times = {}
    for target_name, field in targets.items():
        train_pairs, train_labels = pair_data(rows, splits["train"], field)
        val_pairs, val_labels = pair_data(rows, splits["validation"], field)
        test_pairs, test_labels = pair_data(rows, splits["test"], field)
        if not len(train_pairs) or not len(val_pairs) or not len(test_pairs):
            raise ValueError(f"Insufficient within-family pairwise comparisons for {target_name}: "
                             f"train={len(train_pairs)}, validation={len(val_pairs)}, test={len(test_pairs)}")

        started = time.perf_counter()
        mps_head, fit = fit_head(rows, x, train_pairs, train_labels, val_pairs,
                                 val_labels, device, SEED)
        mps_seconds = fit["fit_seconds"]
        with torch.no_grad():
            mps_scores = mps_head(torch.from_numpy(x).to(device)).squeeze(-1).detach().cpu().numpy()
        _sync(device)

        # A matched explicit CPU control checks the tiny rank-head fit cost.
        cpu_head, cpu_fit = fit_head(rows, x, train_pairs, train_labels, val_pairs,
                                     val_labels, cpu_device, SEED)
        with torch.no_grad():
            cpu_scores = cpu_head(torch.from_numpy(x).to(cpu_device)).squeeze(-1).numpy()

        test_model = pair_metrics(mps_scores, test_pairs, test_labels)
        test_size = pair_metrics(proxy_scores(rows, field), test_pairs, test_labels)
        val_model = pair_metrics(mps_scores, val_pairs, val_labels)
        target_results[target_name] = {
            "metric": field,
            "direction": "lower is better",
            "comparisons_by_split": {"train": int(len(train_pairs)),
                                     "validation": int(len(val_pairs)),
                                     "test": int(len(test_pairs))},
            "validation": {"pairwise_ranker": val_model,
                           "graph_node_count_proxy": pair_metrics(proxy_scores(rows, field), val_pairs, val_labels),
                           "uniform_expected_accuracy": 0.5},
            "test": {"pairwise_ranker": test_model,
                     "graph_node_count_proxy": test_size,
                     "uniform_expected_accuracy": 0.5,
                     "prediction_table": [
                         {"design_id": row["design_id"], "family": row["source_family"],
                          "true_value": float(row["ppa_outcome"][field]),
                          "ranker_score_higher_is_better": float(mps_scores[index]),
                          "graph_node_count": len(row["graph_record"]["nodes"])}
                         for index, row in enumerate(rows) if row["split"] == "test"
                     ]},
            "mps_training": {k: v for k, v in fit.items() if k not in {"state_dict", "history"}},
            "cpu_control": {k: v for k, v in cpu_fit.items() if k not in {"state_dict", "history"}},
            "cpu_mps_training_speedup": float(cpu_fit["fit_seconds"] / max(mps_seconds, 1e-12)),
        }
        cpu_mps_fit_times[target_name] = {"cpu_seconds": cpu_fit["fit_seconds"],
                                         "mps_seconds": mps_seconds,
                                         "cpu_over_mps_speedup": cpu_fit["fit_seconds"] / max(mps_seconds, 1e-12),
                                         "cpu_mps_score_max_abs_error": float(np.max(np.abs(cpu_scores - mps_scores)))}
        checkpoint_heads[target_name] = fit["state_dict"]
        histories[target_name] = {"mps": fit["history"], "cpu_control": cpu_fit["history"]}

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "ranker-checkpoint.pt"
    checkpoint_payload = {
        "schema_version": "monolith-real-source-pairwise-ppa-ranker-mps-v1",
        "encoder_checkpoint_sha256": sha(ENCODER_CHECKPOINT),
        "dataset_manifest_sha256": sha(DATASET / "summary.json"),
        "graph_corpus_sha256": sha(GRAPH_CORPUS),
        "embedding_mean": x_mean.tolist(),
        "embedding_std": x_std.tolist(),
        "target_fields": targets,
        "heads": checkpoint_heads,
        "seed": SEED,
        "device_trained": "mps",
    }
    temp = checkpoint_path.with_suffix(".pt.tmp")
    torch.save(checkpoint_payload, temp)
    temp.replace(checkpoint_path)
    history_path = output_dir / "history.json"
    write_immutable(history_path, histories)
    family_counts = {}
    for row in rows:
        family_counts[row["source_family"]] = family_counts.get(row["source_family"], 0) + 1
    summary = {
        "schema_version": "monolith-real-source-ppa-ranking-experiment-v1",
        "status": "complete",
        "experiment": "Frozen hierarchical Graph Transformer embeddings with tiny pairwise area and timing rank heads; source-family split held fixed.",
        "dataset": {
            "path": str(DATASET.relative_to(ROOT) / "summary.json"),
            "sha256": sha(DATASET / "summary.json"),
            "qualifying_rows": len(rows),
            "source_families": family_counts,
            "heldout_split": {"train": train_families, "validation": validation_families, "test": test_families},
            "target_scope": "Verified authentic RTL source-top baselines. Comparisons rank distinct module tops within one source family; they are not same-spec architecture alternatives or search proposals.",
        },
        "encoder": {
            "checkpoint": str(ENCODER_CHECKPOINT.relative_to(ROOT)),
            "checkpoint_sha256": sha(ENCODER_CHECKPOINT),
            "frozen": True,
            "parameters": config.__dict__,
        },
        "device": {
            "requested": "mps",
            "actual_training_device": str(device),
            "mps_built": torch.backends.mps.is_built(),
            "mps_available": torch.backends.mps.is_available(),
            "dtype": "float32",
            "python_torch_version": torch.__version__,
            "graph_embedding_runtime_seconds": {"mps": mps_embedding_seconds,
                                                 "cpu": cpu_embedding_seconds,
                                                 "cpu_over_mps_speedup": cpu_embedding_seconds / max(mps_embedding_seconds, 1e-12),
                                                 "maximum_embedding_absolute_error": maximum_embedding_abs_error},
            "rank_head_fit_runtime_seconds": cpu_mps_fit_times,
        },
        "model": {
            "type": "linear pairwise-ranking head on frozen Graph Transformer embeddings",
            "trainable_parameters_per_target": int(embedding.shape[1] + 1),
            "targets": target_results,
        },
        "training": {
            "seed": SEED,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "maximum_epochs": MAX_EPOCHS,
            "early_stopping_patience": PATIENCE,
            "training_comparisons_are_within_family_only": True,
            "validation_family": validation_families,
            "test_family_accessed_after_validation": True,
            "checkpoint": str(checkpoint_path.relative_to(ROOT)),
            "checkpoint_sha256": sha(checkpoint_path),
            "history": str(history_path.relative_to(ROOT)),
            "history_sha256": sha(history_path),
        },
        "limitations": [
            "Rows are measured source-top baselines, not correctness-preserving architectural alternatives for one shared functional specification.",
            "The source-to-mapped sequential checks are bounded to two cycles after async2sync and do not prove arbitrary asynchronous reset pulses, unbounded protocols, or ISA behavior.",
            "The timing labels are pre-layout single-clock Nangate45 wireload estimates; power, routed parasitics, and silicon measurements are absent.",
            "AES is one held-out test family with five sequential tops; pairwise conclusions are low-sample and descriptive.",
            "The source graph has only 34 sequentially timed rows across four RTL families, so this is a pilot, not an architecture-search success claim.",
            "The node-count proxy is a structural baseline. No uniform/evolutionary/GNN/Transformer proposal-budget search comparison is performed here.",
        ],
        "reproduction_command": "python3 runs/monolith-architecture-intelligence-v1/training/train_real_source_ppa_ranker_mps.py",
    }
    write_immutable(output_dir / "summary.json", summary)
    return summary


def main() -> int:
    summary = run()
    print(json.dumps(summary, sort_keys=True, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
