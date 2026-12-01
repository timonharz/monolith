"""Reproducible local training, checkpointing and learned graph generation."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import random
import resource
import sys
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .graph import ATTR_VALUES, NODE_TYPES, SCHEMA_VERSION, Architecture, GraphIndex, port_schema
from .evaluator import EVALUATOR_VERSION
from .model import GraphVAE, ModelConfig
from .tensors import (ATTR_NAMES, TARGET_NAMES, Normalizer, RecordDataset,
                      condition_features, record_arrays, tensorize_graphs)
from .workload import ResourceBudget, Workload

CHECKPOINT_VERSION = 1
_MODEL_CACHE: dict[tuple[str, int, str], tuple[GraphVAE, dict]] = {}


def resolve_device(device: str = "auto") -> torch.device:
    if device not in ("auto", "cpu", "mps"):
        raise ValueError("device must be auto, mps, or cpu")
    available = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    if device == "mps" and not available:
        raise RuntimeError("MPS was explicitly requested but is unavailable. Use an Apple-silicon Python/PyTorch build on macOS, or request --device cpu.")
    return torch.device("mps" if available and device != "cpu" else "cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    # Tiny padded graphs are faster with a modest CPU thread pool. The override
    # is recorded by doctor/training and does not affect graph semantics.
    torch.set_num_threads(max(1, int(os.environ.get("MONOLITH_TORCH_THREADS", "4"))))


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def _to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def reconstruction_losses(output: dict, batch: dict, beta: float = 0.05) -> dict[str, torch.Tensor]:
    mask = batch["mask"].bool()
    n = mask.shape[1]
    active_edges = mask.unsqueeze(1) & mask.unsqueeze(2) & torch.ones((n, n), device=mask.device, dtype=torch.bool).triu(1)
    present = active_edges & (batch["adjacency"] > 0)
    size_loss = F.cross_entropy(output["size_logits"], batch["size"] - 3)
    type_loss = F.cross_entropy(output["type_logits"][mask], batch["types"][mask])
    attr_loss = torch.stack([F.cross_entropy(output["attr_logits"][name][mask], batch["attrs"][..., col][mask])
                             for col, name in enumerate(ATTR_NAMES)]).mean()
    edge_loss = F.binary_cross_entropy_with_logits(output["edge_logits"][active_edges], batch["adjacency"][active_edges])
    bandwidth_loss = (F.cross_entropy(output["edge_bandwidth_logits"][present], batch["edge_bandwidth"][present])
                      if present.any() else output["edge_logits"].sum() * 0)
    edge_kind_loss = (F.cross_entropy(output["edge_kind_logits"][present], batch["edge_kind"][present])
                     if present.any() else output["edge_logits"].sum() * 0)
    kl = -0.5 * (1 + output["logvar"] - output["mu"].square() - output["logvar"].exp()).mean()
    prediction = F.smooth_l1_loss(output["prediction"], batch["target"])
    loss = size_loss + type_loss + attr_loss + edge_loss + 0.25 * (bandwidth_loss + edge_kind_loss) + beta * kl + prediction
    return dict(loss=loss, size=size_loss, node=type_loss, attribute=attr_loss, edge=edge_loss,
                edge_bandwidth=bandwidth_loss, edge_kind=edge_kind_loss, kl=kl, prediction=prediction)


def _record_digest(records: list[dict]) -> str:
    # Sort makes split integrity insensitive to JSONL row ordering.
    payloads = sorted(json.dumps(record, sort_keys=True, separators=(",", ":")) for record in records)
    return hashlib.sha256("\n".join(payloads).encode()).hexdigest()


def _usable_record(record: dict) -> bool:
    evaluation = record.get("evaluation", {})
    return bool(evaluation.get("valid") and evaluation.get("executable") and
                all(isinstance(evaluation.get(key), (int, float)) and math.isfinite(evaluation[key]) and evaluation[key] >= 0
                    for key in TARGET_NAMES))


def _load_dataset(run_dir: Path) -> tuple[dict[str, list[dict]], int]:
    path = run_dir / "data" / "dataset.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Dataset missing: {path}. Run generate-data first.")
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    declared_versions = {record.get("evaluator_version") for record in records
                         if record.get("evaluator_version") is not None}
    if declared_versions:
        if declared_versions != {EVALUATOR_VERSION}:
            raise ValueError(f"Dataset evaluator version {sorted(declared_versions)!r} differs from "
                             f"{EVALUATOR_VERSION}; regenerate or explicitly re-evaluate its labels before training")
        if any(record.get("evaluator_version") != EVALUATOR_VERSION for record in records):
            raise ValueError("Dataset mixes versioned and unversioned evaluator targets")
    # Entirely unversioned legacy/user fixtures remain loadable, but the trainer
    # records their label provenance as unknown rather than stamping the current
    # evaluator version onto labels that were never verified against it.
    splits = {split: [record for record in records if record.get("split") == split and _usable_record(record)]
              for split in ("train", "val", "test")}
    # Accept the verbose spelling used by external dataset backends.
    splits["val"] += [record for record in records if record.get("split") == "validation" and _usable_record(record)]
    if not splits["train"]:
        raise ValueError("Dataset contains no executable training examples with finite evaluator targets")
    indices = {split: GraphIndex(attributed=False) for split in splits}
    for split, rows in splits.items():
        for row in rows:
            graph = Architecture.from_dict(row["architecture"])
            for other, index in indices.items():
                if other != split and index.contains(graph):
                    raise ValueError(f"Typed topology leaks across {other}/{split} splits; parameter variants must stay together")
            indices[split].add(graph)
    return splits, len(records)


@torch.no_grad()
def _prediction_metrics(model: GraphVAE, dataset: RecordDataset | None, device: torch.device,
                        normalizer: Normalizer, batch_size: int) -> dict:
    if dataset is None or not len(dataset):
        return {"count": 0, "metrics": None}
    model.eval()
    actual, predicted = [], []
    for batch in torch.utils.data.DataLoader(dataset, batch_size=batch_size):
        batch = _to_device(batch, device)
        predicted.append(model.predict(batch, batch["condition"]).cpu().numpy())
        actual.append(batch["target"].cpu().numpy())
    prediction = normalizer.inverse(np.concatenate(predicted))
    truth = normalizer.inverse(np.concatenate(actual))
    result = {}
    for col, key in enumerate(TARGET_NAMES):
        error = prediction[:, col] - truth[:, col]
        denominator = np.square(truth[:, col] - truth[:, col].mean()).sum()
        result[key] = {"mae": float(np.abs(error).mean()), "rmse": float(np.sqrt(np.square(error).mean())),
                       "mape": float((np.abs(error) / np.maximum(truth[:, col], 1e-8)).mean()),
                       "r2": float(1 - np.square(error).sum() / denominator) if denominator > 1e-10 else None}
    return {"count": len(truth), "metrics": result}


def _rng_state(loader_generator: torch.Generator) -> dict:
    result = {"python": random.getstate(), "numpy": np.random.get_state(),
              "torch": torch.get_rng_state(), "loader": loader_generator.get_state()}
    if torch.backends.mps.is_available():
        result["mps"] = torch.mps.get_rng_state()
    return result


def _restore_rng(state: dict, loader_generator: torch.Generator) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    loader_generator.set_state(state["loader"].cpu())
    if "mps" in state and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state["mps"].cpu())


def _atomic_save(checkpoint: dict, path: Path) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def _plot_history(history: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.plot([row["epoch"] for row in history], [row["train"]["loss"] for row in history], label="training")
    valid = [row for row in history if row["validation"] is not None]
    if valid:
        axis.plot([row["epoch"] for row in valid], [row["validation"]["loss"] for row in valid], label="validation")
    axis.set(xlabel="Epoch", ylabel="VAE + prediction loss", title="Monolith v0 learning curve")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def train_model(run_dir: str | Path, epochs: int = 20, device: str = "auto", seed: int = 42,
                batch_size: int = 32, resume: bool = False, max_nodes: int = 24,
                hidden: int = 128, latent: int = 64, learning_rate: float = 1e-3,
                kl_warmup_epochs: int = 10, *, initialization_seed: int | None = None,
                shuffle_seed: int | None = None, sampling_seed: int | None = None) -> dict:
    """Train to a total epoch count. Resume preserves train-fitted normalizers.

    Optional v0.1 seeds separate initialization, shuffle order and stochastic
    training draws. Omitting all three preserves the original v0 RNG sequence.
    Resume restores the saved RNG states and seed assignments without reseeding.
    """
    if epochs < 1 or batch_size < 1 or learning_rate <= 0 or kl_warmup_epochs < 1:
        raise ValueError("epochs, batch_size, learning_rate and KL warmup must be positive")
    chosen_device = resolve_device(device)
    requested_seeds = {"initialization_seed": initialization_seed,
                       "shuffle_seed": shuffle_seed, "sampling_seed": sampling_seed}
    if any(value is not None and (not isinstance(value, int) or isinstance(value, bool) or value < 0)
           for value in requested_seeds.values()):
        raise ValueError("Independent training seeds must be nonnegative integers")
    independent_streams = any(value is not None for value in requested_seeds.values())
    seed_map = {key: seed if value is None else value for key, value in requested_seeds.items()}
    seed_map["independent_streams"] = independent_streams
    seed_everything(seed)
    run_dir = Path(run_dir)
    checkpoint_path = run_dir / "checkpoints" / "latest.pt"
    report_dir = run_dir / "training"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    splits, total_records = _load_dataset(run_dir)
    dataset_evaluator_version = splits["train"][0].get("evaluator_version")
    heldout_digest = _record_digest(splits["val"] + splits["test"])
    loader_generator = torch.Generator().manual_seed(seed_map["shuffle_seed"])
    started = time.monotonic()
    base_elapsed = 0.0
    history, start_epoch = [], 0
    train_conditions, train_targets = record_arrays(splits["train"])
    if resume:
        model, checkpoint = load_model(checkpoint_path, str(chosen_device))
        base_elapsed = float(checkpoint.get("elapsed_training_seconds", 0.0))
        checkpoint_label_version = checkpoint.get("dataset_evaluator_version", checkpoint.get("evaluator_version"))
        if dataset_evaluator_version is not None and checkpoint_label_version != dataset_evaluator_version:
            raise ValueError("Checkpoint evaluator target version differs from the dataset; "
                             "start a new training run after evaluator corrections")
        if checkpoint["heldout_digest"] != heldout_digest:
            raise ValueError("Held-out records changed since checkpoint. Resume would compromise a fixed evaluation set.")
        condition_normalizer = Normalizer.from_dict(checkpoint["normalizers"]["condition"])
        target_normalizer = Normalizer.from_dict(checkpoint["normalizers"]["target"])
        start_epoch = checkpoint["epoch"]
        history = checkpoint["history"]
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        learning_rate = float(optimizer.param_groups[0]["lr"])
        kl_warmup_epochs = int(checkpoint["training"]["kl_warmup_epochs"])
        seed = int(checkpoint["seed"])
        saved_seed_map = checkpoint.get("seed_map", {
            "initialization_seed": seed, "shuffle_seed": seed, "sampling_seed": seed,
            "independent_streams": False})
        if any(value is not None and value != saved_seed_map[key] for key, value in requested_seeds.items()):
            raise ValueError("Independent seed request differs from the checkpoint; resume preserves saved seed streams")
        seed_map = saved_seed_map
        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    # Noncapturable AdamW keeps its scalar step counter on CPU.
                    state[key] = value.cpu() if key == "step" else value.to(chosen_device)
        _restore_rng(checkpoint["rng_state"], loader_generator)
    else:
        condition_normalizer = Normalizer.fit(train_conditions)
        target_normalizer = Normalizer.fit(train_targets, log=True)
        config = ModelConfig(max_nodes=max_nodes, hidden=hidden, latent=latent, layers=3,
                             condition_dim=train_conditions.shape[1])
        if independent_streams:
            seed_everything(seed_map["initialization_seed"])
        model = GraphVAE(config, NODE_TYPES, ATTR_VALUES).to(chosen_device, dtype=torch.float32)
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
        if independent_streams:
            seed_everything(seed_map["sampling_seed"])
    if epochs <= start_epoch:
        raise ValueError(f"Checkpoint is already at epoch {start_epoch}; --epochs is the total target and must be larger to resume")
    initial_weights = {name: parameter.detach().cpu().clone() for name, parameter in model.named_parameters()}
    datasets = {split: RecordDataset(records, model.config.max_nodes, condition_normalizer, target_normalizer) if records else None
                for split, records in splits.items()}
    loader = torch.utils.data.DataLoader(datasets["train"], batch_size=batch_size, shuffle=True,
                                         generator=loader_generator, num_workers=0)
    validation_loader = (torch.utils.data.DataLoader(datasets["val"], batch_size=batch_size)
                         if datasets["val"] is not None else None)
    updates = 0
    best_val = min((row["validation"]["loss"] for row in history if row["validation"] is not None), default=float("inf"))
    for epoch in range(start_epoch, epochs):
        beta = 0.05 * min(1.0, (epoch + 1) / kl_warmup_epochs)
        model.train()
        sums: dict[str, float] = {}
        seen = 0
        for batch in loader:
            batch = _to_device(batch, chosen_device)
            optimizer.zero_grad(set_to_none=True)
            losses = reconstruction_losses(model(batch, batch["condition"]), batch, beta)
            if not torch.isfinite(losses["loss"]):
                raise RuntimeError(f"Nonfinite loss at epoch {epoch + 1}; training stopped without substituting a generator")
            losses["loss"].backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(gradient_norm):
                raise RuntimeError(f"Nonfinite gradients at epoch {epoch + 1}")
            optimizer.step()
            updates += 1
            size = len(batch["size"])
            seen += size
            for key, value in losses.items():
                sums[key] = sums.get(key, 0.0) + float(value.detach().cpu()) * size
        training_loss = {key: value / seen for key, value in sums.items()}
        validation_loss = None
        model.eval()
        if validation_loader is not None:
            sums, seen = {}, 0
            with torch.no_grad():
                for batch in validation_loader:
                    batch = _to_device(batch, chosen_device)
                    losses = reconstruction_losses(model(batch, batch["condition"]), batch, beta)
                    size = len(batch["size"])
                    seen += size
                    for key, value in losses.items():
                        sums[key] = sums.get(key, 0.0) + float(value.cpu()) * size
            validation_loss = {key: value / seen for key, value in sums.items()}
        history.append({"epoch": epoch + 1, "kl_beta": beta, "train": training_loss, "validation": validation_loss})
        checkpoint = {
            "checkpoint_version": CHECKPOINT_VERSION, "model_identifier": "monolith-v0",
            "model_config": model.config.to_dict(), "state_dict": model.state_dict(),
            "optimizer_state": optimizer.state_dict(), "epoch": epoch + 1, "history": history,
            "schema": {"version": SCHEMA_VERSION, "ports": port_schema(), "directed": True, "acyclic": True, "max_nodes": model.config.max_nodes,
                       "node_types": list(NODE_TYPES), "attribute_order": list(ATTR_NAMES),
                       "attribute_values": {key: list(value) for key, value in ATTR_VALUES.items()},
                       "edge_kinds": ["data", "control"], "ordering": "typed canonical topological order"},
            "vocabularies": {"node_types": list(NODE_TYPES), "attributes": {key: list(value) for key, value in ATTR_VALUES.items()}},
            "normalizers": {"condition": condition_normalizer.to_dict(), "target": target_normalizer.to_dict()},
            "target_names": list(TARGET_NAMES), "seed": seed, "seed_map": seed_map,
            "rng_state": _rng_state(loader_generator),
            "evaluator_version": dataset_evaluator_version,
            "dataset_evaluator_version": dataset_evaluator_version,
            "evaluator_implementation_version": EVALUATOR_VERSION,
            "heldout_digest": heldout_digest, "training_digest": _record_digest(splits["train"]),
            "dataset_records": total_records, "split_counts": {key: len(value) for key, value in splits.items()},
            "parameter_count": parameter_count(model), "dtype": "float32", "device": str(chosen_device),
            "training": {"batch_size": batch_size, "learning_rate": learning_rate, "kl_warmup_epochs": kl_warmup_epochs,
                         "gradient_clip": 1.0, "optimizer": "AdamW", "torch_threads": torch.get_num_threads()},
            "elapsed_training_seconds": base_elapsed + time.monotonic() - started,
        }
        _atomic_save(checkpoint, checkpoint_path)
        if validation_loss is not None and validation_loss["loss"] < best_val:
            best_val = validation_loss["loss"]
            _atomic_save(checkpoint, checkpoint_path.parent / "best.pt")
        (report_dir / "history.json").write_text(json.dumps(history, indent=2, allow_nan=False) + "\n")
    weight_delta = math.sqrt(sum(float((parameter.detach().cpu() - initial_weights[name]).double().square().sum())
                                 for name, parameter in model.named_parameters()))
    prediction_metrics = {split: _prediction_metrics(model, datasets[split], chosen_device, target_normalizer, batch_size)
                          for split in ("val", "test")}
    (report_dir / "prediction_metrics.json").write_text(json.dumps(prediction_metrics, indent=2, allow_nan=False) + "\n")
    _plot_history(history, report_dir / "learning_curve.png")
    max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_bytes = int(max_rss if sys.platform == "darwin" else max_rss * 1024)
    invocation_elapsed = time.monotonic() - started
    # Persist the final measured active duration as well as every epoch's
    # partial duration. A subsequent resume includes completed reporting work
    # from this invocation without counting wall time while the run is paused.
    checkpoint["elapsed_training_seconds"] = base_elapsed + invocation_elapsed
    _atomic_save(checkpoint, checkpoint_path)
    summary = {"model_identifier": "monolith-v0", "checkpoint": str(checkpoint_path.resolve()),
               "parameter_count": parameter_count(model), "epochs": epochs, "start_epoch": start_epoch,
               "gradient_updates": updates, "weights_changed": weight_delta > 0, "weight_delta_l2": weight_delta,
               "device": str(chosen_device), "dtype": "float32", "batch_size": batch_size,
               "seed": seed, "seed_map": seed_map,
               "evaluator_version": dataset_evaluator_version,
               "dataset_evaluator_version": dataset_evaluator_version,
               "evaluator_implementation_version": EVALUATOR_VERSION,
               "split_counts": {key: len(value) for key, value in splits.items()},
               "excluded_records": total_records - sum(len(value) for value in splits.values()),
               "normalizers": {"fit_split": "train", "fit_count": condition_normalizer.fit_count,
                               "preserved_on_resume": resume}, "prediction_metrics": prediction_metrics,
               "final_train_loss": history[-1]["train"]["loss"], "elapsed_seconds": invocation_elapsed,
               "training_total_seconds": base_elapsed + invocation_elapsed,
               "memory": {"target_gb": [10, 12], "target_is_measurement": False,
                          "process_lifetime_peak_rss_bytes": rss_bytes,
                          "rss_scope": "whole Python process lifetime; not isolated model or GPU peak"},
               "limitations": ["Analytical evaluator targets are uncalibrated estimates.",
                                "Prediction accuracy is measured only on the available held-out records."]}
    if chosen_device.type == "mps":
        summary["memory"]["mps_current_allocated_bytes"] = torch.mps.current_allocated_memory()
        summary["memory"]["mps_current_is_peak"] = False
    (report_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    _MODEL_CACHE.clear()
    return summary


def load_model(checkpoint: str | Path, device: str = "auto") -> tuple[GraphVAE, dict]:
    """Load a locally trusted Monolith checkpoint. Errors never trigger fallback."""
    path = Path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(f"Model checkpoint missing: {path}. Run train before model generation.")
    chosen_device = resolve_device(device)
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved.get("checkpoint_version") != CHECKPOINT_VERSION or saved.get("model_identifier") != "monolith-v0":
        raise ValueError("Unsupported Monolith checkpoint format")
    if saved.get("schema", {}).get("version") != SCHEMA_VERSION:
        raise ValueError("Checkpoint graph schema version differs from the installed schema")
    vocab = saved["vocabularies"]
    if tuple(vocab["node_types"]) != tuple(NODE_TYPES) or any(tuple(vocab["attributes"][key]) != tuple(ATTR_VALUES[key]) for key in ATTR_NAMES):
        raise ValueError("Checkpoint graph vocabulary differs from the installed graph schema")
    model = GraphVAE(ModelConfig(**saved["model_config"]), vocab["node_types"], vocab["attributes"])
    model.load_state_dict(saved["state_dict"], strict=True)
    model.to(chosen_device, dtype=torch.float32).eval()
    return model, saved


def sample_candidates(checkpoint: str | Path, workload: Workload, budget: ResourceBudget,
                      count: int, device: str = "auto", seed: int = 42,
                      objective: str = "latency", temperature: float = 1.0,
                      *, predict: bool = True) -> list[dict]:
    """Sample learned proposals and score their actual graph with the predictor.

    Every raw proposal is returned; callers own validation, duplicate accounting,
    screening and evaluator calls. This function does not call the evaluator.
    ``predict=False`` is the v0.1 unguided/untrained control: it bypasses the
    prediction network entirely and returns ``prediction=None``. The decoder,
    conditioning and stochastic generation decisions are unchanged.
    """
    if count < 0:
        raise ValueError("count must be nonnegative")
    if count == 0:
        return []
    path = Path(checkpoint).resolve()
    chosen_device = resolve_device(device)
    if not path.is_file():
        raise FileNotFoundError(f"Model checkpoint missing: {path}. Run train before generation.")
    key = (str(path), path.stat().st_mtime_ns, str(chosen_device))
    if key not in _MODEL_CACHE:
        _MODEL_CACHE.clear()
        _MODEL_CACHE[key] = load_model(path, str(chosen_device))
    model, saved = _MODEL_CACHE[key]
    seed_everything(seed)
    condition_normalizer = Normalizer.from_dict(saved["normalizers"]["condition"])
    target_normalizer = Normalizer.from_dict(saved["normalizers"]["target"]) if predict else None
    condition = condition_normalizer.transform(np.array([condition_features(workload, budget, objective)]))
    result = []
    for begin in range(0, count, 32):
        batch_count = min(32, count - begin)
        conditions = torch.from_numpy(np.repeat(condition, batch_count, axis=0)).to(chosen_device)
        with torch.no_grad():
            graphs = model.sample_graphs(conditions, temperature=temperature, max_nodes=budget.max_nodes)
            predictions = [None] * batch_count
            if predict:
                tensors = _to_device(tensorize_graphs(graphs, model.config.max_nodes), chosen_device)
                predictions = target_normalizer.inverse(model.predict(tensors, conditions).cpu().numpy())
                if not np.isfinite(predictions).all():
                    raise RuntimeError("Learned predictor returned nonfinite scores; generation stopped without fallback")
        for graph, prediction in zip(graphs, predictions):
            graph.metadata.update(seed=seed, objective=objective, checkpoint=str(path))
            result.append({"architecture": graph, "prediction": ({name: float(value) for name, value in zip(TARGET_NAMES, prediction)}
                                                                  if prediction is not None else None),
                           "source": "learned_decoder", "repair": False})
    return result
