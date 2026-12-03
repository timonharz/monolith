"""Audit and evaluate a frozen-encoder performance probe on real source labels.

This is a small family-held-out representation probe, not an RTL optimizer or
an estimate of post-route/silicon PPA. The only targets are exact-top mapped
Nangate45 source-baseline receipts admitted into the source-architecture graph
corpus. A constant mean and randomly initialized Transformer embeddings are
reported as controls.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from graph_transformer import GraphTransformerConfig, HierarchicalGraphTransformer  # noqa: E402
from train_graph_transformer import _collate, _encode_record  # noqa: E402


TARGETS = {
    "log_area": {"metric": "cell_area_library_units", "unit": "Nangate45 library area units"},
    "log_cell_count": {"metric": "cell_count", "unit": "mapped cells"},
    "log_combinational_delay": {"metric": "critical_path_ns", "unit": "ns"},
}
LAMBDA_GRID = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def audit_records(corpus_path: Path, manifest_path: Path, measurement_path: Path) -> tuple[list[dict], dict]:
    manifest = json.loads(manifest_path.read_text())
    if sha(corpus_path) != manifest.get("corpus_sha256"):
        raise ValueError("Source-architecture graph corpus does not match its manifest")
    measurement_digest = sha(measurement_path)
    source_entries = {entry["path"]: entry["sha256"] for entry in manifest.get("source_artifacts", [])}
    relative_measurement_path = str(measurement_path.relative_to(Path.cwd()))
    if source_entries.get(relative_measurement_path) != measurement_digest:
        raise ValueError("Measurement JSONL is not the exact artifact recorded in the corpus manifest")

    measurement_rows = load_jsonl(measurement_path)
    measurements = {row["measurement_id"]: row for row in measurement_rows}
    if len(measurements) != len(measurement_rows):
        raise ValueError("Duplicate source-baseline measurement IDs")

    records = load_jsonl(corpus_path)
    family_splits = defaultdict(set)
    for row in records:
        family_splits[row["provenance"]["family"]].add(row["split"])
        if row.get("schema_version") != "monolith-universal-hw-graph-v1":
            raise ValueError(f"Unsupported source graph schema for {row.get('record_id')}")
        if row.get("admission", {}).get("authentic_source") is not True:
            raise ValueError(f"Non-authentic or unadmitted graph reached the probe: {row.get('record_id')}")
    if any(len(sides) != 1 for sides in family_splits.values()):
        raise ValueError("Source-family split leakage detected")

    labeled = []
    for row in records:
        labels = row.get("measurement_labels") or {}
        if not labels:
            continue
        if row.get("measurement_scope") != "source_top_baseline":
            raise ValueError("A measurement label is attached outside exact source-top scope")
        if row["provenance"].get("quality_tier") == "source_structure_no_eda_label":
            raise ValueError("Source-only graph unexpectedly carries a PPA label")
        for target, label in labels.items():
            if target not in TARGETS:
                raise ValueError(f"Unexpected target {target!r}")
            if label.get("measurement_record_sha256") != measurement_digest:
                raise ValueError("Label was joined from a different measurement-record file")
            measurement = measurements.get(label.get("measurement_id"))
            if measurement is None or measurement.get("status") != "complete" or measurement.get("synthesis_status") != "complete":
                raise ValueError("A label lacks a complete source-baseline synthesis receipt")
            metric_name = TARGETS[target]["metric"]
            metric = measurement.get("metrics", {}).get(metric_name)
            if metric is None:
                raise ValueError(f"Label has no matching {metric_name} metric in its measurement record")
            if not math.isclose(float(metric["value"]), float(label["value"]), rel_tol=0.0, abs_tol=0.0):
                raise ValueError("Graph label does not exactly match its source measurement value")
            if metric.get("source_report_sha256") != label.get("receipt_sha256"):
                raise ValueError("Graph label receipt hash differs from the source measurement record")
            if measurement.get("source", {}).get("design_id") != row["provenance"].get("design_id"):
                raise ValueError("Graph label measurement design ID does not match this source graph")
            if measurement.get("source", {}).get("source_family") != row["provenance"].get("family"):
                raise ValueError("Graph label family differs from its source measurement")
            if label.get("context", {}).get("library_sha256") != measurement.get("technology_and_constraints", {}).get("library_sha256"):
                raise ValueError("Graph label was measured under an unrepresented library context")
            if not isinstance(label.get("value"), (int, float)) or isinstance(label.get("value"), bool) or label["value"] <= 0:
                raise ValueError(f"Target {target} must be a positive measured quantity")
        labeled.append(row)

    expected_counts = manifest.get("measurement_label_count_by_target", {})
    actual_counts = Counter(target for row in labeled for target in (row.get("measurement_labels") or {}))
    if dict(actual_counts) != expected_counts:
        raise ValueError(f"Corpus label counts {dict(actual_counts)} differ from manifest {expected_counts}")
    if not labeled:
        raise ValueError("No measured source-top labels found")
    return labeled, {
        "measurement_record_sha256": measurement_digest,
        "measurement_ids": len(measurements),
        "labeled_graphs": len(labeled),
        "labels_by_target": dict(actual_counts),
        "labeled_graphs_by_split": dict(Counter(row["split"] for row in labeled)),
        "labeled_families_by_split": {
            split: sorted({row["provenance"]["family"] for row in labeled if row["split"] == split})
            for split in ("train", "validation", "test")
        },
        "source_family_splits": {key: sorted(value) for key, value in family_splits.items()},
    }


def graph_embeddings(records: list[dict], metadata: dict, config: GraphTransformerConfig,
                     checkpoint_path: Path, device: torch.device, seed: int) -> tuple[dict[str, np.ndarray], str]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = HierarchicalGraphTransformer(config)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    embeddings = {}
    with torch.no_grad():
        for record in records:
            encoded = _encode_record(record, metadata)
            tensors = _collate([encoded], metadata)
            model_input = {key: value.to(device) for key, value in tensors.items()
                           if key not in {"target_kind", "target_features", "mask_targets", "target_feature_mask"}}
            vector = model(model_input)["graph_embedding"][0].detach().cpu().numpy().astype(np.float64)
            if vector.ndim != 1 or not np.isfinite(vector).all():
                raise ValueError("Encoder produced an invalid graph embedding")
            embeddings[record["record_id"]] = vector
    return embeddings, sha(checkpoint_path)


def encoded_target(label: dict) -> float:
    value = float(label["value"])
    if value <= 0 or not math.isfinite(value):
        raise ValueError("Log-transformed probe targets must be finite and positive")
    return math.log1p(value)


def ridge_fit(train_x: np.ndarray, train_y: np.ndarray, eval_x: np.ndarray, regularization: float) -> np.ndarray:
    """Dual ridge with train-only centering and a free intercept."""
    x_mean = train_x.mean(axis=0)
    x_std = train_x.std(axis=0)
    x_std[x_std < 1e-8] = 1.0
    x_train = (train_x - x_mean) / x_std
    x_eval = (eval_x - x_mean) / x_std
    scale = math.sqrt(max(train_x.shape[1], 1))
    x_train = x_train / scale
    x_eval = x_eval / scale
    y_mean = float(train_y.mean())
    y_train = train_y - y_mean
    kernel = x_train @ x_train.T
    alpha = np.linalg.solve(kernel + regularization * np.eye(len(train_y)), y_train)
    return y_mean + x_eval @ x_train.T @ alpha


def metrics(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> dict:
    true = np.expm1(y_true_log)
    predicted = np.expm1(y_pred_log)
    error = predicted - true
    return {
        "count": int(len(true)),
        "log_rmse": float(np.sqrt(np.mean((y_pred_log - y_true_log) ** 2))),
        "log_mae": float(np.mean(np.abs(y_pred_log - y_true_log))),
        "raw_rmse": float(np.sqrt(np.mean(error ** 2))),
        "raw_mae": float(np.mean(np.abs(error))),
        "raw_relative_mae_fraction": float(np.mean(np.abs(error) / np.maximum(np.abs(true), 1e-12))),
        "r2_raw": None if len(true) < 2 or np.var(true) == 0 else float(1.0 - np.sum(error ** 2) / np.sum((true - np.mean(true)) ** 2)),
    }


def evaluate_representation(name: str, feature_map: dict[str, np.ndarray], records: list[dict]) -> dict:
    output = {"representation": name, "targets": {}}
    for target, specification in TARGETS.items():
        target_records = [row for row in records if target in (row.get("measurement_labels") or {})]
        split_records = {split: [row for row in target_records if row["split"] == split]
                         for split in ("train", "validation", "test")}
        train_rows, val_rows, test_rows = (split_records[key] for key in ("train", "validation", "test"))
        if not train_rows or not val_rows or not test_rows:
            output["targets"][target] = {"status": "insufficient_family_split", "counts_by_split": {k: len(v) for k, v in split_records.items()}}
            continue
        train_y = np.asarray([encoded_target(row["measurement_labels"][target]) for row in train_rows], dtype=np.float64)
        val_y = np.asarray([encoded_target(row["measurement_labels"][target]) for row in val_rows], dtype=np.float64)
        test_y = np.asarray([encoded_target(row["measurement_labels"][target]) for row in test_rows], dtype=np.float64)
        train_x = np.stack([feature_map[row["record_id"]] for row in train_rows])
        val_x = np.stack([feature_map[row["record_id"]] for row in val_rows])
        test_x = np.stack([feature_map[row["record_id"]] for row in test_rows])
        candidate_rows = []
        for regularization in LAMBDA_GRID:
            val_prediction = ridge_fit(train_x, train_y, val_x, regularization)
            candidate_rows.append({"regularization": regularization,
                                   "validation_log_mse": float(np.mean((val_prediction - val_y) ** 2))})
        selected = min(candidate_rows, key=lambda row: (row["validation_log_mse"], row["regularization"]))
        test_prediction = ridge_fit(train_x, train_y, test_x, selected["regularization"])
        mean_prediction = np.full_like(test_y, float(train_y.mean()))
        val_mean_prediction = np.full_like(val_y, float(train_y.mean()))
        output["targets"][target] = {
            "status": "evaluated",
            "metric": specification["metric"],
            "unit": specification["unit"],
            "transform": "natural_log1p of the exact positive measured value",
            "counts_by_split": {key: len(value) for key, value in split_records.items()},
            "selected_regularization": selected["regularization"],
            "selected_by": "validation log-MSE on the fixed held-out SERV family; test family not consulted",
            "regularization_validation_grid": candidate_rows,
            "validation": {"probe": metrics(val_y, ridge_fit(train_x, train_y, val_x, selected["regularization"])),
                           "training_mean_baseline": metrics(val_y, val_mean_prediction)},
            "test": {"probe": metrics(test_y, test_prediction),
                     "training_mean_baseline": metrics(test_y, mean_prediction)},
            "test_predictions": [
                {"design_id": row["provenance"]["design_id"], "family": row["provenance"]["family"],
                 "true_value": float(row["measurement_labels"][target]["value"]),
                 "predicted_value": float(np.expm1(pred)),
                 "measurement_id": row["measurement_labels"][target]["measurement_id"]}
                for row, pred in zip(test_rows, test_prediction)
            ],
        }
    return output


def run(corpus_path: Path, manifest_path: Path, measurement_path: Path, checkpoint_path: Path,
        initial_path: Path, output_dir: Path, device_name: str = "cpu", seed: int = 1701) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    if device_name == "auto":
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(device_name)
    started = time.monotonic()
    records, audit = audit_records(corpus_path, manifest_path, measurement_path)

    trained = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    initial = torch.load(initial_path, map_location="cpu", weights_only=False)
    corpus_digest = sha(corpus_path)
    if trained.get("identity", {}).get("corpus_sha256") != corpus_digest:
        raise ValueError("The Stage-A checkpoint was trained on a different source graph corpus")
    config_data = trained.get("model_config")
    if config_data != initial.get("model_config"):
        raise ValueError("Trained and random-control checkpoint model configurations differ")
    config = GraphTransformerConfig(**config_data)
    metadata = trained.get("metadata")
    if not metadata or initial.get("vocabulary") != metadata:
        raise ValueError("Random-control and trained encoder vocabularies differ")

    trained_features, trained_digest = graph_embeddings(records, metadata, config, checkpoint_path, device, seed)
    random_features, initial_digest = graph_embeddings(records, metadata, config, initial_path, device, seed)
    representations = [
        evaluate_representation("frozen_stage_a_transformer", trained_features, records),
        evaluate_representation("randomly_initialized_transformer_control", random_features, records),
    ]
    report = {
        "schema_version": "monolith-v1-source-performance-linear-probe-v1",
        "status": "complete",
        "experiment": "Stage-B exploratory linear probes on frozen Stage-A graph embeddings",
        "corpus": str(corpus_path),
        "corpus_sha256": corpus_digest,
        "corpus_manifest": str(manifest_path),
        "measurement_records": str(measurement_path),
        "measurement_records_sha256": audit["measurement_record_sha256"],
        "stage_a_checkpoint": str(checkpoint_path),
        "stage_a_checkpoint_sha256": trained_digest,
        "random_control_checkpoint": str(initial_path),
        "random_control_checkpoint_sha256": initial_digest,
        "encoder_sha256": trained_digest,
        "model_config": config.to_dict(),
        "encoder_parameters_frozen": True,
        "performance_head_updated": False,
        "probe": "dual ridge regression over frozen 512-dimensional graph embeddings; train-only feature scaling and label centering; validation selects regularization; test untouched",
        "regularization_grid": list(LAMBDA_GRID),
        "device": str(device),
        "seed": seed,
        "data_audit": audit,
        "representations": representations,
        "elapsed_seconds": time.monotonic() - started,
        "limitations": [
            "Only exact source-top mapped synthesis estimates from one Yosys/ABC flow and Nangate45 library are labeled.",
            "Area and cell-count targets are 19 train, 15 validation and 7 test designs, but these correspond to only two training families, one validation family and one test family.",
            "Combinational delay has only four training labels, one validation label and two test labels; its regression is too small for a reliable predictive claim.",
            "The Stage-A encoder was trained for masked graph reconstruction on a corpus with the same graph records; it was not trained on PPA labels.",
            "The test split contains AES and Alex Forencich DSP families; only AES has measured source-top labels in this campaign.",
            "A frozen linear probe is a representation diagnostic, not a calibrated performance predictor or architecture-search result.",
            "No physical design, routing parasitics, power, workload latency, or functional equivalence claim follows from these labels.",
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "summary.json", report)
    return report


def main() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    v1 = repo_root / "runs/monolith-architecture-intelligence-v1"
    training = v1 / "training/source-architecture-conditioned-pilot"
    parser_defaults = {
        "corpus": v1 / "dataset/source-architecture/graphs.jsonl",
        "manifest": v1 / "dataset/source-architecture/manifest.json",
        "measurements": v1 / "measurements/source-baselines/records.jsonl",
        "checkpoint": training / "checkpoint.pt",
        "initial": training / "initial.pt",
        "output": v1 / "training/stage-b-source-baseline-pilot",
    }
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in parser_defaults.items():
        parser.add_argument(f"--{name}", type=Path, default=default)
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps", "auto"))
    parser.add_argument("--seed", type=int, default=1701)
    args = parser.parse_args()
    result = run(args.corpus, args.manifest, args.measurements, args.checkpoint,
                 args.initial, args.output, args.device, args.seed)
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
