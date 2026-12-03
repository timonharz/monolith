#!/usr/bin/env python3
"""One-pair MPS pipeline smoke with a functional-task-group data gate.

The real-data gate is evaluated first. Fewer than ten authentic pairs, five
source families, or five independent task groups blocks a ranker experiment. It still performs
one reversible optimizer step on one verified authentic comparison to validate
the existing Graph Transformer -> multi-objective rank head -> MPS loss path.
No model checkpoint or generalization metric is produced.
"""
from __future__ import annotations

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
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
TRACK = ROOT / "runs/monolith-architecture-intelligence-v1"
DATASET = TRACK / "dataset/verified-architecture-comparisons-v8"
GRAPH_CORPUS = TRACK / "dataset/source-architecture/graphs.jsonl"
GRAPH_MANIFEST = TRACK / "dataset/source-architecture/manifest.json"
ENCODER_CHECKPOINT = TRACK / "training/source-architecture-conditioned-pilot/checkpoint.pt"
OUTPUT = TRACK / "training/ppa-ranker-mps-diagnostic-v4"
PREPARED = TRACK / "training/ppa-ranker-v8-preflight-v1"
SELECTED_PAIR = "alexforencich_dsp__picorv32__u32_mul_low_mod32"
MIN_AUTHENTIC_PAIRS = 10
MIN_AUTHENTIC_FAMILIES = 5
MIN_AUTHENTIC_TASK_GROUPS = 5
SEED = 20261201
TASK_GROUP_BY_OPERATION = {
    "unsigned 32-bit addition modulo 2^32": "u32_addition",
    "unsigned 32-bit multiplication modulo 2^32; return the low 32 product bits": "u32_multiply_low_mod32",
}
sys.path.insert(0, str(TRACK / "training"))
sys.path.insert(0, str(ROOT))

from graph_transformer import GraphTransformerConfig  # noqa: E402
from pairwise_architecture_ranker import OBJECTIVES, PairwiseArchitectureRanker  # noqa: E402
from runtime_device import resolve_training_device  # noqa: E402
from source_performance_linear_probe import graph_embeddings, sha  # noqa: E402


def write_json(path: Path, value: dict) -> None:
    payload = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text() != payload:
            raise FileExistsError(f"Refusing to overwrite diagnostic artifact {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(payload)
    tmp.replace(path)


def synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()


def context_features(pair: dict) -> np.ndarray:
    spec = pair["functional_contract"]["definition"]
    timing = pair["candidates"][0]["timing"]["timing_policy"]
    input_width = spec.get("data_width_bits", spec.get("input_width_bits", spec.get("operand_width_bits", 0)))
    output_width = spec.get("result_width_bits", spec.get("accumulator_width_bits", 0))
    accumulator_width = spec.get("accumulator_width_bits", 0)
    dimensions = spec.get("matrix_size", 0)
    operation_count = len(spec.get("operations", [])) or (dimensions ** 3 if dimensions else 1)
    return np.asarray([
        input_width / 64.0,
        output_width / 64.0,
        accumulator_width / 64.0,
        dimensions / 8.0,
        operation_count / 128.0,
        timing.get("input_delay_ns", 0.0) / 10.0,
        timing.get("output_delay_ns", 0.0) / 10.0,
        timing.get("output_load_ff", 0.0) / 10.0,
        timing.get("setup_uncertainty_ns", 0.0),
        timing.get("hold_uncertainty_ns", 0.0),
        timing.get("clock_slew_ns", 0.0),
        1.0 if timing.get("wire_load_model") == "5K_hvratio_1_1" else 0.0,
        1.0 if pair["technology"]["name"] == "Nangate45 typical" else 0.0,
        1.0 if pair["timing_comparison_policy"]["reference_clock_period_ns"] == 100.0 else 0.0,
    ], dtype=np.float32)


def objective_labels(pair: dict) -> np.ndarray:
    direction = {
        "mapped_area_library_units_after_buffer_repair": "min",
        "minimum_period_ns": "min",
        "mean_latency_ns": "min",
        "mean_initiation_interval_cycles": "min",
        "mean_sustained_operations_per_second": "max",
    }
    candidates = pair["candidates"]
    values = []
    for objective in OBJECTIVES:
        a = float(candidates[0]["performance"][objective])
        b = float(candidates[1]["performance"][objective])
        if math.isclose(a, b, rel_tol=0.0, abs_tol=1e-12):
            values.append(0.5)
        else:
            left_preferred = (a < b) if direction[objective] == "min" else (a > b)
            values.append(1.0 if left_preferred else 0.0)
    return np.asarray(values, dtype=np.float32)


def run() -> dict:
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite prior ranker diagnostic: {OUTPUT}")
    audit_path = DATASET / "quality-audit-depth-v2.json"
    audit = json.loads(audit_path.read_text())
    if audit.get("status") != "passed_with_quarantine":
        raise ValueError("Comparison dataset has not passed its integrity validator")
    summary = json.loads((DATASET / "summary.json").read_text())
    rows = [json.loads(line) for line in (DATASET / "comparisons.jsonl").read_text().splitlines() if line.strip()]
    authentic = [row for row in rows if row["provenance_tier"].startswith("A_") and row["label_eligible"]]
    families = sorted({family for pair in authentic for family in pair["source_family_identity"]})
    # family_split_group is a leakage boundary, not a functional task ID. In
    # v8 it is "picorv32" for one multiplier pair and "u32_addition" for
    # two add pairs. Group by the pinned operation instead and fail closed
    # when the contract vocabulary changes.
    task_groups = sorted({TASK_GROUP_BY_OPERATION[pair["functional_contract"]["definition"]["operation"]]
                          for pair in authentic})
    if task_groups != summary["authentic_functional_task_groups"]:
        raise ValueError("Functional task groups disagree with the qualified dataset summary")
    split_groups = sorted({pair["family_split_group"] for pair in authentic})
    enough_data = (len(authentic) >= MIN_AUTHENTIC_PAIRS and len(families) >= MIN_AUTHENTIC_FAMILIES
                   and len(task_groups) >= MIN_AUTHENTIC_TASK_GROUPS)
    if enough_data != bool(summary.get("training_ready")):
        raise ValueError("Dataset summary and deterministic family/pair readiness gate disagree")

    # MPS is a hard requirement here. No auto/CPU fallback is allowed.
    if not torch.backends.mps.is_built() or not torch.backends.mps.is_available():
        raise RuntimeError(
            "MPS was requested for the Monolith ranker diagnostic, but this process cannot access it. "
            "No training or CPU fallback was started. Run this command in the native project environment."
        )
    device = resolve_training_device("mps")
    if device.type != "mps":
        raise RuntimeError("MPS resolver returned a non-MPS device; refusing to continue")

    # The source data gate blocks a model experiment. A one-pair smoke checks
    # gradients and loss wiring only, using one authentic pair and no held-out
    # score. The generated N=2 tier is never loaded into the optimizer.
    smoke_pair = next((row for row in authentic if row["comparison_id"] == SELECTED_PAIR), None)
    if smoke_pair is None:
        raise ValueError("No authentic source pair is available for the requested pipeline smoke")
    if len(authentic) < 2 or len(families) < 2:
        raise ValueError("The one-pair smoke requires at least two authentic pairs to preserve one unseen family")

    graph_manifest = json.loads(GRAPH_MANIFEST.read_text())
    if sha(GRAPH_CORPUS) != graph_manifest["corpus_sha256"]:
        raise ValueError("Frozen source encoder corpus changed")
    preflight = json.loads((PREPARED / "result.json").read_text())
    if (preflight["comparison_id"] != smoke_pair["comparison_id"] or
            preflight["dataset_manifest_sha256"] != sha(DATASET / "manifest.json") or
            preflight["dataset_depth_quality_audit_sha256"] != sha(audit_path)):
        raise ValueError("Prepared graph inputs do not match the admitted v8 pair and depth audit")
    if len(smoke_pair["candidates"]) != 2 or len(preflight["candidate_graphs"]) != 2:
        raise ValueError("The prepared input must contain exactly two candidate graphs")
    graph_records = []
    for candidate, source in zip(smoke_pair["candidates"], preflight["candidate_graphs"]):
        if source["candidate_id"] != candidate["candidate_id"] or source["hierarchy"] != candidate["graph_reference"]:
            raise ValueError("Prepared graph belongs to a different candidate hierarchy")
        graph_path = ROOT / source["normalized_graph"]["path"]
        if sha(graph_path) != source["normalized_graph"]["sha256"]:
            raise ValueError("Prepared graph hash mismatch")
        graph = json.loads(graph_path.read_text())
        if (graph["record_id"] != source["record_id"] or
                graph["provenance"]["design_id"] != candidate["candidate_id"] or
                graph["provenance"]["family"] != candidate["source_family"] or
                graph.get("measurement_labels")):
            raise ValueError("Prepared graph changed identity or carries copied PPA labels")
        graph_records.append(graph)

    checkpoint = torch.load(ENCODER_CHECKPOINT, map_location="cpu", weights_only=False)
    config = GraphTransformerConfig(**checkpoint["model_config"])
    if checkpoint.get("identity", {}).get("corpus_sha256") != graph_manifest["corpus_sha256"]:
        raise ValueError("Frozen encoder checkpoint does not match the source graph corpus")

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    torch.set_num_threads(2)
    cpu_device = torch.device("cpu")
    cpu_start = time.perf_counter()
    cpu_embeddings, encoder_hash = graph_embeddings(
        graph_records, checkpoint["metadata"], config, ENCODER_CHECKPOINT, cpu_device, SEED)
    cpu_encoder_seconds = time.perf_counter() - cpu_start
    mps_start = time.perf_counter()
    mps_embeddings, mps_encoder_hash = graph_embeddings(
        graph_records, checkpoint["metadata"], config, ENCODER_CHECKPOINT, device, SEED)
    synchronize(device)
    mps_encoder_seconds = time.perf_counter() - mps_start
    if encoder_hash != mps_encoder_hash or encoder_hash != sha(ENCODER_CHECKPOINT):
        raise ValueError("The frozen Graph Transformer checkpoint changed or differed across devices")
    graph_ids = [record["record_id"] for record in graph_records]
    max_embedding_error = max(float(np.max(np.abs(cpu_embeddings[key] - mps_embeddings[key]))) for key in graph_ids)
    if max_embedding_error > 2e-3:
        raise RuntimeError(f"CPU and MPS graph embeddings disagree: max_abs_error={max_embedding_error}")

    x_cpu = np.stack([cpu_embeddings[key] for key in graph_ids]).astype(np.float32)
    x_mps = np.stack([mps_embeddings[key] for key in graph_ids]).astype(np.float32)
    context_np = context_features(smoke_pair)
    labels_np = objective_labels(smoke_pair)
    if labels_np.shape != (len(OBJECTIVES),) or not np.isfinite(labels_np).all():
        raise ValueError("The five measured objective labels are missing or invalid")
    torch.manual_seed(SEED)
    cpu_head = PairwiseArchitectureRanker(x_cpu.shape[1], context_np.shape[0], hidden_dim=64)
    initial_state = {name: tensor.detach().clone() for name, tensor in cpu_head.state_dict().items()}
    mps_head = PairwiseArchitectureRanker(x_mps.shape[1], context_np.shape[0], hidden_dim=64).to(device)
    mps_head.load_state_dict(initial_state)
    cpu_a, cpu_b = torch.from_numpy(x_cpu[:1]), torch.from_numpy(x_cpu[1:])
    mps_a = torch.from_numpy(x_mps[:1]).to(device)
    mps_b = torch.from_numpy(x_mps[1:]).to(device)
    ctx_cpu = torch.from_numpy(context_np[None, :])
    ctx_mps = torch.from_numpy(context_np[None, :]).to(device)
    labels_cpu = torch.from_numpy(labels_np[None, :])
    labels_mps = torch.from_numpy(labels_np[None, :]).to(device)

    cpu_head.eval()
    mps_head.eval()
    with torch.no_grad():
        cpu_initial = cpu_head(cpu_a, cpu_b, ctx_cpu)
        cpu_swapped = cpu_head(cpu_b, cpu_a, ctx_cpu)
        mps_initial = mps_head(mps_a, mps_b, ctx_mps)
        mps_swapped = mps_head(mps_b, mps_a, ctx_mps)
    if not torch.allclose(cpu_initial, -cpu_swapped, atol=1e-7, rtol=1e-6):
        raise RuntimeError("Pairwise model is not antisymmetric under candidate swap")
    if not torch.allclose(mps_initial, -mps_swapped, atol=2e-5, rtol=1e-5):
        raise RuntimeError("MPS pairwise model is not antisymmetric under candidate swap")
    if not torch.allclose(cpu_initial.to(device), mps_initial, atol=2e-3, rtol=2e-3):
        raise RuntimeError("CPU/MPS ranker logits disagree outside tolerance")

    # Deliberately one update on one real pair: this is a gradient-path check,
    # not enough data to estimate architecture ranking quality.
    mps_head.train()
    optimizer = torch.optim.AdamW(mps_head.parameters(), lr=1e-3, weight_decay=1e-2)
    optimizer.zero_grad(set_to_none=True)
    initial_loss = F.binary_cross_entropy_with_logits(mps_head(mps_a, mps_b, ctx_mps), labels_mps)
    if not torch.isfinite(initial_loss):
        raise RuntimeError("MPS pairwise loss is not finite")
    initial_loss.backward()
    grad_norm = float(torch.nn.utils.clip_grad_norm_(mps_head.parameters(), 1.0).detach().cpu())
    if not math.isfinite(grad_norm) or grad_norm <= 0:
        raise RuntimeError("MPS ranker produced no finite non-zero gradients")
    before = {name: tensor.detach().cpu().clone() for name, tensor in mps_head.state_dict().items()}
    optimizer.step()
    mps_head.eval()
    with torch.no_grad():
        after_logits = mps_head(mps_a, mps_b, ctx_mps)
        after_loss = F.binary_cross_entropy_with_logits(after_logits, labels_mps)
    synchronize(device)
    changed = sum(int(torch.count_nonzero(before[name] != value.detach().cpu()).item())
                  for name, value in mps_head.state_dict().items())
    if changed <= 0 or not torch.isfinite(after_loss):
        raise RuntimeError("MPS optimizer step did not update the pairwise head")

    # Exact graph encoding and one-update head benchmark. These shapes are too
    # small for claims about long-run training throughput.
    head_cpu_bench = PairwiseArchitectureRanker(x_cpu.shape[1], context_np.shape[0], hidden_dim=64)
    head_cpu_bench.load_state_dict(initial_state)
    head_mps_bench = PairwiseArchitectureRanker(x_mps.shape[1], context_np.shape[0], hidden_dim=64).to(device)
    head_mps_bench.load_state_dict(initial_state)
    batch_cpu_a = cpu_a.expand(32, -1).contiguous()
    batch_cpu_b = cpu_b.expand(32, -1).contiguous()
    batch_mps_a = mps_a.expand(32, -1).contiguous()
    batch_mps_b = mps_b.expand(32, -1).contiguous()
    batch_ctx_cpu = ctx_cpu.expand(32, -1).contiguous()
    batch_ctx_mps = ctx_mps.expand(32, -1).contiguous()
    def head_benchmark(model, a, b, ctx, target, runs=50):
        model.eval()
        with torch.no_grad():
            for _ in range(5):
                model(a, b, ctx)
            if target.type == "mps":
                torch.mps.synchronize()
            start = time.perf_counter()
            for _ in range(runs):
                model(a, b, ctx)
            if target.type == "mps":
                torch.mps.synchronize()
            return (time.perf_counter() - start) / runs
    cpu_head_seconds = head_benchmark(head_cpu_bench, batch_cpu_a, batch_cpu_b, batch_ctx_cpu, cpu_device)
    mps_head_seconds = head_benchmark(head_mps_bench, batch_mps_a, batch_mps_b, batch_ctx_mps, device)

    report = {
        "schema_version": "monolith-pairwise-architecture-ranker-mps-diagnostic-v4",
        "status": "pipeline_smoke_passed_data_insufficient_for_ranking_experiment",
        "created_on": "2026-12-01",
        "dataset": {
            "path": str(DATASET.relative_to(ROOT)),
            "manifest_sha256": sha(DATASET / "manifest.json"),
            "quality_audit_sha256": sha(audit_path),
            "authentic_pair_count": len(authentic),
            "authentic_source_family_count": len(families),
            "authentic_families": families,
            "authentic_task_group_count": len(task_groups),
            "authentic_task_groups": task_groups,
            "family_split_groups": split_groups,
            "generated_pairs_excluded_from_optimizer": sum(row["provenance_tier"].startswith("D_") for row in rows),
            "minimum_pair_gate": MIN_AUTHENTIC_PAIRS,
            "minimum_family_gate": MIN_AUTHENTIC_FAMILIES,
            "minimum_task_group_gate": MIN_AUTHENTIC_TASK_GROUPS,
            "training_gate_passed": enough_data,
        },
        "one_pair_pipeline_smoke": {
            "comparison_id": smoke_pair["comparison_id"],
            "family_group": smoke_pair["family_split_group"],
            "encoder_frozen": True,
            "optimizer_updates": 1,
            "loss": "binary cross-entropy with logits, five independent objective preference labels",
            "objectives": list(OBJECTIVES),
            "objective_labels_left_preferred": labels_np.tolist(),
            "initial_training_loss": float(initial_loss.detach().cpu()),
            "loss_after_one_update": float(after_loss.detach().cpu()),
            "gradient_norm_before_clip": grad_norm,
            "updated_head_parameter_elements": changed,
            "checkpoint_written": False,
            "interpretation": "One real-pair optimizer update validates tensor shapes, multi-objective labels, gradients and the MPS optimizer path. It is not a trained ranker result; no accuracy or generalization metric is reported.",
        },
        "device": {
            "requested": "mps",
            "selected": str(device),
            "mps_built": torch.backends.mps.is_built(),
            "mps_available": torch.backends.mps.is_available(),
            "cpu_fallback_used": False,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "machine": platform.machine(),
            "platform": platform.platform(),
            "hardware_model": "Apple M2 Pro",
        },
        "encoder": {
            "path": str(ENCODER_CHECKPOINT.relative_to(ROOT)),
            "sha256": encoder_hash,
            "configuration": config.to_dict(),
            "candidate_graph_count": len(graph_records),
            "max_cpu_vs_mps_embedding_abs_error": max_embedding_error,
        },
        "cpu_mps_microbenchmark": {
            "graph_encoder": {
                "graph_records": len(graph_records),
                "cpu_seconds": cpu_encoder_seconds,
                "mps_seconds": mps_encoder_seconds,
                "mps_speedup": cpu_encoder_seconds / mps_encoder_seconds if mps_encoder_seconds else None,
                "scope": "Two pinned authentic multiplier-adapter hierarchy graphs, frozen checkpoint load and embedding extraction; one cold invocation per device.",
            },
            "ranker_head_forward": {
                "pair_batch_size": 32,
                "iterations": 50,
                "cpu_seconds_per_forward": cpu_head_seconds,
                "mps_seconds_per_forward": mps_head_seconds,
                "mps_speedup": cpu_head_seconds / mps_head_seconds if mps_head_seconds else None,
                "scope": "Tiny pairwise head only; microbenchmark, not an estimate of full training speed.",
            },
        },
        "claim_limit": "No learned architecture ranking quality, family generalization, Pareto improvement, or search-policy improvement is claimed. The response-depth-filtered corpus has three authentic pairs across two task groups and remains below the 10-pair/5-task gate. Only one reversible MPS optimizer update is run as a pipeline smoke.",
        "reproduction_command": "./.venv/bin/python runs/monolith-architecture-intelligence-v1/training/run_pairwise_ranker_mps_diagnostic_v4.py",
    }
    write_json(OUTPUT / "result.json", report)
    print(json.dumps({
        "status": report["status"],
        "authentic_pairs": len(authentic),
        "families": families,
        "mps": report["device"],
        "cpu_mps": report["cpu_mps_microbenchmark"],
        "one_update": {k: report["one_pair_pipeline_smoke"][k] for k in ("optimizer_updates", "initial_training_loss", "loss_after_one_update", "updated_head_parameter_elements")},
        "result": str(OUTPUT / "result.json"),
    }, indent=2, sort_keys=True))
    return report


if __name__ == "__main__":
    run()
