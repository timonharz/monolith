"""Pass the complete gate-closed v21 cohort through the frozen encoder and an untrained MPS ranking head."""
import argparse
import math
import os
import platform
import statistics
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
import torch
from build_divider_verified_v21 import DEFAULT, PAIR, TIER
from build_n4_verified_v18 import read, ref, rows, save
from graph_transformer import GraphTransformerConfig, HierarchicalGraphTransformer
from pairwise_architecture_ranker import OBJECTIVES, PairwiseArchitectureRanker
from preflight_verified_v19_mps import FEATURES
from run_v20_heldout_ranker import DECODER, ENCODER, embeddings, graph_inputs
from runtime_device import resolve_training_device
from validate_verified_v20 import require
from verified_pair_loader import load


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    data = a.dataset.resolve()
    out = a.out.resolve()
    require(not out.exists(), "Use a fresh destination")
    require(platform.machine() == "arm64" and torch.backends.mps.is_available(), "Native Apple Silicon MPS unavailable")
    dev = resolve_training_device("mps")
    require(dev.type == "mps", "Explicit MPS required")
    audit = read(data / "quality-audit-v21.json")
    require(audit["status"] == "passed" and audit["manifest"] == ref(data / "manifest.json") and not audit["training_ready"],
            "Dataset preflight requires audited, deferred v21")
    pop = [r for r in rows(data / "comparisons.jsonl") if r["provenance_tier"] == TIER]
    graphs, pairs, stats = load(data)
    require(not any(p["training_eligible"] for p in pairs) and len(stats["leakage_components"]) < 5, "Wrong release gate")
    seed = 20261202
    torch.manual_seed(seed)
    before = [ref(ENCODER), ref(DECODER)]
    frozen = torch.load(ENCODER, map_location="cpu", weights_only=False)
    encoder = HierarchicalGraphTransformer(GraphTransformerConfig(**frozen["model_config"]))
    encoder.load_state_dict(frozen["model_state"], strict=True)
    encoder.eval().requires_grad_(False)
    inputs, counts, receipts = graph_inputs(pop, frozen["metadata"])
    require(set(inputs) == set(graphs), "Candidate coverage changed")
    cpu, cpu_seconds = embeddings(encoder, inputs, torch.device("cpu"))
    gpu, gpu_seconds = embeddings(encoder, inputs, dev)
    error = max((cpu[k] - gpu[k]).abs().max().item() for k in gpu)
    require(error < 2e-3, "CPU and MPS embeddings diverge")
    expected = next(p for p in pairs if p["id"] == PAIR)["signed_objective_preferences"]
    require(expected == [1, -1, 1, 1, 1], "Lost the divider period/throughput tradeoff")
    tasks = sorted({p["task"] for p in pairs})
    context = torch.tensor([[float(p["task"] == t) for t in tasks] + [math.log1p(p["timing_policy"][f]) for f in FEATURES]
                            for p in pairs], device=dev)
    features = {k: torch.cat([gpu[k], counts[k]]) for k in gpu}
    left = torch.stack([features[p["candidates"][0]] for p in pairs]).to(dev)
    right = torch.stack([features[p["candidates"][1]] for p in pairs]).to(dev)
    head = PairwiseArchitectureRanker(left.shape[1], context.shape[1], hidden_dim=16).to(dev).eval().requires_grad_(False)
    with torch.inference_mode():
        margin = head(left, right, context)
        err_swap = (margin + head(right, left, context)).abs().max().item()
    require(margin.device.type == "mps" and margin.shape == (len(pairs), len(OBJECTIVES)) and margin.isfinite().all() and
            err_swap < 1e-6 and before == [ref(ENCODER), ref(DECODER)], "MPS forward or checkpoint identity failed")
    out.mkdir(parents=True, exist_ok=False)
    save(out / "inputs.json", {"pairs": pairs, "graphs": receipts, "context_columns": tasks + list(FEATURES), "objectives": list(OBJECTIVES)})
    model_info = read(DECODER.parent / "summary.json")["model"]
    report = {"status": "native_mps_forward_passed_training_gate_closed", "dataset": ref(data / "manifest.json"),
              "driver": ref(Path(__file__)), "quality_audit": ref(data / "quality-audit-v21.json"), "inputs": ref(out / "inputs.json"),
              "seed": seed, "machine": platform.machine(), "torch_version": str(torch.__version__), "device": dev.type,
              "mps_available": True, "mps_built": torch.backends.mps.is_built(), "mps_fallback": os.environ["PYTORCH_ENABLE_MPS_FALLBACK"],
              "checkpoint_inputs": before, "encoder_parameters": sum(v.numel() for v in encoder.parameters()),
              "baseline_encoder_and_typed_decoder_parameters": model_info["combined_parameters"],
              "optimizer_updates": 0, "training_started": False, "new_checkpoints": 0, "output_shape": list(margin.shape),
              "authentic_pairs": len(pairs), "graphs": len(inputs), "objective_tradeoffs": sum(
                  1 in p["signed_objective_preferences"] and -1 in p["signed_objective_preferences"] for p in pairs),
              "divider_objective_preferences": expected, "max_cpu_mps_embedding_abs_error": error, "max_swap_margin_abs_error": err_swap,
              "benchmark_scope": "warmed forward-only frozen encoder, one graph at a time, synchronized, all 24 graphs, excludes host transfers",
              "cpu_forward_seconds": cpu_seconds, "mps_forward_seconds": gpu_seconds, "cpu_threads": torch.get_num_threads(),
              "median_cpu_ms": 1000 * statistics.median(cpu_seconds), "median_mps_ms": 1000 * statistics.median(gpu_seconds)}
    save(out / "result.json", report)
    print(report["status"], report["output_shape"], report["median_cpu_ms"], report["median_mps_ms"])


if __name__ == "__main__":
    main()
