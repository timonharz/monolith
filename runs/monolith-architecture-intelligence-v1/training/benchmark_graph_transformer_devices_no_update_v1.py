#!/usr/bin/env python3
"""CPU/MPS forward-backward timing probe with no model or optimizer updates."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
import statistics
import time

import torch
import torch.nn.functional as F

from benchmark_graph_transformer_devices import _batch
from graph_transformer import GraphTransformerConfig, HierarchicalGraphTransformer


def synchronize(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()


def measure(device: str, config: GraphTransformerConfig, initial_state: dict,
            batch_cpu: dict, labels_cpu: torch.Tensor, warmup: int, steps: int) -> dict:
    model = HierarchicalGraphTransformer(config).to(device)
    model.load_state_dict(initial_state)
    model.train()

    def one_backward() -> None:
        batch = {name: tensor.to(device) for name, tensor in batch_cpu.items()}
        labels = labels_cpu.to(device)
        model.zero_grad(set_to_none=True)
        output = model(batch)
        loss = (F.cross_entropy(
            output["node_kind_logits"].reshape(-1, output["node_kind_logits"].shape[-1]),
            labels.reshape(-1))
            + 0.1 * F.mse_loss(output["feature_prediction"], batch["features"]))
        loss.backward()

    for _ in range(warmup):
        one_backward()
    synchronize(device)
    samples = []
    for _ in range(steps):
        synchronize(device)
        begin = time.perf_counter()
        one_backward()
        synchronize(device)
        samples.append(time.perf_counter() - begin)
    parameters_unchanged = all(torch.equal(value.detach().cpu(), initial_state[name])
                               for name, value in model.state_dict().items())
    if not parameters_unchanged:
        raise RuntimeError("Device benchmark unexpectedly changed model parameters")
    result = {"device": device, "median_forward_backward_seconds": statistics.median(samples),
              "mean_forward_backward_seconds": statistics.fmean(samples),
              "graphs_per_second_at_median": batch_cpu["node_mask"].shape[0] / statistics.median(samples),
              "timed_step_seconds": samples, "model_parameters_unchanged": True}
    del model
    if device == "mps":
        torch.mps.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--nodes", type=int, nargs="+", default=(64, 256))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261201)
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists():
        parser.error(f"Refusing to overwrite an existing device receipt: {out}")
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable in this Python process; no CPU-only substitution is allowed")
    if args.steps < 1 or args.warmup < 0 or args.batch_size < 1 or any(n < 2 for n in args.nodes):
        parser.error("Steps/batch size must be positive, warmup nonnegative, and node counts at least two")
    torch.set_num_threads(max(1, args.threads))
    torch.manual_seed(args.seed)
    config = GraphTransformerConfig(
        node_kinds=24, node_roles=12, edge_relations=16, group_kinds=8,
        hidden=256, heads=8, feedforward=1280, node_layers=4, group_layers=2, dropout=0.1)
    initial = HierarchicalGraphTransformer(config)
    initial_state = {name: value.detach().clone() for name, value in initial.state_dict().items()}
    rows = []
    for nodes in args.nodes:
        groups = max(1, min(16, nodes // 8))
        batch_cpu, labels_cpu = _batch(nodes, groups, args.batch_size, args.seed + nodes)
        pair = []
        for device in ("cpu", "mps"):
            result = measure(device, config, initial_state, batch_cpu, labels_cpu,
                             args.warmup, args.steps)
            result.update({"nodes_per_graph": nodes, "groups_per_graph": groups,
                           "batch_size": args.batch_size})
            pair.append(result)
            print(json.dumps({key: value for key, value in result.items()
                              if key != "timed_step_seconds"}, sort_keys=True), flush=True)
        cpu, mps = pair
        mps["speedup_vs_cpu_median"] = cpu["median_forward_backward_seconds"] / mps["median_forward_backward_seconds"]
        rows.extend(pair)
    receipt = {
        "schema_version": "monolith-v1-cpu-mps-no-update-benchmark-v1",
        "status": "measured_no_training",
        "created_at_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "platform": platform.platform(), "machine_architecture": platform.machine(),
        "python": platform.python_version(), "torch": torch.__version__,
        "mps_built": torch.backends.mps.is_built(), "mps_available": torch.backends.mps.is_available(),
        "cpu_threads": torch.get_num_threads(),
        "model": {"name": "HierarchicalGraphTransformer",
                  "parameters": sum(t.numel() for t in initial_state.values()),
                  "config": config.to_dict()},
        "method": "Identical initial weights and generated graph-shape probes on CPU and MPS; input transfer, forward pass, loss, backward pass, and synchronization are timed. No optimizer is constructed or model parameter updated.",
        "input_generation_seed": args.seed, "warmup_steps": args.warmup, "timed_steps": args.steps,
        "inputs": "Synthetic shape probes only; no architecture quality labels, no optimizer updates, and no dataset training admission.",
        "results": rows,
        "limitations": ["Short device microbenchmark, not a training epoch or end-to-end loader benchmark.",
                        "Synthetic graph shapes do not represent verified hardware outcome data.",
                        "Timing varies with graph shape, threads, batch size, and thermal state."],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(f"receipt={out}")


if __name__ == "__main__":
    main()
