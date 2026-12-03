"""Compare one Graph Transformer training step on CPU and Apple MPS.

Inputs are synthetic shape probes only. This command does not train on the
Monolith dataset and refuses to run if PyTorch cannot access MPS.
"""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
import statistics
import time

import torch
import torch.nn.functional as F

from graph_transformer import GraphTransformerConfig, HierarchicalGraphTransformer


def _batch(nodes: int, groups: int, batch_size: int, seed: int):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return ({
        "node_mask": torch.ones((batch_size, nodes), dtype=torch.bool),
        "condition": torch.randn((batch_size, 8), generator=generator),
        "condition_mask": torch.ones((batch_size, 8)),
        "node_kind": torch.randint(1, 24, (batch_size, nodes), generator=generator),
        "node_role": torch.randint(1, 12, (batch_size, nodes), generator=generator),
        "features": torch.randn((batch_size, nodes, 10), generator=generator),
        "feature_mask": torch.ones((batch_size, nodes, 10)),
        "in_degree": torch.randint(0, 16, (batch_size, nodes), generator=generator),
        "out_degree": torch.randint(0, 16, (batch_size, nodes), generator=generator),
        "edge_relation": torch.randint(0, 17, (batch_size, nodes, nodes), generator=generator),
        "node_distance": torch.randint(0, 9, (batch_size, nodes, nodes), generator=generator),
        "membership": torch.nn.functional.one_hot(torch.arange(nodes) % groups, groups)
        .float().unsqueeze(0).expand(batch_size, -1, -1).contiguous(),
        "group_mask": torch.ones((batch_size, groups), dtype=torch.bool),
        "group_kind": torch.randint(0, 8, (batch_size, groups), generator=generator),
        "group_relation": torch.randint(0, 4, (batch_size, groups, groups), generator=generator),
        "group_distance": torch.randint(0, 9, (batch_size, groups, groups), generator=generator),
    }, torch.randint(0, 25, (batch_size, nodes), generator=generator))


def _synchronize(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()


def _measure(device: str, *, config: GraphTransformerConfig, state: dict,
             cpu_batch: dict, cpu_labels: torch.Tensor, warmup: int, steps: int) -> dict:
    model = HierarchicalGraphTransformer(config).to(device)
    model.load_state_dict(state)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    def step():
        batch = {name: tensor.to(device) for name, tensor in cpu_batch.items()}
        labels = cpu_labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        output = model(batch)
        loss = F.cross_entropy(
            output["node_kind_logits"].reshape(-1, output["node_kind_logits"].shape[-1]),
            labels.reshape(-1),
        ) + 0.1 * F.mse_loss(output["feature_prediction"], batch["features"])
        loss.backward()
        optimizer.step()

    for _ in range(warmup):
        step()
    _synchronize(device)
    elapsed = []
    for _ in range(steps):
        _synchronize(device)
        started = time.perf_counter()
        step()
        _synchronize(device)
        elapsed.append(time.perf_counter() - started)
    median = statistics.median(elapsed)
    result = {
        "device": device,
        "median_step_seconds": median,
        "mean_step_seconds": statistics.fmean(elapsed),
        "graphs_per_second": cpu_batch["node_mask"].shape[0] / median,
    }
    del model, optimizer
    if device == "mps":
        torch.mps.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True,
                        help="New JSON receipt path; existing files are never overwritten")
    parser.add_argument("--nodes", type=int, nargs="+", default=(64, 256))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261119)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.steps < 1 or args.warmup < 0 or args.batch_size < 1 or any(n < 2 for n in args.nodes):
        parser.error("steps/batch-size must be positive, warmup nonnegative, and node counts at least 2")
    output_path = args.output.resolve()
    if output_path.exists():
        parser.error(f"refusing to overwrite existing benchmark receipt: {output_path}")
    if not torch.backends.mps.is_available():
        raise RuntimeError(
            "MPS is unavailable in this process; refusing to substitute CPU for the MPS run. "
            f"MPS built={torch.backends.mps.is_built()}, available=False"
        )

    torch.set_num_threads(max(1, args.threads))
    torch.manual_seed(args.seed)
    config = GraphTransformerConfig(
        node_kinds=24, node_roles=12, edge_relations=16, group_kinds=8,
        hidden=256, heads=8, feedforward=1280, node_layers=4, group_layers=2, dropout=0.1,
    )
    initial = HierarchicalGraphTransformer(config)
    state = {name: value.detach().clone() for name, value in initial.state_dict().items()}
    results = []
    for nodes in args.nodes:
        groups = max(1, min(16, nodes // 8))
        cpu_batch, cpu_labels = _batch(nodes, groups, args.batch_size, args.seed + nodes)
        rows = []
        for device in ("cpu", "mps"):
            row = _measure(device, config=config, state=state, cpu_batch=cpu_batch,
                           cpu_labels=cpu_labels, warmup=args.warmup, steps=args.steps)
            row.update({"nodes_per_graph": nodes, "groups_per_graph": groups,
                        "batch_size": args.batch_size, "warmup_steps": args.warmup,
                        "timed_steps": args.steps})
            rows.append(row)
            print(json.dumps(row, sort_keys=True), flush=True)
        cpu = next(row for row in rows if row["device"] == "cpu")
        mps = next(row for row in rows if row["device"] == "mps")
        mps["speedup_vs_cpu"] = cpu["median_step_seconds"] / mps["median_step_seconds"]
        results.extend(rows)

    receipt = {
        "schema_version": "monolith-v1-device-benchmark-v1",
        "created_at_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "machine_architecture": platform.machine(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "mps_built": torch.backends.mps.is_built(),
        "mps_available": torch.backends.mps.is_available(),
        "model": {"name": "HierarchicalGraphTransformer", "parameters": sum(x.numel() for x in state.values()),
                  "config": config.to_dict()},
        "method": "one forward/backward/AdamW step; same weights and generated CPU batch for CPU/MPS; input transfer to MPS included",
        "input_generation_seed": args.seed,
        "inputs": "synthetic graph-shape probes only; not admitted training data and no labels are inferred",
        "results": results,
        "limitations": [
            "short microbenchmark only; it does not measure an epoch or end-to-end data loading",
            "synthetic graph inputs approximate corpus shapes and are not training/evaluation examples",
            "MPS speedup may vary with batch size, graph shape, thermal state, and workload",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(f"receipt={output_path}")


if __name__ == "__main__":
    main()
