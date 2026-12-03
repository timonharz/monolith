"""CPU/MPS timing, dense/sparse parity and maximum full-graph optimizer check."""
import copy
import json
import time
from pathlib import Path
import torch
from common import RUN, HERE, checked, read, ref, save
from model_v3 import load_model, encode
from sparse_source import compress, install, to_device
from runtime_device import resolve_training_device

def sync(device):
    if str(device) == "mps": torch.mps.synchronize()


def main():
    device = resolve_training_device("mps"); torch.set_num_threads(6)
    out = RUN / "training/encoder-backend-preflight-v1"; out.mkdir(parents=True, exist_ok=False)
    path = RUN / "training/encoder-structural-mps-v2/D-11/best.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    cache = read(RUN / "training/encoder-ppa-batches-v1/manifest.json")
    manifest = read(checked(cache["dataset"]))
    key = "edit-aes-1"; view = read(checked(manifest["graphs"][key]["source"]))
    dense = encode([view], checkpoint["metadata"], "source"); sparse = compress(dense)
    results = {}
    for backend in ("cpu", "mps"):
        a = load_model(checkpoint).to(backend).eval(); b = install(copy.deepcopy(a)).eval()
        ba, bb = to_device(dense, backend), to_device(sparse, backend)
        ya, yb = a(ba), b(bb)
        fa, fb = ya["proposal_embedding"], yb["proposal_embedding"]
        fa.square().mean().backward(); fb.square().mean().backward()
        delta = float((fa - fb).abs().max().detach().cpu())
        gradients = max(float((p.grad - q.grad).abs().max().detach().cpu()) for p, q in zip(a.parameters(), b.parameters()) if p.grad is not None)
        if delta > 2e-5 or gradients > 2e-5: raise ValueError(f"Sparse source parity failed: {backend} {delta} {gradients}")
        del a, ya, yb, ba, fa, fb
        optimizer = torch.optim.AdamW(b.parameters(), lr=1e-5)
        inference, updates = [], []
        for i in range(10):
            sync(backend); started = time.perf_counter()
            with torch.no_grad(): b(bb)
            sync(backend)
            if i >= 2: inference.append(time.perf_counter() - started)
            optimizer.zero_grad(set_to_none=True); sync(backend); started = time.perf_counter()
            b(bb)["graph_embedding"].square().mean().backward(); optimizer.step(); sync(backend)
            if i >= 2: updates.append(time.perf_counter() - started)
        results[backend] = {"forward_max_abs_difference": delta, "gradient_max_abs_difference": gradients,
            "inference_seconds": inference, "optimizer_step_seconds": updates, "inference_median": float(torch.tensor(inference).median()),
            "optimizer_step_median": float(torch.tensor(updates).median()), "discarded_benchmark_updates": 10}
        del b, bb, optimizer
        if backend == "mps": torch.mps.empty_cache()
    largest = max(cache["graphs"], key=lambda k: cache["graphs"][k]["source"]["nodes"])
    batch = torch.load(checked(cache["graphs"][largest]["source"]), map_location="cpu", weights_only=False)
    model = install(load_model(checkpoint)).to(device).train()
    batch = to_device(batch, device); optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    sync(device); started = time.perf_counter()
    before = model.node_blocks[0].qkv.weight.detach().clone()
    loss = model(batch)["proposal_embedding"].square().mean(); loss.backward()
    if not torch.isfinite(loss) or any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
        raise ValueError("Maximum full-graph source backward was not finite")
    optimizer.step(); sync(device)
    change = float((before - model.node_blocks[0].qkv.weight).abs().max().detach().cpu())
    if change == 0: raise ValueError("Maximum full-graph encoder did not update")
    result = {"status": "passed", "driver": ref(Path(__file__)), "sparse_code": ref(HERE / "sparse_source.py"),
        "checkpoint": ref(path), "device": str(device), "fallback": False, "benchmark_graph": key,
        "benchmark_nodes": len(view["nodes"]), "backends": results,
        "mps_optimizer_speedup": results["cpu"]["optimizer_step_median"] / results["mps"]["optimizer_step_median"],
        "maximum_graph": {"id": largest, "nodes": cache["graphs"][largest]["source"]["nodes"], "optimizer_step_seconds": time.perf_counter() - started,
            "qkv_max_change": change, "mps_allocated_bytes": torch.mps.current_allocated_memory(), "mps_driver_bytes": torch.mps.driver_allocated_memory()},
        "benchmark_updates_entered_campaign_checkpoints": False}
    save(out / "result.json", result); print(json.dumps(result), flush=True)


if __name__ == "__main__": main()
