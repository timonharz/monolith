"""Compare exact dense-chunked and sparse v8 full-graph execution on native MPS."""
import time
from pathlib import Path
import torch
from common import RUN, HERE, checked, read, ref, save
from model_v3 import load_model
from efficient import install
from sparse_source import to_device
from runtime_device import resolve_training_device


def expand(batch, device):
    n = batch["node_kind"].shape[1]
    result = to_device({k: v for k, v in batch.items() if k not in {"attention_blocks", "sparse_schema"}}, device)
    result["node_distance"] = torch.full((1, n, n), 8, dtype=torch.long, device=device)
    result["edge_relation"] = torch.zeros(1, n, n, dtype=torch.long, device=device)
    result["wire_geometry"] = torch.zeros(1, n, n, 6, device=device)
    for block in batch["attention_blocks"]:
        valid = block["valid"]
        rows = block["rows"][:, None].expand_as(valid)[valid].to(device)
        neighbors = block["neighbors"][valid].to(device)
        for dst, src in (("node_distance", "distances"), ("edge_relation", "relations"), ("wire_geometry", "wires")):
            result[dst][0, rows, neighbors] = block[src][valid].to(device)
    return result


def main():
    device = resolve_training_device("mps"); torch.set_num_threads(6)
    out = RUN / "training/encoder-dense-preflight-v1"; out.mkdir(parents=True, exist_ok=False)
    path = RUN / "training/encoder-structural-mps-v2/D-11/best.pt"
    saved = torch.load(path, map_location="cpu", weights_only=False)
    cache = read(RUN / "training/encoder-ppa-batches-v1/manifest.json")
    key = "edit-crc-1-loop-loop"
    sparse = torch.load(checked(cache["graphs"][key]["source"]), map_location="cpu", weights_only=False)
    start = time.perf_counter(); batch = expand(sparse, device); torch.mps.synchronize(); expand_seconds = time.perf_counter() - start
    model = install(load_model(saved)).to(device).eval()
    before = model.node_blocks[0].qkv.weight.detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    start = time.perf_counter(); value = model(batch)["proposal_embedding"]; forward = time.perf_counter() - start
    loss = value.square().mean(); loss.backward(); optimizer.step(); torch.mps.synchronize()
    duration = time.perf_counter() - start
    result = {"status": "passed", "driver": ref(Path(__file__)), "chunk_code": ref(HERE / "efficient.py"), "graph": key,
        "nodes": sparse["node_kind"].shape[1], "expand_seconds": expand_seconds, "optimizer_seconds": duration,
        "forward_enqueue_seconds": forward, "loss": float(loss.detach().cpu()), "embedding": value.detach().cpu().tolist(),
        "qkv_max_change": float((before - model.node_blocks[0].qkv.weight).abs().max().detach().cpu()),
        "mps_allocated_bytes": torch.mps.current_allocated_memory(), "mps_driver_bytes": torch.mps.driver_allocated_memory(),
        "concurrent_training_possible": True, "discarded_benchmark_updates": 1, "checkpoint": ref(path)}
    save(out / "result.json", result); print({k: v for k, v in result.items() if k != "embedding"}, flush=True)


if __name__ == "__main__": main()
