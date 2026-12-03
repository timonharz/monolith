"""Cache exact full-graph tensors; sparse source attention preserves every node."""
import gc
import time
from pathlib import Path
import torch
from common import RUN, HERE, checked, read, ref, save, torch_save, digest
from model_v3 import BASELINE, encode
from sparse_source import compress

dataset = RUN / "dataset/encoder-ppa-training-v2/manifest.json"
out = RUN / "training/encoder-ppa-batches-v1"
out.mkdir(parents=True, exist_ok=False)
manifest = read(dataset)
checkpoints = {"old": BASELINE, "source": RUN / "training/encoder-structural-mps-v2/D-11/initial.pt"}
metas = {k: torch.load(p, map_location="cpu", weights_only=False)["metadata"] for k, p in checkpoints.items()}
rows = {}; started = time.monotonic()
for i, (key, entry) in enumerate(manifest["graphs"].items()):
    rows[key] = {}
    for kind, meta in metas.items():
        view = read(checked(entry[kind])); batch = encode([view], meta, kind)
        if kind == "source": batch = compress(batch)
        file = out / f"{i:03d}-{kind}.pt"; torch_save(file, batch)
        rows[key][kind] = {**ref(file), "bytes": file.stat().st_size, "nodes": len(view["nodes"]),
                           "unknown_node_kinds": int((batch["node_kind"] == 0).sum())}
        del batch, view; gc.collect()
    if i % 10 == 0: print("Cached complete graphs", i + 1, "/", len(manifest["graphs"]), flush=True)
save(out / "manifest.json", {"status": "complete_full_graph_inputs", "dataset": ref(dataset), "driver": ref(Path(__file__)),
    "model_code": ref(HERE / "model_v3.py"), "sparse_code": ref(HERE / "sparse_source.py"), "graphs": rows,
    "metadata": metas, "metadata_fingerprints": {k: digest({n: v for n, v in m.items() if n != "seed"}) for k, m in metas.items()},
    "elapsed_seconds": time.monotonic() - started, "full_graphs": True, "performance_graph_cropping": False})
print("Prepared exact full-graph input cache", flush=True)
