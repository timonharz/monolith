"""Fit the matched legacy GNN readout before measuring any prospective UART edit."""
import argparse
import json
import math
import os
import platform
import sys
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
import torch
import torch.nn.functional as F
from inputs import HERE, ROOT, checked, ref, save
from probe_width_edits import FAMILY, RUN, fingerprint
from monolith.architecture_extraction import extract_observed_architecture
from monolith.architecture_learning import encode_architectures, load_architecture_model
sys.path.insert(0, str(RUN / "training"))
from build_n4_verified_v18 import read, rows
from build_uart_verified_v20 import TIER
from pairwise_architecture_ranker import OBJECTIVES, PairwiseArchitectureRanker
from preflight_verified_v19_mps import FEATURES
from run_v20_heldout_ranker import SEED, STEPS, pairs
from validate_verified_v20 import audit
from verified_pair_loader import OPERATOR_GROUPS, operator_counts


def original_graph(c):
    p = checked(c["graph_reference"])
    obj = read(p)
    if "top_modules" in obj:
        e = read(checked(obj["provenance"]["elaboration"]))
        p = Path(e["hierarchical_json"])
        if ref(p)["sha256"] != e["output_sha256"]["hierarchy.json"]:
            raise ValueError("Unpinned input hierarchy")
        obj = read(p)
    mods = obj["modules"]
    roots = [n for n, m in mods.items() if int(str(m["attributes"].get("top", "0")), 2)]
    if not roots:
        sub = {v["type"] for m in mods.values() for v in m.get("cells", {}).values()}
        roots = [n for n in mods if n not in sub]
    if len(roots) != 1:
        raise ValueError("Ambiguous input top")
    files = list(c["rtl_source_hashes"])
    if "transparent_parameter_wrapper" in c:
        files.append(c["transparent_parameter_wrapper"])
    raw = extract_observed_architecture({"design_id": c["candidate_id"], "family": c["source_family"],
        "top": roots[0], "hierarchical_json": str(p), "source_repository": c["repository"],
        "source_commit": c["source_commit"], "license_spdx": c["license_spdx"], "authentic_source": True,
        "augmentation": False, "training_eligible": False,
        "source_files": [{"path": str(checked(x)), "sha256": x["sha256"]} for x in files]})
    return raw, operator_counts(mods, roots[0])


def vector(raw, counts, model, metadata, device):
    b = encode_architectures([raw], metadata)
    with torch.no_grad():
        enc = model.encode({k: v.to(device) for k, v in b.items()}, sample=False)["global_mean"][0]
        stats = enc.new_tensor([math.log1p(counts[n]) for n in OPERATOR_GROUPS])
    return torch.cat([enc, stats])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--probe", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if platform.machine() != "arm64" or not torch.backends.mps.is_available():
        raise RuntimeError("Native Apple Silicon MPS required")
    dev = torch.device("mps")
    data = RUN / "dataset/verified-architecture-comparisons-v20"
    if audit(data) != read(data / "quality-audit.json"):
        raise ValueError("V20 gate differs")
    probe_file = a.probe.resolve() / "result.json"
    probe = read(probe_file)
    if probe["status"] != "complete" or probe["native_synthesis_or_performance_evaluations"] != 0:
        raise ValueError("Prospective graph intake failed")
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    baseline = checked(probe["encoders"][1])
    model, meta = load_architecture_model(baseline, "mps")
    model.requires_grad_(False)
    h0 = ref(baseline)
    split = read(data / "splits.json")["folds"][0]
    if split["test_group"] != "uart":
        raise ValueError("Expected the primary UART held-out fold")
    train_rows = [r for r in rows(data / "comparisons.jsonl") if r["comparison_id"] in split["train"]]
    if len(train_rows) != 8 or any(r["provenance_tier"] != TIER or not r["training_eligible"] or
                                  FAMILY in r["source_family_identity"] for r in train_rows):
        raise ValueError("Unexpected GNN readout training sources")
    observations = pairs(train_rows)
    vectors = {}
    for r in train_rows:
        for c in r["candidates"]:
            raw, counts = original_graph(c)
            vectors[c["candidate_id"]] = vector(raw, counts, model, meta, dev)
    matrix = torch.stack([vectors[k] for k in sorted(vectors)])
    center, sd = matrix.mean(0), matrix.std(0, unbiased=False)
    keep = sd > 1e-6
    scale = torch.where(keep, sd, torch.ones_like(sd))
    def norm(x):
        return ((x - center) / scale).clamp(-5, 5) * keep
    ids = split["train"]
    tasks = sorted({o["task"] for o in observations.values()})
    def context(task, policy):
        return [float(task == t) for t in tasks] + [float(task not in tasks)] + [math.log1p(policy[n]) for n in FEATURES]
    left = torch.stack([norm(vectors[observations[p]["ids"][0]]) for p in ids])
    right = torch.stack([norm(vectors[observations[p]["ids"][1]]) for p in ids])
    ctx = torch.tensor([context(observations[p]["task"], observations[p]["policy"]) for p in ids], device=dev)
    targets = torch.tensor([observations[p]["direction"] for p in ids], device=dev, dtype=torch.float32)*0.5 + 0.5
    sizes = {g: sum(o["group"] == g for o in observations.values()) for g in split["train_groups"]}
    weight = torch.tensor([1/(len(sizes)*sizes[observations[p]["group"]]) for p in ids], device=dev)
    torch.manual_seed(SEED)
    head = PairwiseArchitectureRanker(left.shape[1], ctx.shape[1], hidden_dim=16).to(dev)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.01)
    losses = []
    for _ in range(STEPS):
        optimizer.zero_grad(set_to_none=True)
        loss = (F.binary_cross_entropy_with_logits(head(left, right, ctx), targets, reduction="none").mean(1)*weight).sum()
        loss.backward()
        if any(p.grad is None or p.grad.device.type != "mps" for p in head.parameters()):
            raise ValueError("Readout optimizer left MPS")
        optimizer.step()
        losses.append(loss.detach())
    losses = torch.stack(losses).cpu().tolist()
    if not all(map(math.isfinite, losses)):
        raise ArithmeticError("Nonfinite training loss")
    head.eval()
    ckpt = out / "head.pt"
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in head.state_dict().items()},
                "gnn": h0, "graph_dim": left.shape[1], "context_dim": ctx.shape[1], "hidden_dim": 16,
                "center": center.cpu(), "scale": scale.cpu(), "keep": keep.cpu(), "tasks": tasks, "fold": split,
                "train_ids": ids, "objectives": OBJECTIVES}, ckpt)
    saved = torch.load(ckpt, map_location="cpu", weights_only=False)
    replay = PairwiseArchitectureRanker(saved["graph_dim"], saved["context_dim"], hidden_dim=16)
    replay.load_state_dict(saved["state_dict"], strict=True)
    replay.to(dev).eval()
    policy = read(HERE.parent / "uart-qualification-v1/lite/timing.json")["constraints"]
    test_ctx = torch.tensor(context("uart_transmit_fixed_8n1", policy), device=dev)
    scores = {}
    for width, candidate in probe["candidates"].items():
        raw = read(checked(candidate["architecture"]))
        feature = vector(raw, candidate["operator_counts"], model, meta, dev)
        if fingerprint({"z": feature[:-len(OPERATOR_GROUPS)]}) != candidate["gnn_embedding_sha256"]:
            raise ValueError("Source probe and scoring embeddings differ")
        x = torch.cat([norm(feature), test_ctx]).unsqueeze(0)
        with torch.no_grad():
            if not torch.allclose(head.scorer(x), replay.scorer(x), atol=1e-6, rtol=0):
                raise ValueError("GNN scorer checkpoint replay failed")
            scores[width] = replay.scorer(x)[0].cpu().tolist()
    if ref(baseline) != h0:
        raise ValueError("Frozen GNN checkpoint changed")
    save(out / "result.json", {"status": "scored_without_new_hardware_measurements", "driver": ref(Path(__file__)),
        "protocol": ref(HERE / "search-protocol.md"), "data": ref(data / "manifest.json"), "probe": ref(probe_file),
        "gnn": h0, "head": ref(ckpt), "seed": SEED, "device": dev.type, "fallback": os.environ["PYTORCH_ENABLE_MPS_FALLBACK"],
        "training_pairs": ids, "optimizer_updates": STEPS, "loss": losses, "objectives": list(OBJECTIVES), "scores": scores})
    print("GNN readout fitted on", len(ids), "pairs; scored", len(scores), "widths before candidate EDA")


if __name__ == "__main__":
    main()
