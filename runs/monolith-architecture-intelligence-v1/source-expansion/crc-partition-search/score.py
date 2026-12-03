"""Score the held-out CRC source programs using the exact frozen graph encoders and train-only readouts."""
import argparse
import math
import os
import platform
import sys
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
import torch
import torch.nn.functional as F
from edits import DOMAIN, EDA, HERE, ROOT, checked, key, ref, save

RUN = HERE.parents[1]
sys.path.insert(0, str(RUN / "training"))
sys.path.insert(0, str(HERE.parent / "uart-source-comparison"))
from build_n4_verified_v18 import read, rows
from gnn_transfer import original_graph, vector
from graph_transformer import GraphTransformerConfig, HierarchicalGraphTransformer
from pairwise_architecture_ranker import OBJECTIVES, PairwiseArchitectureRanker
from preflight_verified_v19_mps import FEATURES
from probe_width_edits import fingerprint
from run_v20_heldout_ranker import SEED, STEPS, pairs
from train_graph_transformer import _encode_record, _collate
from transformer_prior_search import _universal_candidate
from validate_verified_v20 import audit
from verified_pair_loader import OPERATOR_GROUPS, graph, operator_counts
from monolith.architecture_extraction import extract_search_candidate
from monolith.architecture_learning import load_architecture_model
from monolith.real_eda import elaborate_rtl


def condition(task, policy, training_tasks):
    return [float(task == t) for t in training_tasks] + [float(task not in training_tasks)] + [math.log1p(policy[n]) for n in FEATURES]


def fit_gnn(rows_train, fold, legacy, meta, dev, out):
    observations = pairs(rows_train)
    weights = {}
    for r in rows_train:
        for c in r["candidates"]:
            raw, counts = original_graph(c)
            weights[c["candidate_id"]] = vector(raw, counts, legacy, meta, dev)
    ids = fold["train"]
    tasks = sorted({observations[p]["task"] for p in ids})
    M = torch.stack([weights[k] for k in sorted(weights)])
    center, sd = M.mean(0), M.std(0, unbiased=False)
    keep = sd > 1e-6
    scale = torch.where(keep, sd, torch.ones_like(sd))
    def norm(x):
        return ((x - center) / scale).clamp(-5, 5) * keep
    inputs = [torch.stack([norm(weights[observations[p]["ids"][i]]) for p in ids]) for i in (0, 1)]
    ctx = torch.tensor([condition(observations[p]["task"], observations[p]["policy"], tasks) for p in ids], device=dev)
    ys = torch.tensor([observations[p]["direction"] for p in ids], device=dev, dtype=torch.float32)*0.5 + 0.5
    sizes = {g: sum(o["group"] == g for o in observations.values()) for g in fold["train_groups"]}
    balancing = torch.tensor([1/(len(sizes)*sizes[observations[p]["group"]]) for p in ids], device=dev)
    seed = SEED + 2
    torch.manual_seed(seed)
    head = PairwiseArchitectureRanker(M.shape[1], ctx.shape[1], hidden_dim=16).to(dev)
    optim = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.01)
    history = []
    for _ in range(STEPS):
        optim.zero_grad(set_to_none=True)
        loss = (F.binary_cross_entropy_with_logits(head(*inputs, ctx), ys, reduction="none").mean(1)*balancing).sum()
        loss.backward()
        if any(p.grad is None or p.grad.device.type != "mps" for p in head.parameters()):
            raise RuntimeError("GNN optimizer left MPS")
        optim.step()
        history.append(loss.detach())
    losses = torch.stack(history).cpu().tolist()
    if not all(map(math.isfinite, losses)):
        raise ValueError("Nonfinite GNN loss")
    path = out / "gnn-head.pt"
    torch.save({"state_dict": {k: v.detach().cpu() for k,v in head.state_dict().items()}, "scaler_center": center.cpu(),
                "scaler_std": scale.cpu(), "scaler_keep": keep.cpu(), "known_tasks": tasks, "fold": fold, "seed": seed,
                "graph_dim": M.shape[1], "context_dim": ctx.shape[1], "hidden_dim": 16, "updates": STEPS,
                "objective_order": OBJECTIVES, "loss": losses}, path)
    return path


def head_from(path, dev):
    obj = torch.load(path, map_location="cpu", weights_only=False)
    head = PairwiseArchitectureRanker(obj["graph_dim"], obj["context_dim"], hidden_dim=obj["hidden_dim"])
    head.load_state_dict(obj["state_dict"], strict=True)
    head.to(dev).eval()
    return head, obj


def scores(head_info, feature, policy, dev):
    head, cfg = head_info
    scaled = ((feature - cfg["scaler_center"].to(dev))/cfg["scaler_std"].to(dev)).clamp(-5, 5) * cfg["scaler_keep"].to(dev)
    ctx = feature.new_tensor(condition("crc32_iso_hdlc_byte_stream", policy, cfg["known_tasks"]))
    return head.scorer(torch.cat([scaled, ctx]).unsqueeze(0))[0].cpu().tolist()


def model_view(raw, candidate_id):
    view = _universal_candidate(raw, candidate_id)
    view["provenance"].update(family="alexforencich_verilog_lfsr", parent_design="lfsr_crc", design_id=candidate_id)
    view["condition"] = {"values": {}, "source": "Reference technology and timing are separate shared readout inputs."}
    return view


def inputs_for(view, metadata):
    batch = _collate([_encode_record(view, metadata)], metadata)
    return {n: v for n, v in batch.items() if n not in {"target_kind", "target_features", "mask_targets", "target_feature_mask"}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if platform.machine() != "arm64" or not torch.backends.mps.is_available():
        raise RuntimeError("Native Apple Silicon MPS required")
    dev = torch.device("mps")
    data = RUN / "dataset/verified-architecture-comparisons-v20"
    if audit(data) != read(data / "quality-audit.json"):
        raise ValueError("V20 gate differs")
    source = a.source.resolve() / "result.json"
    campaign = read(source)
    if campaign["status"] != "complete_source_only" or len(campaign["candidates"]) != len(DOMAIN):
        raise ValueError("Incomplete formal source preflight")
    fold = read(data / "splits.json")["folds"][2]
    table = rows(data / "comparisons.jsonl")
    train_rows = [r for r in table if r["comparison_id"] in fold["train"]]
    if (fold["test_group"] != "multiplier_crc" or len(train_rows) != 3 or
        any("github.com/alexforencich/" in c["repository"] for r in train_rows for c in r["candidates"])):
        raise ValueError("CRC author group entered fitting data")
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    gnn_path = ROOT / "runs/monolith-v0.3/architecture-checkpoints/latest.pt"
    enc_path = RUN / "training/source-architecture-conditioned-pilot/checkpoint.pt"
    tfhead = RUN / "training/ppa-ranker-v20-mps-v2/multiplier_crc-encoder_and_operators.pt"
    before = [ref(f) for f in (gnn_path, enc_path, tfhead)]
    legacy, md = load_architecture_model(gnn_path, "mps")
    legacy.eval().requires_grad_(False)
    gh = fit_gnn(train_rows, fold, legacy, md, dev, out)
    g_score, t_score = head_from(gh, dev), head_from(tfhead, dev)
    if t_score[1]["fold"] != fold or g_score[1]["fold"] != fold:
        raise ValueError("Readout folds do not match")
    frozen = torch.load(enc_path, map_location="cpu", weights_only=False)
    tf = HierarchicalGraphTransformer(GraphTransformerConfig(**frozen["model_config"]))
    tf.load_state_dict(frozen["model_state"], strict=True)
    tf.to(dev).eval().requires_grad_(False)
    parent = next(r for r in table if r["functional_task_group"] == "crc32_iso_hdlc_byte_stream")
    policy = read(checked(parent["candidates"][0]["timing"]["timing_receipt"]))["constraints"]
    for cand in parent["candidates"]:
        # Ensure generated graph conversion uses exactly the feature convention
        # on which the pretrained ranker actually saw its source examples.
        original, _ = original_graph(cand)
        expected = graph(cand, frozenset(parent["source_family_identity"]))
        a1 = inputs_for(model_view(original, cand["candidate_id"]), frozen["metadata"])
        a2 = inputs_for(expected, frozen["metadata"])
        if fingerprint(a1) != fingerprint(a2):
            raise ValueError("Inference/source tensor calibration failed")
    report = {"driver": ref(Path(__file__)), "protocol": ref(HERE / "protocol.md"), "source_preflight": ref(source),
              "mps_device": dev.type, "fallback": os.environ["PYTORCH_ENABLE_MPS_FALLBACK"], "frozen_models": before,
              "matched_gnn_readout": ref(gh), "gnn_optimizer_updates": STEPS, "training_pair_ids": fold["train"],
              "calibrated_parent_tensors": 2, "candidates": {}, "new_partition_physical_measurements": 0}
    for choice in DOMAIN:
        k = key(choice)
        d = out / k
        d.mkdir()
        certificate = read(checked(campaign["candidates"][k]))
        files = [checked(r) for r in certificate["sources"]]
        el = elaborate_rtl(files, "crc_split", d / "elaboration", frontend="slang", tool_root=EDA.parent, timeout=60)
        raw = extract_search_candidate({"design_id": k, "family": "alexforencich_verilog_lfsr", "top": "crc_split",
                                        "source_repository": "https://github.com/alexforencich/verilog-lfsr",
                                        "configuration_origin": "generated source split, excluded from fitting"}, el)
        if raw["provenance"]["authentic_source"] or raw["training_eligible"] or raw["independent_architecture"]:
            raise ValueError("Generated edit incorrectly classified")
        path = Path(el["hierarchical_json"])
        count = operator_counts(read(path)["modules"], "crc_split")
        view = model_view(raw, k)
        tensors = inputs_for(view, frozen["metadata"])
        with torch.inference_mode():
            gv = vector(raw, count, legacy, md, dev)
            embedding = tf({n: x.to(dev) for n, x in tensors.items()})["graph_embedding"][0]
            vec = torch.cat([embedding, embedding.new_tensor([math.log1p(count[x]) for x in OPERATOR_GROUPS])])
            gs, ts = scores(g_score, gv, policy, dev), scores(t_score, vec, policy, dev)
        save(d / "candidate-graph.json", raw)
        report["candidates"][k] = {"program": certificate["program"], "sources": certificate["sources"],
             "graph": ref(d / "candidate-graph.json"), "elaboration": ref(d / "elaboration/result.json"),
             "hierarchy": ref(path), "gnn_scores": gs, "transformer_scores": ts,
             "source_operators": count["all_operators"], "transformer_input": fingerprint(tensors)}
        save(out / "result.json", report)
    if before != [ref(f) for f in (gnn_path, enc_path, tfhead)]:
        raise ValueError("Frozen weights changed")
    report["status"] = "complete_before_partition_eda"
    save(out / "result.json", report)
    print("scored", len(report["candidates"]), "unmeasured CRC partitions")


if __name__ == "__main__":
    main()
