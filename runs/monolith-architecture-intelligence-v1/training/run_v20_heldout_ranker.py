"""Fit the prespecified small ranking heads on native MPS with verified disjoint folds."""
import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import time
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
import torch
import torch.nn.functional as F
from build_n4_verified_v18 import ROOT, RUN, checked, read, ref, rows, save
from build_uart_verified_v20 import PROTOCOL, TIER
from graph_transformer import GraphTransformerConfig, HierarchicalGraphTransformer
from pairwise_architecture_ranker import OBJECTIVES, PairwiseArchitectureRanker
from preflight_verified_v19_mps import FEATURES
from runtime_device import resolve_training_device
from train_graph_transformer import _collate, _encode_record
from validate_verified_v20 import audit
from verified_pair_loader import OPERATOR_GROUPS, graph

HERE = Path(__file__).resolve().parent
SEED = 20261202
STEPS = 32
VARIANTS = ("encoder", "operators", "encoder_and_operators")
ENCODER = HERE / "source-architecture-conditioned-pilot/checkpoint.pt"
DECODER = HERE / "typed-edit-decoder-pilot/checkpoint.pt"


def graph_inputs(table, metadata):
    families = frozenset(f for r in table for f in r["source_family_identity"])
    tensors, counts, receipts = {}, {}, {}
    for row in table:
        for candidate in row["candidates"]:
            key = candidate["candidate_id"]
            if key in tensors:
                continue
            g = graph(candidate, families)
            if g["measurement_labels"] or g["condition"]["values"]:
                raise ValueError(f"Outcome leaked into graph input {key}")
            enc = _collate([_encode_record(g, metadata)], metadata)
            tensors[key] = {n: v for n, v in enc.items() if n not in {
                            "target_kind", "target_features", "mask_targets", "target_feature_mask"}}
            values = g["source_operator_counts"]
            counts[key] = torch.tensor([math.log1p(values[k]) for k in OPERATOR_GROUPS], dtype=torch.float32)
            h = hashlib.sha256()
            for name, value in sorted(tensors[key].items()):
                h.update(name.encode())
                h.update(str(tuple(value.shape)).encode())
                h.update(value.numpy().tobytes())
            receipts[key] = {"graph": candidate["graph_reference"], "input_tensor_sha256": h.hexdigest(),
                             "node_count": len(g["nodes"]), "operator_counts": values}
    return tensors, counts, receipts


def embeddings(model, inputs, dev):
    model.to(dev)
    feed = {k: {n: x.to(dev) for n, x in batch.items()} for k, batch in inputs.items()}
    def run():
        return {k: model(t)["graph_embedding"][0] for k, t in feed.items()}
    def sync():
        if dev.type == "mps":
            torch.mps.synchronize()
    with torch.inference_mode():
        run()
        sync()
        durations = []
        for _ in range(3):
            start = time.perf_counter()
            result = run()
            sync()
            durations.append(time.perf_counter() - start)
        host = {k: v.cpu() for k, v in result.items()}
    return host, durations


def pairs(table):
    result = {}
    for row in table:
        left, right = row["candidates"]
        policies = [read(checked(c["timing"]["timing_receipt"]))["constraints"] for c in (left, right)]
        if policies[0] != policies[1]:
            raise ValueError("Reference timing policies diverge")
        metrics = [[c["performance"][n] for c in (left, right)] for n in OBJECTIVES]
        directions = [0 if math.isclose(a, b, abs_tol=1e-12, rel_tol=0) else
                      1 if ((a > b) if n == "mean_sustained_operations_per_second" else (a < b)) else -1
                      for (a, b), n in zip(metrics, OBJECTIVES, strict=True)]
        result[row["comparison_id"]] = {"ids": [left["candidate_id"], right["candidate_id"]], "group": row["study_group"],
                "task": row["functional_task_group"], "policy": policies[0], "direction": directions}
    return result


def score(predictions):
    def cell(rows_to_score, columns):
        hits = 0.0
        count = 0
        ties = []
        for obs in rows_to_score:
            for i in columns:
                sign, margin = obs["direction"][i], obs["margin"][i]
                if sign:
                    hits += float(margin * sign > 0) + 0.5 * (margin == 0)
                    count += 1
                else:
                    ties.append(abs(margin))
        return {"correct_including_half_credit": hits, "ordered_targets": count, "accuracy": hits/count if count else None,
                "target_ties": len(ties), "mean_abs_margin_on_ties": statistics.mean(ties) if ties else None}
    columns = range(len(OBJECTIVES))
    overall = cell(predictions, columns)
    groups = {g: cell([r for r in predictions if r["group"] == g], columns)
              for g in sorted({p["group"] for p in predictions})}
    return {"pooled": overall, "groups": groups,
            "group_macro_accuracy": statistics.mean(g["accuracy"] for g in groups.values() if g["accuracy"] is not None),
            "by_objective": {n: cell(predictions, [i]) for i, n in enumerate(OBJECTIVES)}}


def fit(variant, features, all_pairs, fold, dev, out, seed):
    train_ids = fold["train"]
    keys = sorted({key for p in train_ids for key in all_pairs[p]["ids"]})
    train_values = torch.stack([features[k] for k in keys]).to(dev)
    center, sd = train_values.mean(0), train_values.std(dim=0, unbiased=False)
    mask = sd > 1e-6
    scale = torch.where(mask, sd, torch.ones_like(sd))
    columns = {key: (((x.to(dev) - center)/scale).clamp(-5, 5) * mask) for key, x in features.items()}
    tasks = sorted({all_pairs[p]["task"] for p in train_ids})
    def tensors(ids):
        examples = [all_pairs[p] for p in ids]
        ctx = [[float(x["task"] == task) for task in tasks] + [float(x["task"] not in tasks)] +
               [math.log1p(x["policy"][n]) for n in FEATURES] for x in examples]
        left = torch.stack([columns[x["ids"][0]] for x in examples])
        right = torch.stack([columns[x["ids"][1]] for x in examples])
        return left, right, torch.tensor(ctx, device=dev, dtype=torch.float32)
    left, right, context = tensors(train_ids)
    ys = torch.tensor([all_pairs[p]["direction"] for p in train_ids], device=dev, dtype=torch.float32) * 0.5 + 0.5
    group_sizes = {g: sum(all_pairs[p]["group"] == g for p in train_ids) for g in fold["train_groups"]}
    weight = torch.tensor([1 / (len(group_sizes)*group_sizes[all_pairs[p]["group"]]) for p in train_ids], device=dev)
    torch.manual_seed(seed)
    model = PairwiseArchitectureRanker(left.shape[1], context.shape[1], hidden_dim=16, dropout=0).to(dev)
    adam = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    first = next(model.parameters()).detach().clone()
    loss_trace = []
    for _ in range(STEPS):
        adam.zero_grad(set_to_none=True)
        margin = model(left, right, context)
        loss = (F.binary_cross_entropy_with_logits(margin, ys, reduction="none").mean(1) * weight).sum()
        loss.backward()
        if any(p.grad is None or p.grad.device.type != "mps" for p in model.parameters()):
            raise RuntimeError("Gradients were not produced on native MPS")
        adam.step()
        loss_trace.append(loss.detach())
    losses = torch.stack(loss_trace).cpu().tolist()
    delta = (first - next(model.parameters()).detach()).norm().item()
    if not all(map(math.isfinite, losses)) or delta <= 0:
        raise RuntimeError("Nonfinite or ineffective fit")
    model.eval()
    evaluations = {}
    with torch.no_grad():
        for role in ("train", "validation", "test"):
            ids = fold[role]
            a, b, c = tensors(ids)
            pred = model(a, b, c)
            if (pred + model(b, a, c)).abs().max().item() > 2e-6 or not torch.isfinite(pred).all():
                raise ValueError("Nonfinite predictions or pair ordering bias")
            evaluations[role] = [{"pair": p, "group": all_pairs[p]["group"], "margin": logits,
                                  "direction": all_pairs[p]["direction"]} for p, logits in zip(ids, pred.cpu().tolist(), strict=True)]
    path = out / (fold["test_group"] + "-" + variant + ".pt")
    cpu_weights = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"state_dict": cpu_weights, "scaler_center": center.cpu(), "scaler_std": scale.cpu(),
                "scaler_keep": mask.cpu(), "feature_variant": variant, "train_graph_ids": keys,
                "known_tasks": tasks, "unknown_task_column": len(tasks), "reference_timing_fields": FEATURES,
                "graph_dim": left.shape[1], "context_dim": context.shape[1], "hidden_dim": 16,
                "encoder": ref(ENCODER), "fold": fold, "seed": seed, "updates": STEPS}, path)
    stored = torch.load(path, weights_only=False, map_location="cpu")
    replay = PairwiseArchitectureRanker(stored["graph_dim"], stored["context_dim"], hidden_dim=stored["hidden_dim"])
    replay.load_state_dict(stored["state_dict"], strict=True)
    replay.to(dev).eval()
    with torch.inference_mode():
        a, b, c = tensors(fold["test"])
        refit = replay(a, b, c)
        observed = torch.tensor([r["margin"] for r in evaluations["test"]], device=dev)
        if not torch.allclose(observed, refit, atol=1e-6, rtol=0):
            raise ValueError("Saved ranking head did not reproduce its held-out margins")
    return {"training": {"device": str(dev), "seed": seed, "updates": STEPS, "loss": losses,
                         "first_parameter_l2_change": delta, "scaler_fit_candidates": keys},
            "checkpoint": ref(path), "validation": score(evaluations["validation"]), "training_metrics": score(evaluations["train"]),
            "test_predictions": evaluations["test"], "checkpoint_replay": "passed"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if platform.machine() != "arm64" or not torch.backends.mps.is_available():
        raise RuntimeError("Native Apple Silicon MPS unavailable; no ranking optimizer started")
    dev = resolve_training_device("mps")
    data = args.dataset.resolve()
    gate = audit(data)
    if gate != read(data / "quality-audit.json") or not gate["training_ready"] or dev.type != "mps":
        raise ValueError("Hardware outcome, split or MPS gate failed")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    manifest = read(data / "manifest.json")
    split = read(checked(manifest["split_manifest"]))
    population = [r for r in rows(data / "comparisons.jsonl") if r["provenance_tier"] == TIER and r["training_eligible"]]
    if len(population) != gate["authentic_pair_count"]:
        raise ValueError("Qualified population size changed")
    originals = [ref(ENCODER), ref(DECODER)]
    frozen = torch.load(ENCODER, map_location="cpu", weights_only=False)
    transformer = HierarchicalGraphTransformer(GraphTransformerConfig(**frozen["model_config"]))
    transformer.load_state_dict(frozen["model_state"], strict=True)
    transformer.eval().requires_grad_(False)
    inputs, counts, r = graph_inputs(population, frozen["metadata"])
    host, cpu_times = embeddings(transformer, inputs, torch.device("cpu"))
    gpu, mps_times = embeddings(transformer, inputs, dev)
    error = max((host[k]-gpu[k]).abs().max().item() for k in gpu)
    if error > 0.002:
        raise ValueError("CPU and MPS embeddings disagree")
    features = {"encoder": gpu, "operators": counts, "encoder_and_operators": {k: torch.cat([gpu[k], counts[k]]) for k in gpu}}
    data_pairs = pairs(population)
    report = {"status": "in_progress", "protocol": ref(PROTOCOL), "driver": ref(Path(__file__)),
              "data": ref(data / "manifest.json"), "quality_gate": ref(data / "quality-audit.json"),
              "frozen_checkpoints": originals, "seed": SEED, "objectives": list(OBJECTIVES),
              "device": {"type": dev.type, "machine": platform.machine(), "available": torch.backends.mps.is_available(),
                         "torch": str(torch.__version__), "mps_fallback": os.environ["PYTORCH_ENABLE_MPS_FALLBACK"]},
              "encoder_benchmark": {"scope": "warmed forward, 22 resident graphs, three synchronized passes per device",
                                    "cpu_seconds": cpu_times, "mps_seconds": mps_times, "max_abs_error": error},
              "graphs": r, "folds": {}, "optimizer_updates": 0}
    for i, fold in enumerate(split["folds"]):
        name = fold["test_group"]
        report["folds"][name] = {}
        for variant in VARIANTS:
            result = fit(variant, features[variant], data_pairs, fold, dev, out, SEED+i)
            report["folds"][name][variant] = result
            report["optimizer_updates"] += STEPS
            save(out / "result.json", report)
        print("held out", name, "completed three MPS fits", flush=True)
    predictions = {variant: [x for f in report["folds"].values() for x in f[variant]["test_predictions"]] for variant in VARIANTS}
    simple = []
    uniform = []
    for example in predictions[VARIANTS[0]]:
        p = data_pairs[example["pair"]]
        a, b = p["ids"]
        diff = r[b]["operator_counts"]["all_operators"] - r[a]["operator_counts"]["all_operators"]
        simple.append({**example, "margin": [float(diff)] * len(OBJECTIVES)})
        uniform.append({**example, "margin": [0.0] * len(OBJECTIVES)})
    predictions["fewer_source_operators"] = simple
    predictions["uniform_expectation"] = uniform
    report["baselines"] = {"fewer_source_operators": simple, "uniform_expectation": uniform}
    exposure = gate["prior_structural_family_overlap_by_pair"]
    report["out_of_fold"] = {k: score(v) for k, v in predictions.items()}
    report["structurally_unseen_family_pairs"] = {k: score([x for x in v if not exposure[x["pair"]]]) for k, v in predictions.items()}
    if any(len({x["pair"] for x in v}) != len(population) for v in predictions.values()) or originals != [ref(ENCODER), ref(DECODER)]:
        raise ValueError("Out-of-fold coverage or checkpoint identity changed")
    report.update(status="complete_exploratory_ranking", encoder_optimizer_updates=0, typed_decoder_optimizer_updates=0,
                  trainable_head_checkpoints=len(VARIANTS)*len(split["folds"]), architecture_search_performed=False)
    save(out / "result.json", report)
    print({k: v["pooled"]["accuracy"] for k, v in report["out_of_fold"].items()}, flush=True)


if __name__ == "__main__":
    main()
