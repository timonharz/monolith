"""Full encoder PPA fine-tuning and constrained successful-edit imitation on MPS."""
import argparse
import json
import math
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
import random
import resource
import time
from collections import defaultdict, OrderedDict
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from common import RUN, HERE, checked, read, ref, save, torch_save, digest
from model_v3 import BASELINE, load_model, pack
from sparse_source import install as sparse_install, to_device
from efficient import install as chunk_install
from benchmark_dense import expand
from runtime_device import resolve_training_device
from train_graph_transformer import _parameter_update
import decoder_adapter


class PPAHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(530, 16), nn.GELU())
        self.regression = nn.ModuleList(nn.Linear(16, 1) for _ in range(5))
        self.feasible = nn.Linear(16, 1); self.pareto = nn.Linear(16, 3)
    def forward(self, delta, constraints, edit):
        z = self.shared(torch.cat((torch.tanh(delta / 4), constraints / 10, edit), dim=-1))
        return torch.cat([*(h(z) for h in self.regression), self.feasible(z), self.pareto(z)], dim=-1)


class Batches:
    def __init__(self, manifest, representation, device):
        self.manifest, self.representation, self.device = manifest, representation, device
        self.cache = OrderedDict()
    def get(self, key):
        if key in self.cache:
            value = self.cache.pop(key); self.cache[key] = value
        else:
            value = torch.load(checked(self.manifest["graphs"][key][self.representation]), map_location="cpu", weights_only=False)
            self.cache[key] = value
            while len(self.cache) > 8: self.cache.popitem(last=False)
        return expand(value, self.device) if self.representation == "source" else to_device(value, self.device)


def statistics(examples):
    means, scales = [], []
    for k in range(5):
        v = torch.tensor([e["target"][k] for e in examples if e["target"][k] is not None], dtype=torch.float64, device="cpu")
        means.append(float(v.mean()) if len(v) else 0.)
        scales.append(max(.05, float(v.std(unbiased=False))) if len(v) else 1.)
    return means, scales


def target_loss(raw, example, means, scales, device):
    known = torch.tensor(example["target_mask"], dtype=torch.bool, device=device)
    truth = torch.tensor([v or 0. for v in example["target"]], dtype=torch.float32, device=device)
    normalized = (truth - means) / scales
    error = (raw[0, :5] - normalized).square()
    regression = error[known].mean()
    feasible = F.binary_cross_entropy_with_logits(raw[0, 5], raw.new_tensor(float(example["timing_feasible"])))
    pareto = F.cross_entropy(raw[:, 6:], torch.tensor([example["pareto_class"]], device=device))
    return regression + .25 * feasible + .25 * pareto, {"regression": float(regression.detach().cpu()),
        "feasibility": float(feasible.detach().cpu()), "pareto": float(pareto.detach().cpu()),
        **{f"target_{k}": float(error[k].detach().cpu()) for k in range(5) if example["target_mask"][k]}}


def metrics(examples, predictions):
    result = {"examples": len(examples)}
    for k, name in enumerate(("area", "period", "latency", "throughput", "combinational_delay")):
        errors = [abs(math.exp(max(-50, min(50, p[k] - e["target"][k]))) - 1) for e, p in zip(examples, predictions) if e["target"][k] is not None]
        scores = []
        for i, a in enumerate(examples):
            for j in range(i + 1, len(examples)):
                b = examples[j]
                if a["parent"] != b["parent"] or a["target"][k] is None or b["target"][k] is None: continue
                dy = a["target"][k] - b["target"][k]; dp = predictions[i][k] - predictions[j][k]
                if abs(dy) > 1e-12: scores.append(.5 if abs(dp) < 1e-6 else float(dy * dp > 0))
        result[name] = {"relative_mae": float(np.mean(errors)) if errors else None, "records": len(errors),
                        "ranking_accuracy": float(np.mean(scores)) if scores else None, "ranking_pairs": len(scores)}
    confidence = np.array([p[5] for p in predictions]); truth = np.array([float(e["timing_feasible"]) for e in examples])
    result["timing_brier"] = float(np.mean((confidence - truth) ** 2)); bins = []
    for i in range(5):
        use = (confidence >= i / 5) & (confidence <= 1 if i == 4 else confidence < (i + 1) / 5)
        if use.any(): bins.append({"bin": i, "count": int(use.sum()), "confidence": float(confidence[use].mean()), "frequency": float(truth[use].mean())})
    result["timing_ece"] = sum(v["count"] * abs(v["confidence"] - v["frequency"]) for v in bins) / len(examples)
    result["calibration"] = bins
    result["pareto_class_accuracy"] = sum(int(np.argmax(p[6:]) == e["pareto_class"]) for e, p in zip(examples, predictions)) / len(examples)
    dominance = []
    def relation(x): return 0 if all(v <= 0 for v in x) and any(v < 0 for v in x) else 2 if all(v >= 0 for v in x) and any(v > 0 for v in x) else 1
    for i, a in enumerate(examples):
        for j in range(i + 1, len(examples)):
            b = examples[j]; k = 1 if a["target"][1] is not None else 4
            if a["parent"] == b["parent"] and b["target"][k] is not None:
                actual = [a["target"][t] - b["target"][t] for t in (0, k)]
                predicted = [predictions[i][t] - predictions[j][t] for t in (0, k)]
                dominance.append(float(relation(actual) == relation(predicted)))
    result["pairwise_pareto_accuracy"] = float(np.mean(dominance)) if dominance else None
    return result


def decode_prediction(raw, means, scales):
    value = raw.detach().cpu()[0]
    return torch.cat((value[:5] * scales.cpu() + means.cpu(), value[5:6].sigmoid(), value[6:].softmax(-1))).tolist()


def main(args):
    device = resolve_training_device("mps"); torch.set_num_threads(6)
    torch.manual_seed(args.seed); torch.mps.manual_seed(args.seed); rng = random.Random(args.seed + 5000)
    manifest_path = RUN / "dataset/encoder-ppa-training-v2/manifest.json"
    cache_path = RUN / "training/encoder-ppa-batches-v1/manifest.json"
    manifest, cache = read(manifest_path), read(cache_path)
    if cache["dataset"] != ref(manifest_path): raise ValueError("Input cache dataset mismatch")
    representation = "source" if args.arm == "D" else "old"
    initial_path = BASELINE if args.arm == "B" else RUN / f"training/encoder-structural-mps-{'v2' if args.arm == 'D' else 'v1'}/{args.arm}-{args.seed}/best.pt"
    saved = torch.load(initial_path, map_location="cpu", weights_only=False); meta = saved["metadata"]
    if digest({k: v for k, v in meta.items() if k != "seed"}) != cache["metadata_fingerprints"][representation]:
        raise ValueError("Input cache vocabulary/normalizer mismatch")
    model = load_model(saved)
    model = chunk_install(model)
    head = PPAHead(); decoder, decoder_config = decoder_adapter.initialize(args.seed)
    initial = {k: v.detach().clone() for k, v in model.state_dict().items()}
    decoder_initial = {k: v.detach().clone() for k, v in decoder.state_dict().items()}
    model.to(device); head.to(device); decoder.to(device)
    train = [e for e in manifest["examples"] if e["split"] == "train"]
    validation = [e for e in manifest["examples"] if e["split"] == "validation"]
    mean, scale = statistics(train); means = torch.tensor(mean, device=device); scales = torch.tensor(scale, device=device)
    groups = defaultdict(lambda: defaultdict(list))
    for e in train: groups[e["component"]][e["parent"]].append(e)
    groups = {k: dict(v) for k, v in groups.items()}
    batches = Batches(cache, representation, device)
    args.out.mkdir(parents=True, exist_ok=False)
    max_steps = 2500 if args.arm == "B" else 1500; min_steps = 1000 if args.arm == "B" else 500
    config = {"status": "running", "arm": args.arm, "seed": args.seed, "representation": representation, "device": str(device),
        "mps_available": torch.backends.mps.is_available(), "fallback": False, "dataset": ref(manifest_path), "cache": ref(cache_path),
        "initial_encoder": ref(initial_path), "original_decoder": ref(decoder_adapter.ORIGINAL), "driver": ref(Path(__file__)),
        "protocol": ref(HERE / "ppa_protocol.md"), "sparse_code": ref(HERE / "sparse_source.py"), "decoder_code": ref(HERE / "decoder_adapter.py"),
        "max_updates": max_steps, "min_updates": min_steps, "gradient_accumulation": 2, "target_mean": mean, "target_scale": scale,
        "training_examples": len(train), "validation_examples": len(validation), "encoder_parameters": sum(p.numel() for p in model.parameters()),
        "head_parameters": sum(p.numel() for p in head.parameters()), "decoder_parameters": sum(p.numel() for p in decoder.parameters()),
        "source_edit_catalog": decoder_adapter.SCHEMA, "parent_gradient": "stopped; recomputed using current shared encoder every update",
        "full_graphs": True, "memory_strategy": "exact query-chunked attention; v8 two-hop mask retained for source representation",
        "dense_preflight": ref(RUN / "training/encoder-dense-preflight-v1/result.json"),
        "dense_expansion_code": ref(HERE / "benchmark_dense.py"),
        "loss_weights": {"masked_regression": 1., "feasibility": .25, "pareto": .25, "pairwise_ranking": .25, "successful_edit_imitation": .1}}
    save(args.out / "config.json", config)
    def checkpoint_value(step):
        return {"encoder": pack(model, meta, representation), "head": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
            "decoder": {k: v.detach().cpu().clone() for k, v in decoder.state_dict().items()}, "decoder_config": decoder_config,
            "target_mean": mean, "target_scale": scale, "config": config, "step": step, "schema": "monolith-trained-encoder-policy-v1"}
    torch_save(args.out / "initial.pt", checkpoint_value(0))
    opt = torch.optim.AdamW([{"params": model.parameters(), "lr": 2e-5}, {"params": head.parameters(), "lr": 3e-4},
                            {"params": decoder.parameters(), "lr": 3e-4}], weight_decay=.01)
    started = time.monotonic(); history = []; best = float("inf"); best_step = stale = 0
    def context(key):
        batch = batches.get(key)
        with torch.no_grad(): out = model(batch)
        return out, batch
    def infer(ex, parent_output=None, training=False):
        if parent_output is None: parent_output, _ = context(ex["parent"])
        output = model(batches.get(ex["candidate"]))
        candidate = output["proposal_embedding"] if representation == "source" else output["graph_embedding"]
        delta = candidate - parent_output["graph_embedding"]
        raw = head(delta, torch.tensor([ex["constraints"]], device=device), torch.tensor([ex["edit_features"]], device=device))
        return raw
    def evaluate(step, train_stats=None):
        nonlocal best, best_step, stale
        model.eval(); head.eval(); decoder.eval(); predictions = []; losses = []; contexts = {}
        with torch.no_grad():
            for ex in validation:
                if ex["parent"] not in contexts: contexts[ex["parent"]] = context(ex["parent"])[0]
                raw = infer(ex, contexts[ex["parent"]]); loss, _ = target_loss(raw, ex, means, scales, device)
                predictions.append(decode_prediction(raw, means, scales)); losses.append(float(loss.cpu()))
        value = float(np.mean(losses)); row = {"step": step, "elapsed_seconds": time.monotonic() - started, "validation_loss": value,
            "metrics": metrics(validation, predictions), "training": train_stats}
        if value < best * .999:
            best, best_step, stale = value, step, 0
            torch_save(args.out / "best.pt", checkpoint_value(step))
            save(args.out / "best-validation-predictions.json", [{"example": e["id"], "prediction": p} for e, p in zip(validation, predictions)])
        elif step: stale += 1
        history.append(row); save(args.out / "history.json", history)
        print(json.dumps({k: row[k] for k in ("step", "elapsed_seconds", "validation_loss", "training")}), flush=True)
        model.train(); head.train(); decoder.train()
    evaluate(0)
    training_seconds = 0.; peak_allocated = peak_driver = 0; seen = defaultdict(int); decoder_updates = 0; totals = defaultdict(float)
    all_parameters = [*model.parameters(), *head.parameters(), *decoder.parameters()]
    for step in range(1, max_steps + 1):
        tick = time.monotonic(); opt.zero_grad(set_to_none=True)
        group = groups[rng.choice(sorted(groups))]; siblings = group[rng.choice(sorted(group))]
        examples = rng.sample(siblings, 2) if len(siblings) >= 2 else siblings * 2
        model.eval(); parent_output, parent_batch = context(examples[0]["parent"]); model.train()
        raw_predictions = []; losses = []; step_decoder = False
        for ex in examples:
            seen[ex["id"]] += 1
            raw = infer(ex, parent_output, True); raw_predictions.append(raw)
            loss, terms = target_loss(raw, ex, means, scales, device)
            for k, v in terms.items(): totals[k] += v / 2
            improving = [k for k in (0, 1) if ex["target"][k] is not None and ex["target"][k] < -1e-12]
            if ex["program"] and improving:
                objective = rng.choice(improving)
                memory = torch.cat((parent_output["node_embedding"], parent_output["group_embedding"]), dim=1).detach()
                mask = torch.cat((parent_batch["node_mask"], parent_batch["group_mask"]), dim=1)
                nll, tokens = decoder_adapter.score(decoder, memory, mask, objective, ex["program"])
                loss = loss + .1 * nll / tokens; totals["decoder_nll"] += float(nll.detach().cpu()) / tokens / 2
                step_decoder = True
            losses.append(loss)
        loss = torch.stack(losses).mean()
        if examples[0]["id"] != examples[1]["id"]:
            which = [k for k in range(5) if examples[0]["target"][k] is not None and examples[1]["target"][k] is not None and abs(examples[0]["target"][k] - examples[1]["target"][k]) > 1e-12]
            if which:
                direction = torch.tensor([float(examples[0]["target"][k] > examples[1]["target"][k]) for k in which], device=device)
                ranking = F.binary_cross_entropy_with_logits((raw_predictions[0] - raw_predictions[1])[0, which], direction)
                loss = loss + .25 * ranking; totals["ranking"] += float(ranking.detach().cpu())
        if not torch.isfinite(loss): raise FloatingPointError("Nonfinite PPA training loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(all_parameters, 1.)
        if not torch.isfinite(norm): raise FloatingPointError("Nonfinite model gradient")
        if any(p.grad is not None and p.grad.device.type != "mps" for p in all_parameters): raise ValueError("Training left MPS")
        opt.step(); decoder_updates += int(step_decoder); torch.mps.synchronize(); training_seconds += time.monotonic() - tick
        peak_allocated = max(peak_allocated, torch.mps.current_allocated_memory()); peak_driver = max(peak_driver, torch.mps.driver_allocated_memory())
        if step % 100 == 0:
            evaluate(step, {k: v / 100 for k, v in totals.items()}); totals.clear()
            torch_save(args.out / "latest.pt", {**checkpoint_value(step), "optimizer": opt.state_dict(), "python_rng": rng.getstate(), "torch_rng": torch.get_rng_state()})
            torch.mps.empty_cache()
            if step >= min_steps and stale >= 4: break
    final = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    decoder_final = {k: v.detach().cpu().clone() for k, v in decoder.state_dict().items()}
    changes = {k: float((initial[k] - final[k]).abs().max()) for k in initial if ".qkv." in k or ".ffn." in k}
    if not all(v > 0 for v in changes.values()): raise ValueError("Not all encoder blocks changed")
    save(args.out / "result.json", {**config, "status": "completed", "optimizer_updates": step, "decoder_optimizer_updates": decoder_updates,
        "best_step": best_step, "best_validation_loss": best, "history": ref(args.out / "history.json"), "best_checkpoint": ref(args.out / "best.pt"),
        "best_checkpoint_bytes": (args.out / "best.pt").stat().st_size, "initial_checkpoint": ref(args.out / "initial.pt"),
        "early_stopped": step < max_steps, "training_seconds": training_seconds, "total_seconds": time.monotonic() - started,
        "updates_per_second": step / training_seconds, "encoder_parameter_changes": _parameter_update(initial, final),
        "decoder_parameter_changes": _parameter_update(decoder_initial, decoder_final), "attention_ffn_max_changes": changes,
        "sampled_peak_mps_allocated_bytes": peak_allocated, "sampled_peak_mps_driver_bytes": peak_driver,
        "process_max_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, "visited_training_examples": dict(seen),
        "training_complete_graphs": True, "heldout_sha3_labels_read": False})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--arm", choices=["B", "C", "D"], required=True)
    p.add_argument("--seed", type=int, required=True); p.add_argument("--out", type=Path, required=True)
    main(p.parse_args())
