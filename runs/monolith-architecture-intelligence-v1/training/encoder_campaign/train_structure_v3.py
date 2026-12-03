"""Real encoder optimization on authentic views, with a family-separated stopping set."""
import argparse
import copy
import json
import platform
import random
import resource
import time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from common import HERE, checked, read, ref, save, torch_save
from model_v3 import BASELINE, load_model, pack, masked_example, structure_loss, source
from train_graph_transformer import _parameter_update
from runtime_device import resolve_training_device


def main(args):
    device = resolve_training_device("mps")
    device_receipt = {"requested": "mps", "mps_built": torch.backends.mps.is_built(), "mps_available": torch.backends.mps.is_available(), "fallback": False}
    torch.set_num_threads(6)
    torch.manual_seed(args.seed); torch.mps.manual_seed(args.seed); np.random.seed(args.seed)
    rng = random.Random(args.seed)
    manifest = read(args.manifest)
    if manifest["status"] != "qualified_structure_only": raise ValueError("Structural gate closed")
    records = []
    for row in manifest["records"]:
        record = read(checked(row[args.representation]))
        record["split"] = row["split"]; record["campaign_family"] = row["family"]
        record["condition"] = {"values": {}}; record["measurement_labels"] = {}
        records.append(record)
    baseline = torch.load(BASELINE, map_location="cpu", weights_only=False)
    if args.representation == "old":
        metadata = baseline["metadata"]; model = load_model(baseline); transfer = {"all_original_tensors_preserved": True}
    else:
        metadata = source.fit_metadata(records, args.seed); model, transfer = source.transfer(baseline, metadata)
    # Transfer routines have fixed initialization seeds; restore this run's RNG.
    torch.manual_seed(args.seed); torch.mps.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=False)
    initial = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch_save(args.out / "initial.pt", pack(model, metadata, args.representation, stage="before_structural", seed=args.seed))
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=.01)
    by_family = defaultdict(list)
    for r in records:
        if r["split"] == "train": by_family[r["campaign_family"]].append(r)
    families = sorted(by_family)
    validation = [masked_example(r, metadata, args.representation, random.Random(901 + i))
                  for i, r in enumerate(records) if r["split"] == "validation"]
    if not validation: raise ValueError("No structural validation set")
    config = {"status": "running", "stage": "structural", "representation": args.representation, "seed": args.seed,
        "device": str(device), "device_receipt": device_receipt, "machine": platform.machine(), "torch": torch.__version__,
        "dataset": ref(args.manifest), "baseline": ref(BASELINE), "driver": ref(Path(__file__)), "model_code": ref(HERE / "model_v3.py"),
        "protocol": ref(HERE / "protocol.md"), "parameters": sum(p.numel() for p in model.parameters()), "transfer": transfer,
        "max_updates": args.updates, "min_updates": 500, "patience": 4, "validation_interval": 100,
        "learning_rate": 1e-4, "gradient_accumulation": 2, "structural_crop_limit": 256,
        "sampling": "uniform family, uniform authentic view; independent mask and hidden edges every visit",
        "validation_examples": len(validation), "known_limit": "Warm-start checkpoint has previously seen corpus families; validation is stopping evidence, not fresh generalization."}
    save(args.out / "config.json", config)
    started = time.monotonic(); peak_allocated = peak_driver = 0
    seen = defaultdict(int); history = []; best = float("inf"); best_step = stale = 0
    def evaluate(step, train_stats=None):
        nonlocal best, best_step, stale
        model.eval(); rows = []
        with torch.no_grad():
            for example in validation:
                loss, metrics = structure_loss(model, example, device); rows.append({**metrics, "loss": float(loss.cpu())})
        value = sum(r["loss"] for r in rows) / len(rows)
        result = {"step": step, "elapsed_seconds": time.monotonic() - started, "validation_loss": value,
            "validation_operation_loss": sum(r["operation_loss"] for r in rows) / len(rows),
            "validation_dependency_loss": sum(r["dependency_loss"] for r in rows) / len(rows),
            "validation_operation_accuracy": sum(r["operation_correct"] for r in rows) / max(1, sum(r["operation_count"] for r in rows)),
            "validation_dependency_accuracy": sum(r["dependency_correct"] for r in rows) / max(1, sum(r["dependency_count"] for r in rows)),
            "train": train_stats}
        improved = value < best * .999
        if improved:
            best, best_step, stale = value, step, 0
            torch_save(args.out / "best.pt", pack(model, metadata, args.representation, stage="structural", seed=args.seed, step=step, validation=result))
        elif step: stale += 1
        history.append(result)
        save(args.out / "history.json", history)
        print(json.dumps(result), flush=True)
        model.train()
    evaluate(0)
    totals = defaultdict(float); training_seconds = 0.
    for step in range(1, args.updates + 1):
        tick = time.monotonic(); opt.zero_grad(set_to_none=True)
        for _ in range(2):
            family = rng.choice(families); record = rng.choice(by_family[family]); seen[record["record_id"]] += 1
            example = masked_example(record, metadata, args.representation, rng)
            loss, metrics = structure_loss(model, example, device)
            if not torch.isfinite(loss): raise FloatingPointError("Nonfinite structural loss")
            (loss / 2).backward()
            for key, value in metrics.items(): totals[key] += value / 2
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        if not torch.isfinite(norm): raise FloatingPointError("Nonfinite encoder gradient")
        opt.step(); torch.mps.synchronize(); training_seconds += time.monotonic() - tick
        peak_allocated = max(peak_allocated, torch.mps.current_allocated_memory())
        peak_driver = max(peak_driver, torch.mps.driver_allocated_memory())
        if step % 100 == 0 or step == args.updates:
            evaluate(step, {k: v / (100 if step % 100 == 0 else step % 100) for k, v in totals.items()})
            totals.clear()
            torch_save(args.out / "latest.pt", pack(model, metadata, args.representation, stage="structural", seed=args.seed,
                step=step, optimizer_state=opt.state_dict(), python_rng=rng.getstate(), torch_rng=torch.get_rng_state()))
            if step >= 500 and stale >= 4: break
    final = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    delta = _parameter_update(initial, final)
    blocks = {k: float((initial[k] - final[k]).abs().max()) for k in initial if ".qkv." in k or ".ffn." in k}
    if not blocks or not all(v > 0 for v in blocks.values()): raise ValueError("Encoder blocks were not all optimized")
    save(args.out / "result.json", {**config, "status": "completed", "optimizer_updates": step, "best_step": best_step,
        "best_validation_loss": best, "history": ref(args.out / "history.json"), "best_checkpoint": ref(args.out / "best.pt"),
        "best_checkpoint_bytes": (args.out / "best.pt").stat().st_size, "initial_checkpoint": ref(args.out / "initial.pt"),
        "training_seconds": training_seconds, "total_seconds": time.monotonic() - started, "updates_per_second": step / training_seconds,
        "early_stopped": step < args.updates, "parameter_updates": delta, "attention_ffn_max_changes": blocks,
        "sampled_peak_mps_allocated_bytes": peak_allocated, "sampled_peak_mps_driver_bytes": peak_driver,
        "process_max_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, "visited_training_views": dict(seen),
        "peak_scope": "MPS allocation sampled after optimizer steps; driver cache included separately; process RSS is OS high-water mark"})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--representation", choices=["old", "source"], required=True)
    p.add_argument("--seed", type=int, required=True); p.add_argument("--updates", type=int, default=1000)
    main(p.parse_args())
