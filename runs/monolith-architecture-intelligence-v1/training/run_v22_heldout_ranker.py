"""Fit the prespecified small MPS ranking heads with frozen graph features and strict v22 group splits."""
import argparse
import os
import platform
import statistics
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
import torch
from build_n4_verified_v18 import checked, read, ref, rows, save
from build_secworks_verified_v22 import DEFAULT, PAIR, PROTOCOL, TIER
from graph_transformer import GraphTransformerConfig, HierarchicalGraphTransformer
from pairwise_architecture_ranker import OBJECTIVES
from run_v20_heldout_ranker import DECODER, ENCODER, SEED, STEPS, VARIANTS, embeddings, fit, graph_inputs, pairs, score
from runtime_device import resolve_training_device
from validate_verified_v20 import require
from validate_verified_v22 import audit


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    data, out = a.dataset.resolve(), a.out.resolve()
    require(platform.machine() == "arm64" and torch.backends.mps.is_available(), "Native Apple Silicon GPU unavailable")
    dev = resolve_training_device("mps")
    require(dev.type == "mps" and os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0", "Explicit native MPS required")
    gate = audit(data)
    require(gate == read(data / "quality-audit.json") and gate["training_ready"] and len(gate["components"]) >= 5,
            "Authentic cohort, proof, timing, split or device gate failed")
    out.mkdir(parents=True, exist_ok=False)
    frozen = [ref(ENCODER), ref(DECODER)]
    adapter = torch.load(ENCODER, map_location="cpu", weights_only=False)
    encoder = HierarchicalGraphTransformer(GraphTransformerConfig(**adapter["model_config"]))
    encoder.load_state_dict(adapter["model_state"], strict=True)
    encoder.eval().requires_grad_(False)
    table = [r for r in rows(data / "comparisons.jsonl") if r["provenance_tier"] == TIER and r["training_eligible"]]
    split = read(checked(read(data / "manifest.json")["split_manifest"]))
    inp, ops, graph_info = graph_inputs(table, adapter["metadata"])
    cpu, ct = embeddings(encoder, inp, torch.device("cpu"))
    gpu, mt = embeddings(encoder, inp, dev)
    err = max((cpu[k]-gpu[k]).abs().max().item() for k in gpu)
    require(err < .002 and len(inp) == 26 and len(table) == gate["authentic_pair_count"] == 13, "Preflight coverage")
    features = {"encoder": gpu, "operators": ops, "encoder_and_operators": {k: torch.cat([gpu[k], ops[k]]) for k in gpu}}
    data_pairs = pairs(table)
    require(data_pairs[PAIR]["direction"] == [-1, 1, 1, 0, 1], "Lost objective tie or tradeoff on AES")
    base = {"driver": ref(Path(__file__)), "fit_implementation": ref(Path(__file__).with_name("run_v20_heldout_ranker.py")),
            "protocol": ref(PROTOCOL), "data": ref(data / "manifest.json"), "quality_gate": ref(data / "quality-audit.json"),
            "frozen_checkpoints": frozen, "seed": SEED, "objectives": list(OBJECTIVES), "graphs": graph_info, "folds": {},
            "device": {"type": dev.type, "machine": platform.machine(), "available": True, "torch": str(torch.__version__), "mps_fallback": "0"},
            "encoder_benchmark": {"scope": "all 26 graphs, three warmed resident forward passes per device, synchronized",
                "cpu_seconds": ct, "mps_seconds": mt, "median_cpu_ms": statistics.median(ct)*1000, "median_mps_ms": statistics.median(mt)*1000,
                "cpu_threads": torch.get_num_threads(), "max_abs_error": err},
            "status": "in_progress", "optimizer_updates": 0, "encoder_optimizer_updates": 0, "typed_decoder_optimizer_updates": 0}
    for i, fold in enumerate(split["folds"]):
        test = fold["test_group"]
        base["folds"][test] = {}
        for variant in VARIANTS:
            base["folds"][test][variant] = fit(variant, features[variant], data_pairs, fold, dev, out, SEED+i)
            base["optimizer_updates"] += STEPS
            save(out / "result.json", base)
        print(test, "completed three fits", flush=True)
    predictions = {v: [x for group in base["folds"].values() for x in group[v]["test_predictions"]] for v in VARIANTS}
    simple, uniform = [], []
    for x in predictions["encoder_and_operators"]:
        a, b = data_pairs[x["pair"]]["ids"]
        diff = graph_info[b]["operator_counts"]["all_operators"] - graph_info[a]["operator_counts"]["all_operators"]
        simple.append({**x, "margin": [float(diff)] * len(OBJECTIVES)})
        uniform.append({**x, "margin": [0.0] * len(OBJECTIVES)})
    predictions.update(fewer_source_operators=simple, uniform_expectation=uniform)
    require(all(sorted(x["pair"] for x in p) == sorted(data_pairs) for p in predictions.values()) and frozen == [ref(ENCODER),ref(DECODER)],
            "Out-of-fold predictions or frozen checkpoint identity mismatch")
    base.update(status="complete_exploratory_ranking", baselines={"fewer_source_operators": simple, "uniform_expectation": uniform},
                out_of_fold={k: score(p) for k,p in predictions.items()},
                heldout_aes={k: score([x for x in p if x["pair"] == PAIR]) for k,p in predictions.items()},
                structurally_unseen_family_pairs={k: score([x for x in p if not gate["prior_structural_family_overlap_by_pair"][x["pair"]]])
                                                  for k,p in predictions.items()},
                trainable_head_checkpoints=len(VARIANTS)*len(split["folds"]), architecture_search_performed=False)
    save(out / "result.json", base)
    print({k: v["pooled"]["correct_including_half_credit"] for k,v in base["out_of_fold"].items()})
