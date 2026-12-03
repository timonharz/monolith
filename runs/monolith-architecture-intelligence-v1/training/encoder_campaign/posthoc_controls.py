"""Attribution controls after the primary sealed search; never change its policies."""
import math
from pathlib import Path
import torch
from common import RUN, TRAIN, HERE, checked, read, ref, save
import sys
sys.path.insert(0, str(RUN / "source-expansion/sha3-theta-search"))
from model_v3 import load_model, encode
from sparse_source import compress, install, to_device
from transformer_prior_search import _universal_candidate
from train_ppa import PPAHead, decode_prediction
from seal_campaign import alternate
from analyze_campaign import hypervolume
from runtime_device import resolve_training_device


def main():
    device = resolve_training_device("mps"); torch.set_num_threads(6)
    out = RUN / "search/encoder-training-attribution-v1"; out.mkdir(parents=True, exist_ok=False)
    primary = read(RUN / "search/encoder-trained-matched-v1/result.json")
    seal = read(checked(primary["sealed_policies"]))
    previous = read(checked(seal["source_inputs"])); records = previous["records"]
    views = {k: read(checked(v["circuit"])) for k, v in records.items()}
    old = {k: _universal_candidate(read(checked(v["architecture"])), k) for k, v in records.items()}
    for r in old.values(): r["condition"] = {"values": {}}; r["measurement_labels"] = {}
    data = {int(k): v["evaluation"] for k, v in primary["evaluations"].items()}
    # Existing diagnostics only. A missing measurement remains missing; this
    # post-hoc control does not receive additional hardware evaluations.
    for p in (RUN / "search/sha3-theta-matched-v1/evaluations").glob("mask-*/result.json"):
        value = read(p)
        if value["status"] == "qualified": data[value["mask"]] = value
    results = {}; inputs = {}
    for seed in (11, 23, 37):
        results[str(seed)] = {}
        for arm in ("B", "C", "D", "D_without_new_pretraining"):
            path = TRAIN / f"encoder-ppa-mps-{'v2' if arm.startswith('D') else 'v1'}/{'D' if arm.startswith('D') else arm}-{seed}/initial.pt"
            state = torch.load(path, map_location="cpu", weights_only=False)
            encoder_value = state["encoder"]
            structural = None
            if arm == "D_without_new_pretraining":
                structural = TRAIN / f"encoder-structural-mps-v2/D-{seed}/initial.pt"
                encoder_value = torch.load(structural, map_location="cpu", weights_only=False)
            representation = state["config"]["representation"]
            model = load_model(encoder_value)
            if representation == "source": model = install(model)
            model.to(device).eval(); head = PPAHead().to(device).eval(); head.load_state_dict(state["head"])
            meta = encoder_value["metadata"]
            for key, view in (views if representation == "source" else old).items():
                if (representation, key) not in inputs:
                    batch = encode([view], meta, representation)
                    inputs[representation, key] = compress(batch) if representation == "source" else batch
            scores = {}
            with torch.no_grad():
                parent = model(to_device(inputs[representation, "0"], device))["graph_embedding"]
                for key in records:
                    value = model(to_device(inputs[representation, key], device))
                    z = value["proposal_embedding"] if representation == "source" else value["graph_embedding"]
                    raw = head(z - parent, torch.tensor([seal["parent_context"]], device=device), torch.tensor([views[key]["edit_condition"]["values"]], device=device))
                    scores[key] = decode_prediction(raw, torch.tensor(state["target_mean"]), torch.tensor(state["target_scale"]))
            choices = alternate(scores); missing = [k for k in choices if k not in data]
            results[str(seed)][arm] = {"checkpoint": ref(path), "structural_initial": ref(structural) if structural else None,
                "proposals": choices, "scores": scores, "unmeasured_choices": missing,
                "counterfactual_hypervolume": float(hypervolume(choices, data)) if not missing else None,
                "same_order_as_primary": choices == seal["initial_choices"][str(seed)].get(arm)}
            del model, head; torch.mps.empty_cache()
    ascending = sorted(range(1, 32), key=lambda k: (records[str(k)]["operators"]["all_operators"], k))
    descending = sorted(range(1, 32), key=lambda k: (-records[str(k)]["operators"]["all_operators"], k))
    both = []
    for i in range(4): both.append(next(k for k in (ascending if i % 2 == 0 else descending) if k not in both))
    save(out / "result.json", {"status": "completed_posthoc_attribution_only", "driver": ref(Path(__file__)),
        "primary_search": ref(RUN / "search/encoder-trained-matched-v1/result.json"), "seeds": results,
        "both_operator_count_extremes": {"proposals": both, "counterfactual_hypervolume": float(hypervolume(both, data)), "neural_model": False},
        "scope": "After-outcome attribution check. Initial checkpoints and a simple count-extremes heuristic were not primary prospective arms. No new training, policy changes or hardware evaluations; no independent win claim.",
        "new_optimizer_updates": 0, "new_hardware_evaluations": 0})


if __name__ == "__main__": main()
