"""Freeze trained source-menu predictions before the evaluation process reads candidate PPA."""
import math
import random
from pathlib import Path
import torch
from common import RUN, TRAIN, HERE, checked, read, ref, save, torch_save
from model_v3 import BASELINE, load_model, encode
from sparse_source import compress, install, to_device
from train_ppa import PPAHead, decode_prediction
from transformer_prior_search import _universal_candidate
from run_source_aware_ranking_v3 import Head as OriginalHead
from typed_edit_decoder import TypedEditDecoder
import decoder_adapter

SEEDS = (11, 23, 37)


def alternate(scores, maximize=False):
    result = []
    for slot in range(4):
        objective = slot % 2
        def rank(k):
            value = scores[str(k)][objective]
            # Do not let sub-micro numerical noise manufacture ordering power.
            return (round((-value if maximize else value), 6), k)
        result.append(min([k for k in range(1, 32) if k not in result], key=rank))
    return result


def original_prediction(checkpoint, vector, constraints):
    model = OriginalHead(); model.load_state_dict(checkpoint["model_state"]); model.eval()
    x = torch.cat((vector.double(), torch.tensor(constraints, dtype=torch.float64)))
    x = (((x - checkpoint["center"]) / checkpoint["scale"]).clamp(-5, 5) * checkpoint["keep"]).float()
    with torch.no_grad(): value = model(x[None])[0]
    y = value[:2].double() * checkpoint["target_scale"] + checkpoint["target_mean"]
    return [*y.tolist(), float(value[2].sigmoid())]


def main():
    out = RUN / "search/encoder-trained-policies-v1"; out.mkdir(parents=True, exist_ok=False)
    previous_path = RUN / "search/sha3-theta-policies-v1/sealed.json"; previous = read(previous_path)
    parent_path = RUN / "search/sha3-theta-matched-v1/parent-qualified-v4/result.json"
    parent = read(parent_path)
    if parent["status"] != "qualified": raise ValueError("Common parent is unqualified")
    constraints = [math.log(parent["metrics"][k]) for k in ("area", "operating_period_ns")]
    # Source graph records contain no candidate PPA. Their historical prediction
    # scores are not used to select trained checkpoints or improve their orders.
    records = previous["records"]
    source_views = {k: read(checked(r["circuit"])) for k, r in records.items()}
    old_views = {k: _universal_candidate(read(checked(r["architecture"])), "source-menu-" + k) for k, r in records.items()}
    for r in old_views.values(): r["condition"] = {"values": {}}; r["measurement_labels"] = {}
    inputs = {}; checkpoints = {}; scores = {}; selections = {}; validations = {}
    torch.set_num_threads(6)
    # CPU inference is selected here only if the isolated benchmark supports it.
    benchmark = read(TRAIN / "encoder-backend-preflight-v1/result.json")
    decoder_selection_path = TRAIN / "encoder-decoder-selection-v1/result.json"
    decoder_selection = read(decoder_selection_path)
    if decoder_selection["status"] != "selected_without_sha3_candidate_labels": raise ValueError("Decoder selection is not frozen")
    device = "cpu" if benchmark["backends"]["cpu"]["inference_median"] <= benchmark["backends"]["mps"]["inference_median"] else "mps"
    for seed in SEEDS:
        scores[str(seed)] = {}; selections[str(seed)] = {}; checkpoints[str(seed)] = {}; validations[str(seed)] = {}
        for arm in ("B", "C", "D"):
            result_path = TRAIN / f"encoder-ppa-mps-{'v2' if arm == 'D' else 'v1'}/{arm}-{seed}/result.json"; result = read(result_path)
            if result["status"] != "completed": raise ValueError("Training incomplete")
            cp = checked(result["best_checkpoint"]); state = torch.load(cp, map_location="cpu", weights_only=False)
            model = load_model(state["encoder"])
            representation = state["config"]["representation"]
            if representation == "source": model = install(model)
            model.to(device).eval(); head = PPAHead().to(device).eval(); head.load_state_dict(state["head"])
            decoder = TypedEditDecoder(**state["decoder_config"]).to(device).eval(); decoder.load_state_dict(state["decoder"])
            decoder_model = None
            if arm == "D":
                chosen = decoder_selection["seeds"][str(seed)]["selected"]["checkpoint"]
                decoder_state = torch.load(checked(chosen), map_location="cpu", weights_only=False)
                decoder.load_state_dict(decoder_state["decoder"])
                decoder_model = install(load_model(decoder_state["encoder"])).to(device).eval()
                checkpoints[str(seed)]["D_decoder"] = chosen
            meta = state["encoder"]["metadata"]; batches = {}
            for key, view in (source_views if representation == "source" else old_views).items():
                cache_key = (representation, key)
                if cache_key not in inputs:
                    batch = encode([view], meta, representation)
                    inputs[cache_key] = compress(batch) if representation == "source" else batch
                batches[key] = inputs[cache_key]
            scores[str(seed)][arm] = {}; decoder_scores = {}
            with torch.no_grad():
                parent_batch = to_device(batches["0"], device); reference = model(parent_batch)
                memory = torch.cat((reference["node_embedding"], reference["group_embedding"]), dim=1)
                mask = torch.cat((parent_batch["node_mask"], parent_batch["group_mask"]), dim=1)
                if decoder_model is not None:
                    decoder_reference = decoder_model(parent_batch)
                    memory = torch.cat((decoder_reference["node_embedding"], decoder_reference["group_embedding"]), dim=1)
                for key in sorted(records, key=int):
                    value = model(to_device(batches[key], device))
                    embedding = value["proposal_embedding"] if representation == "source" else value["graph_embedding"]
                    edits = source_views[key]["edit_condition"]["values"]
                    prediction = head(embedding - reference["graph_embedding"], torch.tensor([constraints], device=device), torch.tensor([edits], device=device))
                    scores[str(seed)][arm][key] = decode_prediction(prediction, torch.tensor(state["target_mean"]), torch.tensor(state["target_scale"]))
                    if arm == "D" and key != "0":
                        decoder_scores[key] = [-float(decoder_adapter.score(decoder, memory, mask, objective, records[key]["program"], "sha3")[0].cpu()) for objective in (0, 1)]
            selections[str(seed)][arm] = alternate(scores[str(seed)][arm])
            if arm == "D":
                scores[str(seed)]["D_decoder"] = decoder_scores
                selections[str(seed)]["D_decoder"] = alternate(decoder_scores, True)
            checkpoints[str(seed)][arm] = ref(cp); validations[str(seed)][arm] = {"result": ref(result_path), "best_step": result["best_step"], "validation_loss": result["best_validation_loss"]}
            del model, head, decoder, decoder_model, batches
            if device == "mps": torch.mps.empty_cache()
        # A and GNN remain frozen historical models, including their original readouts.
        vectors = torch.load(checked(previous["vectors"]), map_location="cpu", weights_only=False)["vectors"]
        for arm, name in (("A", "old_transformer"), ("gnn", "gnn_and_counts")):
            path = TRAIN / f"source-final-policies-mps-v1/{name}-{seed}.pt"
            ck = torch.load(path, map_location="cpu", weights_only=False)
            scores[str(seed)][arm] = {k: original_prediction(ck, v - vectors[name]["0"], constraints) for k, v in vectors[name].items()}
            selections[str(seed)][arm] = alternate(scores[str(seed)][arm]); checkpoints[str(seed)][arm] = ref(path)
        for name, field in (("operators", "operators"), ("logic_cost", "logic_cost")):
            choices = sorted(range(1, 32), key=lambda k: (records[str(k)][field]["all_operators"] if name == "operators" else records[str(k)][field], k))
            selections[str(seed)][name] = choices[:4]
        selections[str(seed)]["uniform"] = random.Random(seed).sample(list(range(1, 32)), 4)
        selections[str(seed)]["evolutionary_initial"] = random.Random(seed + 1000).sample(list(range(1, 32)), 2)
        print("Sealed trained source choices", seed, selections[str(seed)], flush=True)
    save(out / "sealed.json", {"status": "sealed_before_physical_evaluation", "scope": "label-held-out development diagnostic; prior SHA3 results previously inspected",
        "driver": ref(Path(__file__)), "protocol": ref(HERE / "search_protocol.md"), "source_menu": previous["source_menu"],
        "source_inputs": ref(previous_path), "parent": ref(parent_path), "parent_context": constraints, "checkpoints": checkpoints,
        "validation_selections": validations, "scores": scores, "initial_choices": selections, "raw_slots_per_arm_seed": 4,
        "decoder_validation_selection": ref(decoder_selection_path),
        "seeds": list(SEEDS), "device": device, "backend_selection": ref(TRAIN / "encoder-backend-preflight-v1/result.json"),
        "new_campaign_candidate_ppa_reads": 0, "fresh_unseen_family": False, "candidate_performance_used_for_training_or_selection": False})


if __name__ == "__main__": main()
