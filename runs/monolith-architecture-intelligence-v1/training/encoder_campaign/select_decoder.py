"""Select trained decoder checkpoints by held-out UART edit likelihood, before SHA3 labels."""
from pathlib import Path
import torch
from common import RUN, TRAIN, HERE, checked, read, ref, save
from model_v3 import load_model
from sparse_source import install, to_device
from typed_edit_decoder import TypedEditDecoder
from decoder_adapter import score
from runtime_device import resolve_training_device


def main():
    device = resolve_training_device("mps"); torch.set_num_threads(6)
    out = TRAIN / "encoder-decoder-selection-v1"; out.mkdir(parents=True, exist_ok=False)
    manifest = read(RUN / "dataset/encoder-ppa-training-v2/manifest.json")
    cache = read(TRAIN / "encoder-ppa-batches-v1/manifest.json")
    examples = [e for e in manifest["examples"] if e["split"] == "validation" and e["program"]]
    results = {}
    for seed in (11, 23, 37):
        root = TRAIN / f"encoder-ppa-mps-v2/D-{seed}"
        candidates = []; seen = set()
        for name in ("initial.pt", "best.pt", "latest.pt"):
            path = root / name; state = torch.load(path, map_location="cpu", weights_only=False)
            if state["step"] in seen: continue
            seen.add(state["step"])
            model = install(load_model(state["encoder"])).to(device).eval()
            decoder = TypedEditDecoder(**state["decoder_config"]).to(device).eval(); decoder.load_state_dict(state["decoder"])
            parent_outputs = {}; rows = []
            with torch.no_grad():
                for e in examples:
                    key = e["parent"]
                    if key not in parent_outputs:
                        batch = to_device(torch.load(checked(cache["graphs"][key]["source"]), map_location="cpu", weights_only=False), device)
                        v = model(batch)
                        parent_outputs[key] = (torch.cat((v["node_embedding"], v["group_embedding"]), 1), torch.cat((batch["node_mask"], batch["group_mask"]), 1))
                    memory, mask = parent_outputs[key]
                    for objective in (0, 1):
                        if e["target"][objective] < -1e-12:
                            nll, count = score(decoder, memory, mask, objective, e["program"])
                            rows.append({"example": e["id"], "objective": objective, "normalized_nll": float(nll.cpu()) / count})
            if not rows: raise ValueError("No decoder validation outcomes")
            candidates.append({"checkpoint": ref(path), "step": state["step"], "mean_validation_nll": sum(r["normalized_nll"] for r in rows) / len(rows),
                "trained_eligible": state["step"] > 0, "rows": rows})
            del model, decoder, parent_outputs; torch.mps.empty_cache()
        eligible = [r for r in candidates if r["trained_eligible"]]
        selected = min(eligible, key=lambda r: (r["mean_validation_nll"], r["step"]))
        results[str(seed)] = {"candidates": candidates, "selected": selected}
    save(out / "result.json", {"status": "selected_without_sha3_candidate_labels", "driver": ref(Path(__file__)),
        "dataset": ref(RUN / "dataset/encoder-ppa-training-v2/manifest.json"), "seeds": results,
        "policy": "Lowest UART successful-edit NLL among saved trained checkpoints; initial decoder reported as an untrained diagnostic control. PPA head uses its independently selected checkpoint.",
        "new_optimizer_updates": 0, "sha3_candidate_labels_read": False})


if __name__ == "__main__": main()
