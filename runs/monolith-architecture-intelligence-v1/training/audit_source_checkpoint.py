"""Check exact model capacity, preserved blocks and explicit checkpoint semantics."""
import argparse
from pathlib import Path
import torch
from build_n4_verified_v18 import read, ref, save
from wire_graph_transformer_v8 import load_checkpoint

HERE = Path(__file__).resolve().parent


def main(out):
    paths = {"old_encoder": HERE / "source-architecture-conditioned-pilot/checkpoint.pt",
             "typed_decoder": HERE / "typed-edit-decoder-pilot/checkpoint.pt",
             "source_encoder": HERE / "source-final-policies-mps-v1/all_development-encoder.pt",
             "head": HERE / "source-final-policies-mps-v1/source_transformer-11.pt"}
    data = {k: torch.load(p, map_location="cpu", weights_only=False) for k, p in paths.items()}
    current, old = data["source_encoder"], data["old_encoder"]
    model = load_checkpoint(current)
    dimensions = ("hidden", "heads", "feedforward", "node_layers", "group_layers")
    assert all(current["model_config"][k] == old["model_config"][k] for k in dimensions)
    copied = [k for k in old["model_state"] if k.startswith(("node_blocks.", "group_blocks."))]
    assert all(torch.equal(current["state_dict"][k], old["model_state"][k]) for k in copied)
    assert current["optimizer_updates"] == 0 and data["head"]["optimizer_updates"] == 32
    counts = {k: sum(t.numel() for t in d["state_dict" if k == "source_encoder" else "model_state"].values()) for k, d in data.items()}
    assert counts == {"old_encoder": 6042434, "typed_decoder": 2320131, "source_encoder": 6126905, "head": 8291}
    assert sum(p.numel() for p in model.parameters()) == counts["source_encoder"]
    assert len(current["semantic_features"]) == 194 and len(current["edit_features"]) == 16
    out.mkdir(parents=True, exist_ok=False)
    save(out / "result.json", {"status": "passed", "driver": ref(Path(__file__)),
        "checkpoints": {k: ref(p) for k, p in paths.items()}, "parameters": counts,
        "original_encoder_plus_decoder": counts["old_encoder"] + counts["typed_decoder"],
        "source_encoder_plus_original_decoder": counts["source_encoder"] + counts["typed_decoder"],
        "source_encoder_decoder_and_readout": counts["source_encoder"] + counts["typed_decoder"] + counts["head"],
        "principal_dimensions": {k: current["model_config"][k] for k in dimensions},
        "unchanged_transformer_block_tensors": copied, "strict_semantic_checkpoint_load": True,
        "semantic_feature_count": 194, "local_edit_feature_count": 16, "encoder_optimizer_updates": 0,
        "decoder_scope": "Preserved original matrix typed-edit decoder; not used to emit the SHA3 sharing grammar.",
        "operative_sha3_model": "Frozen source-aware encoder plus 8,291-parameter MPS-trained readout over valid typed candidates."})
    print("Checkpoint counts and", len(copied), "preserved Transformer tensors verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    main(a.out.resolve())
