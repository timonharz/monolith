"""One discarded MPS head replay plus CPU/MPS inference checks for the portable runner."""
import argparse
import os
from pathlib import Path
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
import torch
from build_n4_verified_v18 import checked, read, ref, save
from run_source_aware_ranking_v3 import fit_head, run_encoder
from runtime_device import resolve_training_device
from wire_graph_transformer_v8 import encode, load_checkpoint

HERE = Path(__file__).resolve().parent
RUN = HERE.parent


def main(out):
    dev = resolve_training_device("mps")
    sealed = RUN / "search/sha3-theta-policies-v1/sealed.json"
    seal_before = ref(sealed)
    feature_path = HERE / "source-aware-ranking-mps-v2/features.pt"
    features = torch.load(feature_path, map_location="cpu", weights_only=False)
    manifest = read(checked(features["manifest"]))
    fold = next(f for f in manifest["folds"] if f["test_group"] == "aes")
    train = [e for e in manifest["examples"] if e["component"] in fold["train_groups"]]
    test = [e for e in manifest["examples"] if e["component"] == "aes"]
    state, predictions, losses, seconds = fit_head(train, test, features["vectors"]["aes"]["source_transformer"], 11, dev)
    old = read(HERE / "source-aware-ranking-mps-v2/result.json")
    prior = {p["example"]: p["prediction"] for p in old["predictions"] if p["fold"] == "aes" and p["arm"] == "source_transformer" and p["seed"] == 11}
    error = max(abs(x - y) for e, pred in zip(test, predictions) for x, y in zip(pred, prior[e["id"]]))
    assert error < 1e-6
    cp = HERE / "source-final-policies-mps-v1/all_development-encoder.pt"
    ck = torch.load(cp, map_location="cpu", weights_only=False)
    index = read(checked(ck["index"]))
    graph = index["graphs"]["secworks_aes__aes128_encipher_rom"]["graph"]
    batch = encode([read(checked(graph))], ck["metadata"])
    model = load_checkpoint(ck).eval().requires_grad_(False)
    cpu, _ = run_encoder(model, batch, torch.device("cpu"), ["graph_embedding"])
    mps, _ = run_encoder(model.to(dev), batch, dev, ["graph_embedding"])
    inference_error = (cpu["graph_embedding"] - mps["graph_embedding"]).abs().max().item()
    assert inference_error < 2e-5 and ref(sealed) == seal_before
    cuda_available = torch.cuda.is_available()
    if not cuda_available:
        try:
            resolve_training_device("cuda")
        except RuntimeError:
            pass
        else:
            raise AssertionError("Unavailable CUDA fell back")
    out.mkdir(parents=True, exist_ok=False)
    torch.save(state, out / "discarded-head.pt")
    save(out / "result.json", {"status": "passed", "driver": ref(Path(__file__)),
        "runner": ref(HERE / "run_source_aware_ranking_v3.py"), "feature_cache": ref(feature_path),
        "device": str(dev), "fallback": os.environ["PYTORCH_ENABLE_MPS_FALLBACK"],
        "diagnostic_updates": 32, "policy_updates": 0, "elapsed_training_seconds": seconds,
        "maximum_prediction_difference": error, "cpu_mps_inference_error": inference_error,
        "discarded_checkpoint": ref(out / "discarded-head.pt"), "cuda_available": cuda_available,
        "cuda_hardware_tested": False, "unavailable_cuda_rejected": not cuda_available,
        "sealed_policies_unchanged": seal_before, "heldout_performance_values_read": 0})
    print("Portable runner MPS parity", error, "CPU/MPS inference", inference_error, "; CUDA hardware unavailable", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    main(a.out.resolve())
