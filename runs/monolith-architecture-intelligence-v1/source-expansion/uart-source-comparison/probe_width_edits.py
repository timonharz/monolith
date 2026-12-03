"""Check observability of legal prospective counter-width edits before hardware search."""
import argparse
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
import torch
from inputs import EDA, HERE, PIN, ROOT, UPSTREAM, checked, ref, save, source_pin, wrapper
from monolith.architecture_extraction import extract_observed_architecture
from monolith.architecture_learning import encode_architectures, load_architecture_model
from monolith.real_eda import elaborate_rtl

RUN = HERE.parents[1]
sys.path.insert(0, str(RUN / "training"))
from graph_ir import normalize_record
from graph_transformer import GraphTransformerConfig, HierarchicalGraphTransformer
from train_graph_transformer import _collate, _encode_record
from verified_pair_loader import OPERATOR_GROUPS, operator_counts
from pairwise_architecture_ranker import PairwiseArchitectureRanker

FAMILY = "zipcpu_wbuart32"
WIDTHS = tuple(range(4, 25))


def fingerprint(values):
    digest = hashlib.sha256()
    for name, value in sorted(values.items()):
        host = value.detach().contiguous().cpu()
        digest.update(name.encode())
        digest.update(str(tuple(host.shape)).encode())
        digest.update(host.numpy().tobytes())
    return digest.hexdigest()


def graph_for_width(folder, width, pin):
    if width not in WIDTHS:
        raise ValueError(f"Outside the eight-clocks-per-bit width domain: {width}")
    folder.mkdir()
    src = checked(pin["files"]["rtl/txuartlite.v"])
    top = "uart_lite"
    adapter = folder / (top + ".v")
    adapter.write_text(wrapper("lite").replace(".CLOCKS_PER_BAUD(8)", f".TIMING_BITS(5'd{width}),.CLOCKS_PER_BAUD(8)"))
    el = elaborate_rtl([src, adapter], top, folder / "elaboration", frontend="slang", tool_root=EDA.parent, timeout=60)
    if el["status"] != "complete":
        raise ValueError("Parameter specialization failed elaboration")
    h = Path(el["hierarchical_json"])
    # Authentic source bytes and a separately identified argument-only wrapper.
    # The machine-selected configuration is never admitted as an original design.
    desc = {"design_id": "prospective_uart_width_" + str(width), "top": top, "family": FAMILY,
            "hierarchical_json": str(h), "source_commit": PIN, "source_repository": pin["repository"],
            "license_spdx": pin["license_spdx"], "source_files": [{"path": str(src), "sha256": ref(src)["sha256"]}],
            "authentic_source": True, "augmentation": False, "training_eligible": False, "ai_generated_by_monolith": True,
            "configuration_origin": f"generated, inference-only parameter TIMING_BITS={width} in separately pinned wrapper"}
    raw = extract_observed_architecture(desc)
    rec = normalize_record(raw, str(h.relative_to(ROOT)), split_override="test", admitted_source_families=frozenset({FAMILY}))
    raw.update(independent_architecture=False, sample_kind="source_parameter_search_candidate", training_eligible=False)
    rec.update(split="inference")
    rec["admission"].update(training_eligible=False, quality_tier="source_parameter_search_candidate", inference_only=True)
    rec["provenance"].update(configuration_origin=desc["configuration_origin"], independent_architecture=False)
    if rec["measurement_labels"] or rec["condition"]["values"]:
        raise ValueError("Measurements in prospective features")
    modules = json.loads(h.read_text())["modules"]
    counts = operator_counts(modules, top)
    save(folder / "architecture.json", raw)
    save(folder / "model-view.json", rec)
    return raw, rec, counts, {"source": ref(src), "wrapper": ref(adapter), "hierarchy": ref(h),
                              "architecture": ref(folder / "architecture.json"), "model_view": ref(folder / "model-view.json"),
                              "elaboration": ref(folder / "elaboration/result.json")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if platform.machine() != "arm64" or not torch.backends.mps.is_available():
        raise RuntimeError("Native MPS unavailable for the model-observability check")
    dev = torch.device("mps")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    pin = source_pin()
    encoder_file = RUN / "training/source-architecture-conditioned-pilot/checkpoint.pt"
    gnn_file = ROOT / "runs/monolith-v0.3/architecture-checkpoints/latest.pt"
    head_file = RUN / "training/ppa-ranker-v20-mps-v2/uart-encoder_and_operators.pt"
    gnn, gnn_saved = load_architecture_model(gnn_file, "mps")
    frozen = torch.load(encoder_file, map_location="cpu", weights_only=False)
    enc = HierarchicalGraphTransformer(GraphTransformerConfig(**frozen["model_config"]))
    enc.load_state_dict(frozen["model_state"], strict=True)
    enc.to(dev).eval()
    head_data = torch.load(head_file, map_location="cpu", weights_only=False)
    if head_data["fold"]["test_group"] != "uart" or head_data["encoder"] != ref(encoder_file):
        raise ValueError("Wrong pretrained ranker")
    head = PairwiseArchitectureRanker(head_data["graph_dim"], head_data["context_dim"], hidden_dim=head_data["hidden_dim"])
    head.load_state_dict(head_data["state_dict"], strict=True)
    head.to(dev).eval()
    canonical = json.loads((HERE.parent / "uart-qualification-v1/lite/timing.json").read_text())["constraints"]
    import math
    context = torch.tensor([0.0]*len(head_data["known_tasks"]) + [1.0] +
                           [math.log1p(canonical[n]) for n in head_data["reference_timing_fields"]], device=dev)
    report = {"driver": ref(Path(__file__)), "upstream_commit": PIN, "encoders": [ref(encoder_file), ref(gnn_file)],
              "held_out_head": ref(head_file), "domain": list(WIDTHS), "default_width": 24, "candidates": {},
              "data_used": "pinned source, declared width and common reference timing policy only",
              "native_synthesis_or_performance_evaluations": 0, "optimizer_updates": 0}
    for width in WIDTHS:
        raw, view, counts, sources = graph_for_width(out / ("width-" + str(width)), width, pin)
        t = _collate([_encode_record(view, frozen["metadata"])], frozen["metadata"])
        t = {n: v for n, v in t.items() if n not in {"target_kind", "target_features", "mask_targets", "target_feature_mask"}}
        g = encode_architectures([raw], gnn_saved)
        keys = ("types", "features", "mask", "adjacency", "edge_types", "edge_width", "membership",
                "group_types", "group_mask", "group_adjacency", "condition")
        gg = {k: g[k].to(dev) for k in keys}
        with torch.inference_mode():
            e = enc({k: v.to(dev) for k, v in t.items()})["graph_embedding"][0]
            prior = gnn.encode(gg, sample=False)["global_mean"][0]
            s = e.new_tensor([math.log1p(counts[k]) for k in OPERATOR_GROUPS])
            parts = torch.cat([e, s])
            standard = ((parts-head_data["scaler_center"].to(dev))/head_data["scaler_std"].to(dev)).clamp(-5, 5)
            standard *= head_data["scaler_keep"].to(dev)
            score = head.scorer(torch.cat([standard, context]).unsqueeze(0))[0]
        report["candidates"][str(width)] = {**sources, "operator_counts": counts,
          "gnn_input_sha256": fingerprint({k: g[k] for k in keys}), "gnn_embedding_sha256": fingerprint({"z": prior}),
          "transformer_input_sha256": fingerprint(t), "transformer_embedding_sha256": fingerprint({"e": e}),
          "normalized_ranker_input_sha256": fingerprint({"x": standard}), "objective_scores": score.cpu().tolist()}
        save(out / "result.json", report)
    for field in ("gnn_input_sha256", "gnn_embedding_sha256", "transformer_input_sha256", "transformer_embedding_sha256",
                  "normalized_ranker_input_sha256"):
        report["distinct_" + field.removesuffix("_sha256")] = len({v[field] for v in report["candidates"].values()})
    report["distinct_source_operator_vectors"] = len({tuple(v["operator_counts"][k] for k in OPERATOR_GROUPS)
                                                     for v in report["candidates"].values()})
    report.update(status="complete", classification="representation-only; zero physical search outcomes")
    save(out / "result.json", report)
    print({k: v for k, v in report.items() if k.startswith("distinct_")})


if __name__ == "__main__":
    main()
