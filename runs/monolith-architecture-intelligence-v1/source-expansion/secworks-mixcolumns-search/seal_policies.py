"""Fit the strictly non-AES heads and seal the prospective decisions before any edited hardware is mapped."""
import argparse
import math
import os
import platform
import statistics
import sys
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "crc-partition-search"))
import torch
from edit_imitation import canonical, fit, prefix_features, select_targets
from score import (GraphTransformerConfig, HierarchicalGraphTransformer, OPERATOR_GROUPS, ROOT,
                   _universal_candidate, checked, condition, fingerprint, fit_gnn, head_from, inputs_for,
                   load_architecture_model, operator_counts, read, ref, rows, save, vector)
from monolith.architecture_extraction import extract_search_candidate
from run_v20_heldout_ranker import DECODER, ENCODER, embeddings
from validate_verified_v22 import audit

SEEDS = [11, 23, 37, 53, 71]
DATA = RUN / "dataset/verified-architecture-comparisons-v22"
SOURCE = RUN / "search/secworks-mixcolumns-source-v1/result.json"
CENSUS = RUN / "search/two-family-complete-menu-v1/result.json"
RANK = RUN / "training/ppa-ranker-v22-mps-v1"


def graph_inputs(raw, identity, metadata):
    p = raw["provenance"]
    path = Path(p["hierarchical_json"])
    if ref(path)["sha256"] != p["hierarchical_json_sha256"]:
        raise ValueError(f"Unpinned input hierarchy {identity}")
    view = _universal_candidate(raw, identity)
    view["provenance"].update(family=p["family"], parent_design=raw["source_top"], design_id=identity)
    view["condition"] = {"values": {}, "source": "Shared reference constraints are supplied to the ranking heads."}
    if view["measurement_labels"]:
        raise ValueError("Measured outcomes entered the encoder")
    counts = operator_counts(read(path)["modules"], raw["source_top"])
    return inputs_for(view, metadata), counts


def read_historical(case, family):
    physical = read(checked(case["physical_receipt"]))
    correct = physical["functional_pass"] and physical["timing_qualified"] if family == "uart" else physical["correct"] and physical["qualified"]
    if not correct or case["status"] != physical["status"] or case["status"] != "qualified":
        raise ValueError("Incomplete physical qualification")
    if physical["program"] != case["program"] or any(physical["metrics"][k] != case["metrics"][k] for k in ("area", "operating_period_ns")):
        raise ValueError("Program or measurement identity differs")
    graph = read(checked(case["graph"]))
    if graph["provenance"]["authentic_source"] or graph["training_eligible"] or graph["independent_architecture"]:
        raise ValueError("Incorrect generated graph tier")
    return graph


def predict(head, feature, policy, task, dev):
    model, cfg = head
    scaled = ((feature - cfg["scaler_center"].to(dev))/cfg["scaler_std"].to(dev)).clamp(-5, 5)*cfg["scaler_keep"].to(dev)
    ctx = feature.new_tensor(condition(task, policy, cfg["known_tasks"]))
    return model.scorer(torch.cat([scaled, ctx]).unsqueeze(0))[0].cpu().tolist()


def main(out):
    if platform.machine() != "arm64" or not torch.backends.mps.is_available():
        raise RuntimeError("The search requires native Apple Silicon MPS")
    dev = torch.device("mps")
    torch.ones(1, device=dev).sum().item()
    gate = audit(DATA)
    if gate != read(DATA/"quality-audit.json") or not gate["training_ready"] or len(gate["components"]) < 5:
        raise ValueError("The verified hardware-data gate is closed")
    source = read(SOURCE)
    if source["status"] != "complete_before_candidate_synthesis" or source["candidate_physical_evaluations"] != 0:
        raise ValueError("Unsealed source menu")
    previous = read(CENSUS)
    if previous["status"] != "complete":
        raise ValueError("Incomplete historical hardware census")
    out.mkdir(parents=True, exist_ok=False)
    table = rows(DATA/"comparisons.jsonl")
    fold = next(f for f in read(DATA/"splits.json")["folds"] if f["test_group"] == "aes")
    train = [r for r in table if r["comparison_id"] in fold["train"]]
    if len(train) != len(fold["train"]) or any("aes" in r["functional_task_group"].lower() or "secworks" in str(r["source_family_identity"]).lower() for r in train):
        raise ValueError("AES source crossed the supervised training boundary")
    original = next(r for r in table if any(c["candidate_id"] == "secworks_aes__aes128_encipher_rom" for c in r["candidates"]))
    parent = next(c for c in original["candidates"] if c["candidate_id"].endswith("_rom"))
    task = original["functional_task_group"]
    policy = read(checked(parent["timing"]["timing_receipt"]))["constraints"]
    legacy_file = ROOT / "runs/monolith-v0.3/architecture-checkpoints/latest.pt"
    rank_file = RANK / "aes-encoder_and_operators.pt"
    pins = [ref(f) for f in (legacy_file, ENCODER, DECODER, rank_file)]
    frozen = torch.load(ENCODER, map_location="cpu", weights_only=False)
    encoder = HierarchicalGraphTransformer(GraphTransformerConfig(**frozen["model_config"]))
    encoder.load_state_dict(frozen["model_state"], strict=True)
    encoder.eval().requires_grad_(False)
    trees, raw_aes, encoded, counts, info, training, targets = {}, {}, {}, {}, {}, {}, {}
    for family in ("crc", "uart"):
        family_data = previous["families"][family]
        cases = family_data["cases"]
        allowed_family = {"crc": "alexforencich_verilog_lfsr", "uart": "zipcpu_wbuart32"}[family]
        if len(cases) != {"crc": 28, "uart": 20}[family]:
            raise ValueError("Historical menu is incomplete")
        trees[family] = {}
        training[family] = {}
        for key, case in cases.items():
            identity = family + "-" + key
            raw = read_historical(case, family)
            if raw["provenance"]["family"] != allowed_family:
                raise ValueError("Unexpected imitation training family")
            encoded[identity], counts[identity] = graph_inputs(raw, identity, frozen["metadata"])
            trees[family][key] = canonical(family, case["program"])
            training[family][key] = {k: case[k] for k in ("program", "graph", "physical_receipt", "metrics", "collected")}
        targets[family] = select_targets(cases, family_data["incumbents"])
    target_path = out/"training-manifest.json"
    save(target_path, {"census": ref(CENSUS), "records": training, "targets": targets,
        "purpose": "Verified descendant imitation for a new held-out family", "independent_family_increment": 0,
        "source_pair_gate": ref(DATA/"quality-audit.json"), "source_pair_folds": ref(DATA/"splits.json")})
    trees["aes"] = {}
    for mask in range(16):
        key = str(mask)
        item = source["programs"][key]
        el = read(checked(item["elaboration"]))
        if checked(item["hierarchy"]) != Path(el["hierarchical_json"]) or read(checked(item["proof"]))["status"] != "proved":
            raise ValueError("Missing functional menu preflight")
        identity = "aes-" + key
        raw = extract_search_candidate({"design_id": identity, "family": parent["source_family"],
            "top": el["specification"]["top"], "source_repository": parent["repository"], "source_commit": parent["source_commit"],
            "license_spdx": parent["license_spdx"], "configuration_origin": "Typed column rewrite of the pinned encipher source"}, el)
        raw_aes[key] = raw
        encoded[identity], counts[identity] = graph_inputs(raw, identity, frozen["metadata"])
        graph_path = out/f"graph-{mask:02d}.json"
        save(graph_path, raw)
        info[key] = {"program": item["program"], "graph": ref(graph_path), "source": item["emitted_rtl"],
                     "input_tensor_sha256": fingerprint(encoded[identity]), "operators": counts[identity]}
        if mask:
            trees["aes"][key] = canonical("aes", item["program"])
    if info["0"]["input_tensor_sha256"] != read(RANK/"result.json")["graphs"][parent["candidate_id"]]["input_tensor_sha256"]:
        raise ValueError("Parent tensor differs from the held-out v22 calibration")
    cpu, ct = embeddings(encoder, encoded, torch.device("cpu"))
    gpu, mt = embeddings(encoder, encoded, dev)
    err = max((cpu[k]-gpu[k]).abs().max().item() for k in gpu)
    if err > .002:
        raise ValueError("CPU and MPS embeddings disagree")
    features = {k: torch.cat([v, v.new_tensor([math.log1p(counts[k][op]) for op in OPERATOR_GROUPS])]) for k,v in gpu.items()}
    groups = {f: prefix_features(scripts, {k:features[f+"-"+k] for k in scripts}) for f,scripts in trees.items()}
    imitation = out/"edit-imitation.pt"
    mass, traces, losses = fit(groups, trees, targets, dev, imitation)
    legacy, md = load_architecture_model(legacy_file, "mps")
    legacy.eval().requires_grad_(False)
    gp = fit_gnn(train, fold, legacy, md, dev, out)
    gnn, transformer = head_from(gp, dev), head_from(rank_file, dev)
    if gnn[1]["fold"] != fold or transformer[1]["fold"] != fold:
        raise ValueError("Mismatched supervised training fold")
    with torch.inference_mode():
        for key, record in info.items():
            identity = "aes-" + key
            gv = vector(raw_aes[key], counts[identity], legacy, md, dev)
            record["gnn"] = predict(gnn, gv, policy, task, dev)
            record["transformer"] = predict(transformer, features[identity].to(dev), policy, task, dev)
            record["imitation_probability"] = mass.get(key)
    domain = list(range(1,16))
    orders = {"algebra": [15,3,5,9], "operators": sorted(domain, key=lambda k: (info[str(k)]["operators"]["all_operators"], k))[:4],
              "imitation": sorted(domain, key=lambda k: (-mass[str(k)], k))[:4]}
    for label in ("gnn", "transformer"):
        parent_period_score = info["0"][label][1]
        orders[label] = sorted(domain, key=lambda k: (info[str(k)][label][1] < parent_period_score, -info[str(k)][label][0], k))[:4]
    if pins != [ref(f) for f in (legacy_file, ENCODER, DECODER, rank_file)]:
        raise ValueError("An existing checkpoint changed")
    vocab = read(RUN/"training/typed-edit-decoder-pilot/summary.json")["model"]["typed_operations"]
    save(out/"sealed.json", {"status": "policies_frozen_before_candidate_synthesis", "source_menu": ref(SOURCE),
        "source_protocol": source["protocol"], "policy_protocol": ref(HERE/"policy-protocol.md"),
        "drivers": [ref(f) for f in (Path(__file__), HERE/"edit_imitation.py", HERE.parent/"crc-partition-search/score.py")],
        "device": dev.type, "fallback": os.environ["PYTORCH_ENABLE_MPS_FALLBACK"], "frozen_models": pins,
        "training_manifest": ref(target_path), "gnn_head": ref(gp), "imitation_head": ref(imitation),
        "fold": fold, "fit_updates": {"gnn_head": gnn[1]["updates"], "imitation_head": 64, "encoder": 0, "matrix_decoder": 0},
        "v1_matrix_decoder_operations": vocab, "v1_direct_nonempty_script_coverage": 0,
        "cpu_mps_encoder_benchmark": {"graphs": len(encoded), "forward_passes_per_device": 3, "cpu_seconds": ct,
            "mps_seconds": mt, "cpu_median_seconds": statistics.median(ct), "mps_median_seconds": statistics.median(mt),
            "max_abs_error": err}, "imitation_loss": [losses[0],losses[-1]], "targets": targets, "prefixes": traces,
        "candidates": info, "orders": orders, "seeds": SEEDS, "budget": 4, "physical_evaluations_at_freeze": 0})
    print("sealed", orders, "targets", {f:v["targets"] for f,v in targets.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out.resolve())
