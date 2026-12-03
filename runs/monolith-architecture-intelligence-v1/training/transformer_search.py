"""Bounded Graph-Transformer-guided edits on a real held-out RTL cut.

This pilot deliberately uses the existing deterministic, interface-preserving
RTLIL edit grammar. It is a verified local-circuit search, not a claim that the
model has invented a complete processor architecture.
"""
from __future__ import annotations

from collections import Counter
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(HERE))
from graph_ir import normalize_record  # noqa: E402
from graph_transformer import GraphTransformerConfig, HierarchicalGraphTransformer  # noqa: E402
from train_graph_transformer import _collate, _encode_record, _sha, _write  # noqa: E402


def _read(path):
    return json.loads(Path(path).read_text())


def _jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows))
    temporary.replace(path)


def _choice(rng, choices, scores):
    usable = [(choice, float(score)) for choice, score in zip(choices, scores) if math.isfinite(float(score))]
    if not usable:
        return rng.choice(choices), "uniform_fallback_no_train_vocab_score"
    maximum = max(score for _, score in usable)
    weights = [math.exp(max(-80.0, score - maximum)) for _, score in usable]
    return rng.choices([item[0] for item in usable], weights=weights, k=1)[0], "transformer_node_kind_logits"


def _load_models(checkpoint, device):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = GraphTransformerConfig(**saved["model_config"])
    metadata = saved["metadata"]
    trained = HierarchicalGraphTransformer(config).to(device)
    trained.load_state_dict(saved["model_state"])
    trained.eval()
    initial_data = torch.load(Path(checkpoint).with_name("initial.pt"), map_location="cpu", weights_only=False)
    untrained = HierarchicalGraphTransformer(config).to(device)
    untrained.load_state_dict(initial_data["model_state"])
    untrained.eval()
    return {"trained": trained, "untrained": untrained}, metadata, config


def _scores_for_sites(model, encoded, metadata, sites, device):
    scores = {}
    kind_vocab = metadata["node_kinds"]
    node_index = {node["id"]: i for i, node in enumerate(encoded["record"]["nodes"])}
    for action in sites:
        position = node_index[str(action["node_id"])]
        tensors = _collate([encoded], metadata, [{position}])
        inputs = {key: value.to(device) for key, value in tensors.items()
                  if key not in {"target_kind", "target_features", "mask_targets", "target_feature_mask"}}
        with torch.no_grad():
            logits = model(inputs)["node_kind_logits"][0, position].cpu()
        scores[str(action["node_id"])] = [
            float(logits[kind_vocab[f"rtl:{choice}"]]) if f"rtl:{choice}" in kind_vocab else -math.inf
            for choice in action["choices"]
        ]
    return scores


def _propose(netlist, view, encoded, model_map, metadata, methods, budget, seed, device):
    from monolith.real_candidates import apply_edit, circuit_digest, edit_actions

    source_types = {name.removeprefix("rtl:") for name in metadata["node_kinds"] if name.startswith("rtl:")}
    actions = [action for action in edit_actions(netlist, view, source_types)
               if action["kind"] == "cell_type" and len(action["choices"]) >= 2]
    if not actions:
        raise RuntimeError("The held-out authentic RTL cut has no decoder-qualified cell-type edit sites")
    score_tables = {name: _scores_for_sites(model_map[name], encoded, metadata, actions, device)
                    for name in ("trained", "untrained")}
    rows = []
    for method in methods:
        context_rng = random.Random(seed + 117)
        choice_rng = random.Random(seed + 1009 * (methods.index(method) + 1))
        original_digest = circuit_digest(netlist)
        for proposal in range(1, budget + 1):
            action = context_rng.choice(actions)
            if method == "random_mutation":
                replacement = choice_rng.choice(action["choices"])
                score_mode = "uniform_compatible_type_mutation"
            else:
                control = "trained" if method == "transformer" else "untrained"
                raw_scores = score_tables[control][str(action["node_id"])]
                replacement, score_mode = _choice(choice_rng, action["choices"], raw_scores)
            edit = {"kind": "cell_type", "cell": action["cell"], "node_id": action["node_id"],
                    "original_type": netlist["modules"][view["source_module"]]["cells"][action["cell"]]["type"],
                    "replacement_type": replacement}
            candidate = apply_edit(netlist, view["source_module"], edit)
            digest = circuit_digest(candidate)
            rows.append({"proposal": proposal, "method": method, "seed": seed,
                         "provenance_class": "model_generated" if method == "transformer" else "control_generated",
                         "source_family": "serv", "source_module": view["source_module"],
                         "target_view_id": view["view_id"], "original_circuit_digest": original_digest,
                         "candidate_circuit_digest": digest, "changed": digest != original_digest,
                         "edit": edit, "score_mode": score_mode,
                         "replacement_scores": {choice: (score if math.isfinite(score) else None)
                             for choice, score in zip(action["choices"],
                                 score_tables["trained" if method == "transformer" else "untrained"]
                                 .get(str(action["node_id"]), []))} if method != "random_mutation" else {},
                         "candidate_netlist": candidate,
                         "novelty_scope": "Distinct cell-level mutation relative to this authentic source cut; not a new processor architecture."})
    return rows


def _evaluate(candidate, digest, reference_json, run_dir, liberty, *, timeout, seed):
    from monolith import real_eda
    from monolith.real_candidates import _renamed, _testbench
    from monolith.real_timing import run_static_timing

    directory = Path(run_dir) / "evaluations" / digest
    directory.mkdir(parents=True, exist_ok=True)
    candidate_json = directory / "candidate.json"
    payload = json.dumps(candidate, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if candidate_json.exists() and candidate_json.read_text() != payload:
        raise ValueError("A preserved candidate artifact differs for the same circuit digest")
    if not candidate_json.exists():
        candidate_json.write_text(payload)

    exported = real_eda.export_rtl(candidate_json, "monolith_region", directory / "candidate-export",
                                   timeout=timeout, resume=True)
    if exported.get("status") != "complete":
        return {"status": "rtl_export_failed", "export": exported}
    formal = real_eda.verify_equivalence(
        reference_top="monolith_region", candidate_top="monolith_region",
        reference_json=reference_json, candidate_json=candidate_json,
        run_dir=directory / "formal", timeout=timeout, resume=True)
    result = {"status": "evaluated", "candidate_json": str(candidate_json),
              "candidate_rtl": exported.get("rtl_path"), "export": exported, "formal": formal,
              "functional_passed": formal.get("equivalent") is True,
              "synthesis": None, "timing": None, "simulation": None}
    if formal.get("equivalent") is not True:
        result["status"] = "formal_rejected" if formal.get("equivalent") is False else "formal_unproven"
        return result

    reference = _read(reference_json)
    gold_json = directory / "gold-renamed.json"
    gate_json = directory / "gate-renamed.json"
    for path, value in ((gold_json, _renamed(reference, "_gold")),
                        (gate_json, _renamed(candidate, "_gate"))):
        text = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
        if path.exists() and path.read_text() != text:
            raise ValueError("Renamed simulation input changed")
        if not path.exists():
            path.write_text(text)
    gold_export = real_eda.export_rtl(gold_json, "monolith_region_gold", directory / "gold-export",
                                     timeout=timeout, resume=True)
    gate_export = real_eda.export_rtl(gate_json, "monolith_region_gate", directory / "gate-export",
                                     timeout=timeout, resume=True)
    if gold_export.get("status") != "complete" or gate_export.get("status") != "complete":
        result["status"] = "verified_simulation_export_failed"
        return result
    tb_path = directory / "equivalence_tb.v"
    tb_text = _testbench(reference["modules"]["monolith_region"], "monolith_region_gold",
                         "monolith_region_gate", seed=seed, vectors=64)
    if tb_path.exists() and tb_path.read_text() != tb_text:
        raise ValueError("Simulation vector protocol changed")
    if not tb_path.exists():
        tb_path.write_text(tb_text)
    simulation = real_eda.simulate_iverilog(
        [gold_export["rtl_path"], gate_export["rtl_path"], tb_path], "monolith_tb",
        directory / "simulation", expected_marker="MONOLITH_SIM_PASS", timeout=timeout, resume=True)
    result["simulation"] = simulation
    result["independent_simulation_passed"] = simulation.get("simulation_passed") is True

    synthesis = real_eda.synthesize_rtl([], "monolith_region", directory / "synthesis",
                                        netlist_json=candidate_json, liberty=liberty,
                                        timeout=timeout, resume=True)
    result["synthesis"] = synthesis
    if synthesis.get("status") == "complete" and synthesis.get("mapped_verilog"):
        timing = run_static_timing(synthesis["mapped_verilog"], "monolith_region", liberty,
                                   directory / "timing", input_slew_ns=0.05,
                                   output_load_ff=5.0, wire_load_model="5K_hvratio_1_1",
                                   timeout=timeout, resume=True)
        result["timing"] = timing
    result["status"] = ("verified_and_evaluated" if synthesis.get("status") == "complete"
                        and result["independent_simulation_passed"] else
                        "verified_simulation_failed" if synthesis.get("status") == "complete" else
                        "verified_synthesis_failed")
    return result


def run_transformer_search(run_dir: Path, *, checkpoint: Path, budget: int = 24,
                           seed: int = 1701, device_name: str = "cpu", timeout: float = 120) -> dict:
    from monolith import real_eda
    from monolith.rtl_graph import extract_training_views

    repo_root = Path(__file__).resolve().parents[3]
    v1_root = Path(__file__).resolve().parents[1]
    run_dir = run_dir.resolve()
    if not run_dir.is_relative_to(v1_root):
        raise ValueError("v1 candidate experiments must remain inside the isolated v1 run")
    device = torch.device(device_name)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if saved["identity"].get("corpus_sha256") != _sha(v1_root / "dataset/universal-graphs.jsonl"):
        raise ValueError("Transformer checkpoint does not match the v1 graph corpus")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Requested MPS runtime is unavailable")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA runtime is unavailable")
    model_map, metadata, config = _load_models(checkpoint, device)

    previous = _read(repo_root / "runs/monolith-real-1/candidates/summary.json")
    source_target = next(row for row in previous["targets"] if row.get("family") == "serv")
    baseline = source_target["baseline"]
    reference_json = next(path for path in baseline["synthesis"]["specification"]["source"]["files"]
                          if str(path).endswith(".json"))
    reference_json = Path(reference_json).resolve()
    if not reference_json.is_file():
        raise FileNotFoundError(reference_json)
    region_graph_path = reference_json.parent / "region-graph.json"
    region_graph = _read(region_graph_path)
    provenance = dict(region_graph.get("provenance", {}))
    if (provenance.get("provenance_kind") != "eda_derived_combinational_region"
            or provenance.get("training_eligible") is not False
            or not provenance.get("authentic_parent_netlist_sha256")):
        raise ValueError("Held-out candidate region lacks an authenticated source-parent derivation")
    views = [row for row in extract_training_views(region_graph, max_cells=32, min_cells=2,
                                                    max_views_per_module=1)
             if row["source_module"] == "monolith_region"]
    if len(views) != 1:
        raise ValueError("Expected the saved deterministic single-region SERV-ALU evaluation view")
    view = views[0]
    view["split"] = "validation"
    view["provenance"].update(provenance)
    normalized = normalize_record(view, str(region_graph_path.relative_to(repo_root)), allow_derived=True,
                                  split_override="validation")
    if normalized["admission"].get("training_eligible") or not normalized["admission"].get("inference_only"):
        raise ValueError("An EDA-derived candidate target must never be admitted into training")
    encoded = _encode_record(normalized, metadata)
    netlist = _read(reference_json)
    liberty = Path(baseline["synthesis"]["specification"]["liberty"]).resolve()
    methods = ["random_mutation", "transformer_untrained", "transformer"]

    specification = {"protocol": "monolith-v1-transformer-local-search-v1", "budget_per_method": budget,
                     "seed": seed, "methods": methods, "checkpoint_sha256": _sha(checkpoint),
                     "reference_netlist_sha256": _sha(reference_json), "region_graph_sha256": _sha(region_graph_path),
                     "library_sha256": _sha(liberty), "source_design": source_target["design_id"],
                     "source_family_split": "serv:validation", "edit_grammar": "cell type substitution only; source-compatible operator group",
                     "constraints": {"formal_acceptance_required": True, "timing_slew_ns": 0.05,
                                     "timing_load_ff": 5.0, "wire_load_model": "5K_hvratio_1_1"}}
    run_dir.mkdir(parents=True, exist_ok=True)
    spec_path, proposals_path, summary_path = run_dir / "specification.json", run_dir / "proposals.jsonl", run_dir / "summary.json"
    if spec_path.exists() and _read(spec_path) != specification:
        raise ValueError("v1 Transformer search inputs changed; use a new isolated run directory")
    if not spec_path.exists():
        _write(spec_path, specification)
    proposal_rows = _propose(netlist, view, encoded, model_map, metadata, methods, budget, seed, device)
    if proposals_path.exists():
        previous_rows = [json.loads(line) for line in proposals_path.read_text().splitlines() if line.strip()]
        omit = {"candidate_netlist", "candidate_netlist_path"}
        normalized_old = [{key: value for key, value in row.items() if key not in omit} for row in previous_rows]
        normalized_new = [{key: value for key, value in row.items() if key not in omit} for row in proposal_rows]
        if normalized_old != normalized_new:
            raise ValueError("Saved proposals differ from the deterministic v1 proposal plan")
    else:
        # Full netlists are separate content-addressed artifacts, not repeated in JSONL.
        artifact_root = run_dir / "candidate-netlists"
        artifact_root.mkdir(parents=True, exist_ok=True)
        for row in proposal_rows:
            candidate = row.pop("candidate_netlist")
            path = artifact_root / (row["candidate_circuit_digest"] + ".json")
            payload = json.dumps(candidate, sort_keys=True, indent=2, allow_nan=False) + "\n"
            if path.exists() and path.read_text() != payload:
                raise ValueError("Circuit digest collision or changed candidate JSON")
            if not path.exists():
                path.write_text(payload)
            row["candidate_netlist_path"] = str(path)
        _jsonl(proposals_path, proposal_rows)

    if proposals_path.exists():
        proposal_rows = [json.loads(line) for line in proposals_path.read_text().splitlines() if line.strip()]
    by_digest = {}
    proposal_paths = {}
    for row in proposal_rows:
        digest = row["candidate_circuit_digest"]
        proposal_paths[digest] = row.get("candidate_netlist_path") or str(run_dir / "candidate-netlists" / (digest + ".json"))
        if not row["changed"] or digest in by_digest:
            continue
        candidate = _read(proposal_paths[digest])
        by_digest[digest] = candidate
    evaluations = {}
    evaluation_started = time.monotonic()
    for digest, candidate in by_digest.items():
        receipt_path = run_dir / "evaluations" / digest / "evaluation.json"
        if receipt_path.exists():
            receipt = _read(receipt_path)
        else:
            receipt = _evaluate(candidate, digest, reference_json, run_dir, liberty,
                                timeout=timeout, seed=seed + int(digest[:6], 16))
            _write(receipt_path, receipt)
        evaluations[digest] = receipt
    evaluation_seconds = time.monotonic() - evaluation_started

    method_summaries = {}
    for method in methods:
        rows = [row for row in proposal_rows if row["method"] == method]
        counts = Counter()
        seen_method_digests = set()
        verified_digests = set()
        area_better, timing_better = set(), set()
        for row in rows:
            counts["raw_proposals"] += 1
            if not row["changed"]:
                counts["no_op"] += 1
                continue
            digest = row["candidate_circuit_digest"]
            if digest in seen_method_digests:
                counts["duplicate"] += 1
                continue
            seen_method_digests.add(digest)
            receipt = evaluations[digest]
            counts[receipt["status"]] += 1
            formal = receipt.get("formal", {})
            if formal.get("equivalent") is True:
                verified_digests.add(digest)
                area = (receipt.get("synthesis") or {}).get("metrics", {}).get("cell_area_library_units")
                delay = (receipt.get("timing") or {}).get("metrics", {}).get("critical_path_ns")
                if isinstance(area, (int, float)) and area < baseline["synthesis"]["metrics"]["cell_area_library_units"]:
                    area_better.add(digest)
                if isinstance(delay, (int, float)) and delay < baseline["timing"]["metrics"]["critical_path_ns"]:
                    timing_better.add(digest)
        method_summaries[method] = {"counts": dict(counts), "verified_unique_circuits": len(verified_digests),
                                    "unique_verified_circuit_digests": sorted(verified_digests),
                                    "area_improvements": len(area_better), "timing_improvements": len(timing_better)}

    result = {
        "schema_version": "monolith-v1-transformer-search-v1", "status": "complete",
        "specification": specification, "proposals_path": str(proposals_path),
        "proposal_budget_per_method": budget, "method_summaries": method_summaries,
        "evaluated_unique_changed_circuits": len(evaluations), "evaluation_receipts": evaluations,
        "matched_original_metrics": {"cell_area_library_units": baseline["synthesis"]["metrics"]["cell_area_library_units"],
                                     "critical_path_ns": baseline["timing"]["metrics"]["critical_path_ns"],
                                     "synthesis_label": baseline["synthesis"]["label_quality_tier"],
                                     "timing_interpretation": baseline["timing"]["interpretation"]},
        "historical_gnn_comparator": {
            "source": "runs/monolith-real-1/candidates/summary.json", "same_parent_design_and_budget": True,
            "same_evaluator_and_constraints": True,
            "scope_caveat": "Earlier GNN grammar also sampled rewires; this v1 Transformer pilot restricts all methods to cell-type substitutions.",
            "trained_raw_proposals": source_target["methods"]["trained"]["counts"]["raw_proposals"],
            "trained_unique_verified_local_edits": source_target["methods"]["trained"]["counts"]["unique_verified_local_edits"],
            "random_raw_proposals": source_target["methods"]["random"]["counts"]["raw_proposals"],
            "random_unique_verified_local_edits": source_target["methods"]["random"]["counts"]["unique_verified_local_edits"],
        },
        "elapsed_evaluation_seconds": evaluation_seconds,
        "limitations": [
            "All edits are local arithmetic-cell substitutions inside one combinational SERV-ALU cut.",
            "No pipeline, state, memory, scheduling, control-sharing, or processor-level architecture edit is emitted.",
            "Formal proof covers every defined input of this cut, not the whole SERV processor or a sequential contract.",
            "Nangate45 area and OpenSTA timing are pre-layout estimates; power and physical-design outcomes are unavailable.",
            "A single validation family cannot establish architecture-search generalization.",
        ],
    }
    _write(summary_path, result)
    return result


def main():
    v1_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=v1_root / "search/serv-alu-transformer-pilot")
    parser.add_argument("--checkpoint", type=Path, default=v1_root / "training/stage-a-pilot/checkpoint.pt")
    parser.add_argument("--budget", type=int, default=24)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args()
    result = run_transformer_search(args.run_dir, checkpoint=args.checkpoint, budget=args.budget,
                                    seed=args.seed, device_name=args.device, timeout=args.timeout)
    print(json.dumps({key: value for key, value in result.items() if key != "evaluation_receipts"},
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
