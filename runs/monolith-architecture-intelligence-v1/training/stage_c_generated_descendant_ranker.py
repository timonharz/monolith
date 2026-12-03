"""Exploratory, grouped within-template ranker over verified Tier-D descendants.

The Stage-A Graph Transformer stays frozen. This script learns a small ridge
head from its graph embeddings using only the completely measured N=2 generated
candidate pool. It evaluates with nested leave-one-slot-out cross-validation;
no candidate in a held-out slot contributes a label to that fold's model.

These outcomes are generated descendants, not authentic source examples. They
remain separate from the source corpus and this experiment makes no claim of
generalization to another workload, generator, library, or RTL family.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
V1 = ROOT / "runs/monolith-architecture-intelligence-v1"
PILOT = V1 / "search/transformer-prior-rerank-pilot"
STAGE_A = V1 / "training/source-architecture-conditioned-pilot"
OUT = V1 / "training/stage-c-generated-descendant-ranking"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(V1 / "training"))

from graph_transformer import GraphTransformerConfig, HierarchicalGraphTransformer  # noqa: E402
from train_graph_transformer import _collate, _encode_record  # noqa: E402


REGULARIZATION_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
POLICIES = {
    "vae_first": "trained_vae_first",
    "uniform": "uniform_from_shared_pool",
    "source_transformer_prior": "transformer_prior",
    "random_transformer_prior": "random_transformer_prior",
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def audit_inputs() -> tuple[dict, list[dict], dict, dict]:
    campaign = read_json(PILOT / "campaign.json")
    pool_path = PILOT / "candidate-pools.jsonl"
    evaluations_path = PILOT / "candidate-pool-evaluations.jsonl"
    outcome_summary_path = PILOT / "candidate-pool-outcomes.json"
    pools = read_jsonl(pool_path)
    evaluated = read_jsonl(evaluations_path)
    outcome_summary = read_json(outcome_summary_path)
    if campaign.get("matrix_size") != 2 or campaign.get("seed") != 11:
        raise ValueError("This Tier-D ranker is bound to the completed N=2, seed-11 candidate campaign")
    if campaign.get("campaign_digest") != outcome_summary.get("parent_campaign_digest"):
        raise ValueError("Outcome summary and parent campaign identities differ")
    if sha(pool_path) != outcome_summary.get("candidate_pool_sha256"):
        raise ValueError("Candidate pool changed after complete outcome evaluation")
    if sha(evaluations_path) != outcome_summary.get("results_sha256"):
        raise ValueError("Candidate outcome JSONL changed after its summary was written")
    expected = campaign["selected_evaluations_per_policy"] * campaign["candidate_pool_size_per_slot"]
    if outcome_summary.get("status") != "complete" or len(pools) != expected or len(evaluated) != expected:
        raise ValueError("Ranker input campaign is not complete")
    if len({row["candidate_id"] for row in pools}) != expected or len({row["candidate_id"] for row in evaluated}) != expected:
        raise ValueError("Candidate pool or outcomes contain duplicate candidate IDs")
    pool_by_id = {row["candidate_id"]: row for row in pools}
    eval_by_id = {row["candidate_id"]: row for row in evaluated}
    if pool_by_id.keys() != eval_by_id.keys():
        raise ValueError("Pool candidates and measured outcomes do not match one-to-one")

    hardware_ids, request_signatures, fingerprints = set(), set(), set()
    for candidate_id, candidate in pool_by_id.items():
        result = eval_by_id[candidate_id]
        evaluation = result["evaluation"]
        metrics = evaluation.get("metrics") or {}
        measured = result.get("measured") or {}
        request = evaluation.get("request") or {}
        if result.get("provenance_tier") != "D_generated_descendant_inference_only" or result.get("training_eligible") is not False:
            raise ValueError("A candidate is not marked as inference-only Tier D")
        if result.get("authentic_training_record") is not False or evaluation.get("training_eligible") is not False:
            raise ValueError("Tier-D candidate was incorrectly marked as source training data")
        if candidate.get("validation", {}).get("valid") is not True:
            raise ValueError(f"Contract validation failed for {candidate_id}")
        if digest(candidate["architecture"]) != result.get("candidate_body_sha256"):
            raise ValueError(f"Candidate body hash mismatch for {candidate_id}")
        if candidate.get("architecture_fingerprint") != result.get("architecture_fingerprint"):
            raise ValueError(f"Architecture fingerprint mismatch for {candidate_id}")
        if evaluation.get("status") != "complete" or evaluation.get("functional_passed") is not True or evaluation.get("synthesized") is not True:
            raise ValueError(f"Candidate lacks complete simulation and synthesis evidence: {candidate_id}")
        if measured.get("eligible") is not True or not _finite(measured.get("area")) or not _finite(measured.get("cycles")):
            raise ValueError(f"Candidate lacks finite area and transaction-cycle labels: {candidate_id}")
        if measured["area"] <= 0 or measured["cycles"] <= 0:
            raise ValueError(f"Candidate has nonpositive area or cycle measurement: {candidate_id}")
        if request.get("seed") != campaign["seed"] or request.get("samples") != campaign["evaluation_samples"]:
            raise ValueError("Candidate evaluation seed/sample count differs from the frozen campaign")
        if evaluation.get("hardware_id") != request.get("body_id"):
            raise ValueError("Evaluation hardware identity does not match its request")
        hardware_ids.add(evaluation["hardware_id"])
        request_signatures.add(tuple(request.get(key) for key in (
            "evaluation_implementation_sha256", "verification_implementation_sha256",
            "timing_implementation_sha256", "seed", "samples")))
        fingerprints.add(result["architecture_fingerprint"])
    if len(hardware_ids) != expected or len(request_signatures) != 1 or len(fingerprints) != expected:
        raise ValueError("Candidates are not unique or were not evaluated under a matched tool/request context")

    selected: dict[str, dict[int, int]] = {}
    for alias, directory in POLICIES.items():
        policy = {}
        for slot in range(campaign["selected_evaluations_per_policy"]):
            path = PILOT / "selections" / directory / f"slot-{slot:03d}.json"
            saved = read_json(path)
            candidate_id = saved.get("selected_candidate_id")
            if candidate_id not in pool_by_id or pool_by_id[candidate_id]["slot"] != slot:
                raise ValueError(f"Invalid {alias} selection in slot {slot}")
            if saved.get("selected_pool_index") != pool_by_id[candidate_id]["pool_index"]:
                raise ValueError(f"{alias} selection index does not match its candidate")
            policy[slot] = saved["selected_pool_index"]
        selected[alias] = policy
    if len({row["slot"] for row in pools}) != campaign["selected_evaluations_per_policy"]:
        raise ValueError("Expected grouped candidate slots are missing")
    if sha(STAGE_A / "checkpoint.pt") != campaign["stage_a_checkpoint_sha256"]:
        raise ValueError("Stage-A checkpoint differs from the one used by the source-prior campaign")
    checkpoint = torch.load(STAGE_A / "checkpoint.pt", map_location="cpu", weights_only=False)
    corpus_path = V1 / "dataset/source-architecture/graphs.jsonl"
    if sha(corpus_path) != checkpoint.get("identity", {}).get("corpus_sha256"):
        raise ValueError("Frozen Stage-A checkpoint no longer matches its source graph corpus")
    return campaign, pools, eval_by_id, {"pool_by_id": pool_by_id, "selected": selected,
                                         "checkpoint": checkpoint, "outcome_summary": outcome_summary}


def graph_embeddings(candidates: list[dict], checkpoint: dict) -> tuple[np.ndarray, str]:
    config = GraphTransformerConfig(**checkpoint["model_config"])
    model = HierarchicalGraphTransformer(config)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    vectors = []
    with torch.no_grad():
        for candidate in candidates:
            record = candidate["universal_record"]
            if record.get("admission", {}).get("training_eligible") is not False:
                raise ValueError("Generated candidate adapter does not preserve inference-only provenance")
            encoded = _encode_record(record, checkpoint["metadata"])
            tensors = _collate([encoded], checkpoint["metadata"])
            model_inputs = {key: value for key, value in tensors.items()
                            if key not in {"target_kind", "target_features", "mask_targets", "target_feature_mask"}}
            vector = model(model_inputs)["graph_embedding"][0].cpu().numpy().astype(np.float64)
            if vector.ndim != 1 or not np.isfinite(vector).all():
                raise ValueError("Frozen Stage-A encoder produced an invalid candidate embedding")
            vectors.append(vector)
    return np.stack(vectors), sha(STAGE_A / "checkpoint.pt")


def _collect_numeric(value) -> list[float]:
    if isinstance(value, bool):
        return [float(value)]
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return [float(value)]
    if isinstance(value, list):
        return [number for item in value for number in _collect_numeric(item)]
    if isinstance(value, dict):
        return [number for item in value.values() for number in _collect_numeric(item)]
    return []


def structural_descriptor(candidate: dict, key_order: list[str]) -> np.ndarray:
    graph = candidate["architecture"]
    decisions = candidate["decisions"]
    node_counts = Counter(str(node.get("kind", "unknown")) for node in graph.get("nodes", []))
    group_counts = Counter(str(group.get("kind", "unknown")) for group in graph.get("hierarchy", []))
    values: list[float] = [len(graph.get("nodes", [])), len(graph.get("edges", [])),
                           len(graph.get("hierarchy", []))]
    for name in key_order[0]:
        values.append(float(node_counts.get(name, 0)))
    for name in key_order[1]:
        values.append(float(group_counts.get(name, 0)))
    for key in key_order[2]:
        nums = _collect_numeric(decisions.get(key))
        if not nums:
            values.extend([0.0] * 5)
        else:
            arr = np.asarray(nums, dtype=np.float64)
            values.extend([float(len(arr)), float(arr.mean()), float(arr.std()), float(arr.min()), float(arr.max())])
    return np.asarray(values, dtype=np.float64)


def ridge_predict(train_x: np.ndarray, train_y: np.ndarray, eval_x: np.ndarray, regularization: float) -> np.ndarray:
    """Dual ridge with train-only standardization and a free intercept."""
    x_mean = train_x.mean(axis=0)
    x_std = train_x.std(axis=0)
    x_std[x_std < 1e-8] = 1.0
    x_train = (train_x - x_mean) / x_std
    x_eval = (eval_x - x_mean) / x_std
    scale = math.sqrt(max(train_x.shape[1], 1))
    x_train /= scale
    x_eval /= scale
    y_mean = float(train_y.mean())
    centered = train_y - y_mean
    alpha = np.linalg.solve(x_train @ x_train.T + regularization * np.eye(len(train_y)), centered)
    return y_mean + x_eval @ x_train.T @ alpha


def select_regularization(x: np.ndarray, y: np.ndarray, slots: np.ndarray,
                          regularization_grid=REGULARIZATION_GRID) -> tuple[float, list[dict]]:
    values = []
    for regularization in regularization_grid:
        errors = []
        for held_slot in sorted(set(int(slot) for slot in slots)):
            train = slots != held_slot
            valid = ~train
            if not train.any() or not valid.any():
                continue
            prediction = ridge_predict(x[train], y[train], x[valid], regularization)
            errors.extend((prediction - y[valid]).tolist())
        mse = float(np.mean(np.square(errors))) if errors else float("inf")
        values.append({"regularization": float(regularization), "inner_grouped_log_mse": mse})
    chosen = min(values, key=lambda row: (row["inner_grouped_log_mse"], row["regularization"]))
    return chosen["regularization"], values


def evaluate_selection(indices: list[int], rows: list[dict], objectives: np.ndarray,
                       areas: np.ndarray, cycles: np.ndarray, selected_indices: list[int]) -> dict:
    ordered_slots = sorted({int(rows[index]["slot"]) for index in indices})
    chosen_indices = []
    oracle = []
    true_ranks = []
    for slot, selected_pool_index in zip(ordered_slots, selected_indices):
        members = [i for i in indices if int(rows[i]["slot"]) == slot]
        local_best = min(objectives[members])
        local_order = sorted(members, key=lambda i: (objectives[i], rows[i]["pool_index"]))
        chosen = next(i for i in members if rows[i]["pool_index"] == selected_pool_index)
        chosen_indices.append(chosen)
        oracle.append(local_best)
        true_ranks.append(local_order.index(chosen) + 1)
    selected_objectives = objectives[chosen_indices]
    regrets = selected_objectives / np.asarray(oracle, dtype=np.float64)
    return {
        "slots": int(len(selected_indices)),
        "mean_objective_area_x_latency_cycles": float(selected_objectives.mean()),
        "mean_selected_area": float(np.mean(areas[chosen_indices])),
        "mean_selected_latency_cycles": float(np.mean(cycles[chosen_indices])),
        "top_1_within_pool_rate": float(np.mean(np.asarray(true_ranks) == 1)),
        "mean_true_rank_within_pool_best_is_1": float(np.mean(true_ranks)),
        "mean_regret_ratio_to_best_candidate_in_same_pool": float(np.mean(regrets)),
        "median_regret_ratio_to_best_candidate_in_same_pool": float(np.median(regrets)),
        "geometric_mean_regret_ratio_to_best_candidate_in_same_pool": float(np.exp(np.mean(np.log(regrets)))),
        "per_slot_true_ranks": true_ranks,
        "per_slot_regret_ratios": [float(value) for value in regrets],
    }


def run(output_dir: Path = OUT) -> dict:
    started = time.monotonic()
    torch.set_num_threads(2)
    campaign, candidates, eval_by_id, aux = audit_inputs()
    candidates = sorted(candidates, key=lambda row: (row["slot"], row["pool_index"]))
    by_id, selected, checkpoint = aux["pool_by_id"], aux["selected"], aux["checkpoint"]
    result_rows = [eval_by_id[candidate["candidate_id"]] for candidate in candidates]
    slots = np.asarray([int(row["slot"]) for row in candidates], dtype=np.int64)
    pool_indices = np.asarray([int(row["pool_index"]) for row in candidates], dtype=np.int64)
    areas = np.asarray([float(row["measured"]["area"]) for row in result_rows], dtype=np.float64)
    cycles = np.asarray([float(row["measured"]["cycles"]) for row in result_rows], dtype=np.float64)
    objective = areas * cycles
    target = np.log(objective)
    embeddings, checkpoint_hash = graph_embeddings(candidates, checkpoint)
    node_kind_vocab = sorted({str(node.get("kind", "unknown"))
                              for row in candidates for node in row["architecture"].get("nodes", [])})
    group_kind_vocab = sorted({str(group.get("kind", "unknown"))
                               for row in candidates for group in row["architecture"].get("hierarchy", [])})
    decision_keys = sorted({key for row in candidates for key in row["decisions"]})
    structure = np.stack([structural_descriptor(row, [node_kind_vocab, group_kind_vocab, decision_keys])
                          for row in candidates])
    features = {"frozen_stage_a_graph_embedding": embeddings,
                "handcrafted_architecture_structure": structure}

    oof_predictions = {name: np.full(len(candidates), np.nan, dtype=np.float64) for name in features}
    outer_folds, fold_regularization = [], {name: [] for name in features}
    for held_slot in sorted(set(slots.tolist())):
        train = slots != held_slot
        test = ~train
        for name, matrix in features.items():
            regularization, inner_scores = select_regularization(matrix[train], target[train], slots[train])
            fold_regularization[name].append(regularization)
            prediction = ridge_predict(matrix[train], target[train], matrix[test], regularization)
            oof_predictions[name][test] = prediction
            if name == "frozen_stage_a_graph_embedding":
                outer_folds.append({
                    "held_out_slot": int(held_slot),
                    "training_candidates": int(train.sum()),
                    "held_out_candidates": int(test.sum()),
                    "selected_regularization": regularization,
                    "inner_grouped_validation": inner_scores,
                })
    if any(not np.isfinite(values).all() for values in oof_predictions.values()):
        raise ValueError("Nested leave-one-slot-out did not produce every candidate's held-out prediction")

    selected_by_method: dict[str, list[int]] = {
        method: [selected[method][slot] for slot in sorted(set(slots.tolist()))]
        for method in selected
    }
    ranker_selected = {}
    for method, matrix_predictions in oof_predictions.items():
        ranker_selected[method] = []
        for slot in sorted(set(slots.tolist())):
            members = np.flatnonzero(slots == slot).tolist()
            chosen = min(members, key=lambda index: (matrix_predictions[index], int(pool_indices[index])))
            ranker_selected[method].append(int(pool_indices[chosen]))
    selection_sets = {**selected_by_method,
                      "stage_c_supervised_ranker": ranker_selected["frozen_stage_a_graph_embedding"],
                      "stage_c_structure_ridge_ablation": ranker_selected["handcrafted_architecture_structure"]}

    metric_indices = list(range(len(candidates)))
    selection_metrics = {name: evaluate_selection(metric_indices, candidates, objective, areas, cycles, values)
                         for name, values in selection_sets.items()}
    objective_regret = {name: data["mean_regret_ratio_to_best_candidate_in_same_pool"]
                        for name, data in selection_metrics.items()}

    prediction_rows = []
    for index, candidate in enumerate(candidates):
        prediction_rows.append({
            "candidate_id": candidate["candidate_id"], "slot": int(slots[index]),
            "pool_index": int(pool_indices[index]), "architecture_fingerprint": candidate["architecture_fingerprint"],
            "provenance_tier": "D_generated_descendant_inference_only", "training_eligible": False,
            "outer_fold_prediction": {
                name: float(values[index]) for name, values in oof_predictions.items()
            },
            "observed": {"area_library_units": float(areas[index]), "transaction_latency_cycles": float(cycles[index]),
                         "area_x_latency_cycles": float(objective[index]),
                         "timing_closed": result_rows[index]["measured"]["timing_closed"],
                         "execution_ns_if_timing_closed": result_rows[index]["measured"]["execution_ns"]},
            "selected_by_oof_stage_c_ranker": {
                name: selection_sets[name][int(slots[index])] == int(pool_indices[index])
                for name in ("stage_c_supervised_ranker", "stage_c_structure_ridge_ablation")
            },
        })

    # A separate all-data fit is saved only as a narrow in-domain pilot artifact.
    full_fit = {}
    for name, matrix in features.items():
        regularization, inner_scores = select_regularization(matrix, target, slots)
        x_mean = matrix.mean(axis=0)
        x_std = matrix.std(axis=0)
        x_std[x_std < 1e-8] = 1.0
        scaled = (matrix - x_mean) / x_std / math.sqrt(max(matrix.shape[1], 1))
        y_mean = float(target.mean())
        alpha = np.linalg.solve(scaled @ scaled.T + regularization * np.eye(len(target)), target - y_mean)
        full_fit[name] = {
            "selected_regularization": regularization,
            "inner_grouped_validation": inner_scores,
            "feature_mean": x_mean.tolist(), "feature_std": x_std.tolist(),
            "feature_dimension_scale": math.sqrt(max(matrix.shape[1], 1)),
            "target_mean": y_mean, "dual_coefficients": alpha.tolist(),
            "feature_coefficients": (scaled.T @ alpha).tolist(),
            "training_candidate_ids": [row["candidate_id"] for row in candidates],
        }

    checkpoint_path = STAGE_A / "checkpoint.pt"
    summary = {
        "schema_version": "monolith-v1-stage-c-tier-d-within-template-ranking-v1",
        "status": "complete",
        "experiment": "Nested leave-one-slot-out ranking among four verified candidates from the same N=2 matmul proposal pool.",
        "provenance_tier": "D_generated_descendant_inference_only",
        "training_eligible_for_authentic_source_corpus": False,
        "data_audit": {
            "candidate_count": len(candidates), "unique_slots": len(set(slots.tolist())),
            "candidates_per_slot": dict(Counter(int(slot) for slot in slots)),
            "all_contract_valid": True, "all_finite_simulation_passed": True, "all_synthesized": True,
            "formal_proofs": int(aux["outcome_summary"].get("formal_proofs", 0)),
            "timing_closed_candidates": int(aux["outcome_summary"].get("timing_closed", 0)),
            "unique_architecture_fingerprints": len({row["architecture_fingerprint"] for row in candidates}),
            "outcome_jsonl_sha256": sha(PILOT / "candidate-pool-evaluations.jsonl"),
            "candidate_pool_sha256": sha(PILOT / "candidate-pools.jsonl"),
            "parent_campaign_digest": campaign["campaign_digest"],
            "technology_context": "Nangate45 typical pre-layout current evaluation context; seed 11; eight functional simulation samples per candidate.",
        },
        "target": {
            "name": "log_area_x_transaction_latency_cycles",
            "definition": "natural log of mapped Nangate45 cell area multiplied by finite-simulation transaction latency in cycles",
            "selection_objective": "minimize measured area x transaction latency cycles within each four-candidate slot",
            "limitation": "This product is a pilot ranking objective, not a calibrated physical-design, energy, or silicon metric.",
        },
        "representation": {
            "primary": "512-dimensional graph embedding from the frozen source-trained Stage-A hierarchical Graph Transformer",
            "supervised_component": "dual ridge linear head fit only on Tier-D outcomes, with train-only feature scaling",
            "control": "handcrafted node/group/decision structural counts fit with the same nested ridge protocol",
            "stage_a_checkpoint_sha256": checkpoint_hash,
            "stage_a_source_corpus_sha256": checkpoint.get("identity", {}).get("corpus_sha256"),
        },
        "validation": {
            "outer": "eight-fold leave-one-slot-out; all four designs from each held-out slot are excluded from that fold's training set",
            "inner": "grouped leave-one-training-slot-out cross-validation chooses ridge regularization using log-objective MSE",
            "regularization_grid": list(REGULARIZATION_GRID),
            "outer_folds": outer_folds,
            "regularization_by_outer_fold": fold_regularization,
            "policy_metrics": selection_metrics,
            "policy_order_by_mean_pool_regret": sorted(objective_regret, key=lambda key: objective_regret[key]),
            "candidate_predictions_path": str(output_dir / "oof-predictions.jsonl"),
        },
        "all_data_pilot_models": full_fit,
        "limitations": [
            "This is a Tier-D generated-descendant study. None of its EDA labels enter the authentic source graph corpus or Stage-A pretraining.",
            "All candidates use one N=2 workload, one VAE composer, one target library, one search seed and one synthesis/evaluation flow; held-out slots test only local proposal ranking.",
            "The outer holdout is eight correlated proposal groups, not eight independent RTL designs or families; confidence intervals and family generalization are unsupported.",
            "The Stage-A embedding was trained for masked reconstruction and its source-pretrained PPA probe previously underperformed the mean baseline; this supervised head is a separate, narrow in-domain experiment.",
            "Every label has finite simulation and mapped synthesis evidence, but no formal equivalence proof; only 11/32 candidates have timing closure and power/routing are unavailable.",
            "The all-data model artifact is fit on these same 32 candidates and is not an independent test result; use a new proposal seed and held-out campaign for follow-up evaluation.",
        ],
        "elapsed_seconds": time.monotonic() - started,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "oof-predictions.jsonl", prediction_rows)
    write_json(output_dir / "pilot-models.json", {
        "schema_version": "monolith-v1-stage-c-tier-d-ridge-models-v1",
        "provenance_tier": "D_generated_descendant_inference_only",
        "training_eligible_for_authentic_source_corpus": False,
        "source_stage_a_checkpoint_sha256": checkpoint_hash,
        "outcome_records_sha256": sha(PILOT / "candidate-pool-evaluations.jsonl"),
        "feature_schema": {
            "frozen_stage_a_graph_embedding_dimension": int(embeddings.shape[1]),
            "handcrafted_structure_dimension": int(structure.shape[1]),
            "node_kind_vocabulary": node_kind_vocab,
            "group_kind_vocabulary": group_kind_vocab,
            "decision_field_order": decision_keys,
        },
        "target_name": summary["target"]["name"],
        "models": full_fit,
        "usage_scope": "Within-template pilot only; refit and revalidate on new proposal seeds before any deployment or claim of transfer.",
    })
    write_json(output_dir / "summary.json", summary)
    return summary


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    print(json.dumps(run(args.output_dir), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
