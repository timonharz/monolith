"""Label-blind holdout evaluation of the Tier-D Stage-C ranker on a new seed."""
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
TRAINING = V1 / "training"
SEARCH_ROOT = V1 / "search"
TRAIN_DIR = TRAINING / "stage-c-generated-descendant-ranking"
TRAIN_POOL_DIR = SEARCH_ROOT / "transformer-prior-rerank-pilot"
TEST_DIR = SEARCH_ROOT / "transformer-prior-rerank-seed23"
OUT = TRAINING / "stage-c-seed23-holdout"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TRAINING))

from graph_transformer import GraphTransformerConfig, HierarchicalGraphTransformer  # noqa: E402
from train_graph_transformer import _collate, _encode_record  # noqa: E402
from stage_c_generated_descendant_ranker import (  # noqa: E402
    read_json, read_jsonl, sha, structural_descriptor, write_json, write_jsonl,
)


POLICIES = {
    "vae_first": "trained_vae_first",
    "uniform": "uniform_from_shared_pool",
    "source_transformer_prior": "transformer_prior",
    "random_transformer_prior": "random_transformer_prior",
}
MODEL_NAME = "frozen_stage_a_graph_embedding"


def check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def load_identity_and_pool(directory: Path, expected_seed: int) -> tuple[dict, list[dict], dict]:
    campaign = read_json(directory / "campaign.json")
    pool_path = directory / "candidate-pools.jsonl"
    pools = read_jsonl(pool_path)
    check(campaign.get("seed") == expected_seed, f"Expected candidate seed {expected_seed}")
    check(campaign.get("matrix_size") == 2, "Unexpected matmul template")
    check(bool(campaign.get("campaign_digest")), "Missing frozen campaign identity")
    check(len(pools) == campaign["selected_evaluations_per_policy"] * campaign["candidate_pool_size_per_slot"],
          "Candidate pool is incomplete")
    check(len({row["candidate_id"] for row in pools}) == len(pools), "Duplicate candidate IDs")
    check(len({row["architecture_fingerprint"] for row in pools}) == len(pools),
          "Duplicate architectures inside candidate pool")
    for row in pools:
        check(row.get("campaign_digest") == campaign["campaign_digest"], "Candidate belongs to another campaign")
        check(row.get("validation", {}).get("valid") is True, "Contract-invalid candidate in holdout pool")
    return campaign, sorted(pools, key=lambda row: (row["slot"], row["pool_index"])), {}


def stage_a_embeddings(candidates: list[dict], checkpoint: dict) -> np.ndarray:
    model = HierarchicalGraphTransformer(GraphTransformerConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    rows = []
    with torch.no_grad():
        for candidate in candidates:
            universal = candidate.get("universal_record")
            check(universal is not None, "Candidate has no universal graph adapter")
            check(universal.get("admission", {}).get("training_eligible") is False,
                  "Generated candidate adapter lost its Tier-D inference-only status")
            encoded = _encode_record(universal, checkpoint["metadata"])
            tensors = _collate([encoded], checkpoint["metadata"])
            inputs = {key: value for key, value in tensors.items()
                      if key not in {"target_kind", "target_features", "mask_targets", "target_feature_mask"}}
            vector = model(inputs)["graph_embedding"][0].cpu().numpy().astype(np.float64)
            check(vector.ndim == 1 and np.isfinite(vector).all(), "Invalid Stage-A candidate embedding")
            rows.append(vector)
    return np.stack(rows)


def model_predictions(x: np.ndarray, model: dict) -> np.ndarray:
    mean = np.asarray(model["feature_mean"], dtype=np.float64)
    std = np.asarray(model["feature_std"], dtype=np.float64)
    coefficients = np.asarray(model["feature_coefficients"], dtype=np.float64)
    scale = float(model["feature_dimension_scale"])
    check(x.shape[1] == len(mean) == len(std) == len(coefficients), "Holdout feature schema mismatch")
    check(np.all(std > 0) and scale > 0, "Invalid fitted feature scaling")
    scaled = (x - mean) / std / scale
    return float(model["target_mean"]) + scaled @ coefficients


def read_selections(directory: Path, pool_by_id: dict[str, dict], slots: int) -> dict[str, list[int]]:
    result = {}
    for alias, folder in POLICIES.items():
        indices = []
        for slot in range(slots):
            saved = read_json(directory / "selections" / folder / f"slot-{slot:03d}.json")
            candidate = pool_by_id.get(saved.get("selected_candidate_id"))
            check(candidate is not None and candidate["slot"] == slot, f"Invalid baseline selection {alias}/{slot}")
            check(saved.get("selected_pool_index") == candidate["pool_index"], "Baseline pool index mismatch")
            indices.append(int(candidate["pool_index"]))
        result[alias] = indices
    return result


def measure_selection(selected_indices: list[int], slots: list[int], pool_indices: list[int],
                      objectives: np.ndarray, areas: np.ndarray, cycles: np.ndarray) -> dict:
    chosen, best, ranks, regrets = [], [], [], []
    for slot, pool_index in zip(sorted(set(slots)), selected_indices):
        members = [i for i, (s, _) in enumerate(zip(slots, pool_indices)) if s == slot]
        selected = next(i for i in members if pool_indices[i] == pool_index)
        ordered = sorted(members, key=lambda i: (objectives[i], pool_indices[i]))
        chosen.append(selected)
        best.append(float(objectives[ordered[0]]))
        ranks.append(ordered.index(selected) + 1)
        regrets.append(float(objectives[selected] / objectives[ordered[0]]))
    values = objectives[chosen]
    return {
        "pool_best_selected": int(sum(rank == 1 for rank in ranks)),
        "pools": len(ranks), "top_1_rate": float(np.mean(np.asarray(ranks) == 1)),
        "mean_regret_ratio": float(np.mean(regrets)),
        "median_regret_ratio": float(np.median(regrets)),
        "geometric_mean_regret_ratio": float(np.exp(np.mean(np.log(regrets)))),
        "mean_objective_area_x_latency_cycles": float(values.mean()),
        "mean_area_library_units": float(areas[chosen].mean()),
        "mean_transaction_latency_cycles": float(cycles[chosen].mean()),
        "per_pool_true_rank": ranks, "per_pool_regret_ratio": regrets,
    }


def run(output_dir: Path = OUT) -> dict:
    started = time.monotonic()
    torch.set_num_threads(2)
    train_campaign, train_pool, _ = load_identity_and_pool(TRAIN_POOL_DIR, 11)
    test_campaign, test_pool, _ = load_identity_and_pool(TEST_DIR, 23)
    test_fingerprints = {row["architecture_fingerprint"] for row in test_pool}
    train_fingerprints = {row["architecture_fingerprint"] for row in train_pool}
    train_ids = {row["candidate_id"] for row in train_pool}
    test_ids = {row["candidate_id"] for row in test_pool}
    check(not (train_fingerprints & test_fingerprints), "A holdout architecture also appeared in the training pool")
    check(not (train_ids & test_ids), "A holdout candidate ID also appeared in the training pool")
    check(train_campaign["candidate_generator_sha256"] == test_campaign["candidate_generator_sha256"],
          "VAE candidate generator changed between train and holdout campaigns")
    check(train_campaign["workload"] == test_campaign["workload"], "Matmul workload changed between campaigns")
    check(train_campaign["constraints"] == test_campaign["constraints"], "Hard constraints changed between campaigns")

    model_path = TRAIN_DIR / "pilot-models.json"
    model_artifact = read_json(model_path)
    check(model_artifact["outcome_records_sha256"] == sha(TRAIN_POOL_DIR / "candidate-pool-evaluations.jsonl"),
          "Stage-C model was not fit from the seed-11 Tier-D outcome campaign")
    stage_a_path = TRAINING / "source-architecture-conditioned-pilot/checkpoint.pt"
    check(sha(stage_a_path) == model_artifact["source_stage_a_checkpoint_sha256"], "Stage-A checkpoint changed")
    checkpoint = torch.load(stage_a_path, map_location="cpu", weights_only=False)
    check(sha(V1 / "dataset/source-architecture/graphs.jsonl") == checkpoint.get("identity", {}).get("corpus_sha256"),
          "Stage-A checkpoint no longer matches the source corpus")
    check(model_artifact.get("provenance_tier") == "D_generated_descendant_inference_only" and
          model_artifact.get("training_eligible_for_authentic_source_corpus") is False,
          "Stage-C model artifact is not provenance-isolated")

    # Freeze and persist every score and selection before reading any seed-23 labels.
    embedding = stage_a_embeddings(test_pool, checkpoint)
    fitted = model_artifact["models"][MODEL_NAME]
    predicted_log_objective = model_predictions(embedding, fitted)
    feature_schema = model_artifact["feature_schema"]
    node_vocab = feature_schema["node_kind_vocabulary"]
    group_vocab = feature_schema["group_kind_vocabulary"]
    decision_order = feature_schema["decision_field_order"]
    structural_x = np.stack([structural_descriptor(row, [node_vocab, group_vocab, decision_order])
                             for row in test_pool])
    structural_model = model_artifact["models"]["handcrafted_architecture_structure"]
    structural_predictions = model_predictions(structural_x, structural_model)
    pool_slots = [int(row["slot"]) for row in test_pool]
    pool_indices = [int(row["pool_index"]) for row in test_pool]
    selected_ids, ranker_pool_indices, structural_pool_indices = {}, [], []
    for slot in sorted(set(pool_slots)):
        members = [i for i, value in enumerate(pool_slots) if value == slot]
        ranker_i = min(members, key=lambda i: (predicted_log_objective[i], pool_indices[i]))
        structure_i = min(members, key=lambda i: (structural_predictions[i], pool_indices[i]))
        ranker_pool_indices.append(pool_indices[ranker_i])
        structural_pool_indices.append(pool_indices[structure_i])
        selected_ids[str(slot)] = {"stage_c_supervised_ranker": test_pool[ranker_i]["candidate_id"],
                                   "stage_c_structure_ridge_ablation": test_pool[structure_i]["candidate_id"]}
    pred_rows = []
    for index, candidate in enumerate(test_pool):
        pred_rows.append({
            "candidate_id": candidate["candidate_id"], "slot": int(candidate["slot"]),
            "pool_index": int(candidate["pool_index"]),
            "architecture_fingerprint": candidate["architecture_fingerprint"],
            "provenance_tier": "D_generated_descendant_inference_only", "training_eligible": False,
            "predicted_log_area_x_latency_cycles": float(predicted_log_objective[index]),
            "predicted_area_x_latency_cycles": float(np.exp(predicted_log_objective[index])),
            "predicted_by_structure_ablation": float(structural_predictions[index]),
            "selected_by_stage_c_supervised_ranker": selected_ids[str(candidate["slot"])]["stage_c_supervised_ranker"] == candidate["candidate_id"],
            "selected_by_stage_c_structure_ablation": selected_ids[str(candidate["slot"])]["stage_c_structure_ridge_ablation"] == candidate["candidate_id"],
        })
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "selection-predictions.jsonl"
    write_jsonl(predictions_path, pred_rows)
    selection_path = output_dir / "selection.json"
    selection = {
        "schema_version": "monolith-v1-stage-c-seed23-label-blind-selection-v1",
        "training_campaign_digest": train_campaign["campaign_digest"],
        "holdout_campaign_digest": test_campaign["campaign_digest"],
        "training_outcomes_sha256": sha(TRAIN_POOL_DIR / "candidate-pool-evaluations.jsonl"),
        "holdout_pool_sha256": sha(TEST_DIR / "candidate-pools.jsonl"),
        "model_sha256": sha(model_path), "stage_a_checkpoint_sha256": sha(stage_a_path),
        "train_candidate_count": len(train_pool), "holdout_candidate_count": len(test_pool),
        "cross_seed_architecture_overlap": len(train_fingerprints & test_fingerprints),
        "selection_before_holdout_labels_read": True,
        "selected_candidate_ids_by_slot": selected_ids,
        "predictions_sha256": sha(predictions_path),
        "provenance_tier": "D_generated_descendant_inference_only",
        "training_eligible_for_authentic_source_corpus": False,
    }
    write_json(selection_path, selection)

    # Outcome labels are read only after the prediction/selection snapshot is durably written.
    outcomes_path = TEST_DIR / "candidate-pool-evaluations.jsonl"
    outcomes_summary_path = TEST_DIR / "candidate-pool-outcomes.json"
    train_summary = read_json(TRAIN_POOL_DIR / "summary.json")
    test_summary = read_json(TEST_DIR / "summary.json")
    check(train_summary.get("campaign", {}).get("campaign_digest") == train_campaign.get("campaign_digest"),
          "Seed-11 search summary and campaign identity differ")
    check(test_summary.get("campaign", {}).get("campaign_digest") == test_campaign.get("campaign_digest"),
          "Seed-23 search summary and campaign identity differ")
    check(sha(TRAIN_POOL_DIR / "candidate-pools.jsonl") == train_summary.get("candidate_pool_sha256"),
          "Seed-11 candidate pool hash mismatch")
    check(sha(TEST_DIR / "candidate-pools.jsonl") == test_summary.get("candidate_pool_sha256"),
          "Seed-23 candidate pool hash mismatch")
    check(sha(TRAIN_POOL_DIR / "candidate-pool-evaluations.jsonl") == model_artifact["outcome_records_sha256"],
          "Training labels differ from the Tier-D model artifact")
    outcomes_summary = read_json(outcomes_summary_path)
    check(outcomes_summary.get("status") == "complete", "Holdout candidate outcome sweep is incomplete")
    check(sha(outcomes_path) == outcomes_summary.get("results_sha256"), "Holdout outcomes fail their SHA receipt")
    outcomes = read_jsonl(outcomes_path)
    outcome_by_id = {row["candidate_id"]: row for row in outcomes}
    check(len(outcome_by_id) == len(test_pool) and set(outcome_by_id) == test_ids,
          "Holdout outcome rows do not match the unseen candidate pool")
    check(outcomes_summary.get("verification_passed") == len(test_pool) and
          outcomes_summary.get("synthesized") == len(test_pool), "Not all holdout labels have complete simulation and synthesis")
    train_outcomes = read_jsonl(TRAIN_POOL_DIR / "candidate-pool-evaluations.jsonl")
    train_contexts = {tuple((row["evaluation"].get("request") or {}).get(key) for key in (
        "evaluation_implementation_sha256", "verification_implementation_sha256", "timing_implementation_sha256", "samples"))
        for row in train_outcomes}
    holdout_contexts = {tuple((row["evaluation"].get("request") or {}).get(key) for key in (
        "evaluation_implementation_sha256", "verification_implementation_sha256", "timing_implementation_sha256", "samples"))
        for row in outcomes}
    check(len(train_contexts) == 1 and train_contexts == holdout_contexts,
          "Training and holdout results do not share the same evaluator and tool implementations")

    area_values, cycle_values, objective_values, observed_log = [], [], [], []
    for candidate in test_pool:
        row = outcome_by_id[candidate["candidate_id"]]
        evaluation = row["evaluation"]
        measured = row["measured"]
        check(row.get("provenance_tier") == "D_generated_descendant_inference_only" and row.get("training_eligible") is False,
              "Holdout label is not inference-only Tier D")
        check(row.get("authentic_training_record") is False and evaluation.get("training_eligible") is False,
              "Holdout label was incorrectly admitted as authentic training data")
        check(evaluation.get("status") == "complete" and evaluation.get("functional_passed") is True and evaluation.get("synthesized") is True,
              "Holdout candidate lacks finite simulation or synthesis")
        area, cycles = measured.get("area"), measured.get("cycles")
        check(_finite(area) and _finite(cycles) and area > 0 and cycles > 0,
              "Holdout candidate lacks a positive measured objective")
        area_values.append(float(area))
        cycle_values.append(float(cycles))
        objective_values.append(float(area) * float(cycles))
        observed_log.append(math.log(float(area) * float(cycles)))
    area_array = np.asarray(area_values)
    cycles_array = np.asarray(cycle_values)
    objective_array = np.asarray(objective_values)
    observed_log_array = np.asarray(observed_log)

    baseline_selections = read_selections(TEST_DIR, {row["candidate_id"]: row for row in test_pool},
                                          test_campaign["selected_evaluations_per_policy"])
    selection_map = {**baseline_selections,
                     "stage_c_supervised_ranker": ranker_pool_indices,
                     "stage_c_structure_ridge_ablation": structural_pool_indices}
    selection_metrics = {}
    for name, pool_choice in selection_map.items():
        selection_metrics[name] = measure_selection(pool_choice, pool_slots, pool_indices,
                                                    objective_array, area_array, cycles_array)
    predicted_mean = float(fitted["target_mean"])
    target_errors = observed_log_array - predicted_log_objective
    mean_baseline_errors = observed_log_array - predicted_mean
    regression = {
        "count": len(test_pool),
        "stage_c_log_objective_mae": float(np.mean(np.abs(target_errors))),
        "training_mean_log_objective_mae": float(np.mean(np.abs(mean_baseline_errors))),
        "stage_c_log_objective_rmse": float(np.sqrt(np.mean(target_errors ** 2))),
        "training_mean_log_objective_rmse": float(np.sqrt(np.mean(mean_baseline_errors ** 2))),
        "spearman_by_slot": [],
    }
    for slot in sorted(set(pool_slots)):
        members = np.asarray([i for i, value in enumerate(pool_slots) if value == slot])
        # Four candidates per slot; compute Spearman as Pearson correlation of average ranks.
        def ranks(values):
            order = np.argsort(values, kind="stable")
            output = np.empty(len(values), dtype=np.float64)
            output[order] = np.arange(1, len(values) + 1, dtype=np.float64)
            return output
        a = ranks(predicted_log_objective[members])
        b = ranks(observed_log_array[members])
        rho = float(np.corrcoef(a, b)[0, 1]) if np.std(a) and np.std(b) else None
        regression["spearman_by_slot"].append({"slot": int(slot), "spearman": rho})
    regression["mean_slot_spearman"] = float(np.mean([row["spearman"] for row in regression["spearman_by_slot"]
                                                      if row["spearman"] is not None]))

    seed11_stage_c = read_json(TRAIN_DIR / "summary.json")["validation"]["policy_metrics"]
    combined_oof_holdout = {}
    for name, first_seed_name in (("stage_c_supervised_ranker", "stage_c_supervised_ranker"),
                                  ("uniform", "uniform"),
                                  ("stage_c_structure_ridge_ablation", "stage_c_structure_ridge_ablation")):
        first = seed11_stage_c[first_seed_name]
        second = selection_metrics[name]
        regrets = first["per_slot_regret_ratios"] + second["per_pool_regret_ratio"]
        ranks = first["per_slot_true_ranks"] + second["per_pool_true_rank"]
        combined_oof_holdout[name] = {
            "out_of_sample_pools": len(regrets),
            "pool_best_selected": int(sum(rank == 1 for rank in ranks)),
            "top_1_rate": float(np.mean(np.asarray(ranks) == 1)),
            "mean_regret_ratio": float(np.mean(regrets)),
            "median_regret_ratio": float(np.median(regrets)),
            "per_pool_regret_ratio": regrets,
        }
    model_regrets = combined_oof_holdout["stage_c_supervised_ranker"]["per_pool_regret_ratio"]
    uniform_regrets = combined_oof_holdout["uniform"]["per_pool_regret_ratio"]
    paired_differences = [model - uniform for model, uniform in zip(model_regrets, uniform_regrets)]
    combined_oof_holdout["paired_ranker_vs_uniform"] = {
        "ranker_lower_regret": sum(value < -1e-12 for value in paired_differences),
        "same_regret_within_1e-12": sum(abs(value) <= 1e-12 for value in paired_differences),
        "ranker_higher_regret": sum(value > 1e-12 for value in paired_differences),
        "mean_regret_difference_ranker_minus_uniform": float(np.mean(paired_differences)),
    }

    summary = {
        "schema_version": "monolith-v1-stage-c-seed23-holdout-evaluation-v1",
        "status": "complete",
        "training_campaign_digest": train_campaign["campaign_digest"],
        "holdout_campaign_digest": test_campaign["campaign_digest"],
        "training_outcomes_sha256": sha(TRAIN_POOL_DIR / "candidate-pool-evaluations.jsonl"),
        "holdout_outcomes_sha256": sha(outcomes_path),
        "holdout_pool_sha256": sha(TEST_DIR / "candidate-pools.jsonl"),
        "model_sha256": sha(model_path),
        "stage_a_checkpoint_sha256": sha(stage_a_path),
        "test_protocol": "All seed-23 predictions and selected candidate IDs were persisted before loading any seed-23 outcome labels.",
        "data_audit": {
            "training_candidates": len(train_pool), "holdout_candidates": len(test_pool),
            "holdout_slots": len(set(pool_slots)), "candidates_per_slot": dict(Counter(pool_slots)),
            "architecture_overlap_between_seeds": 0, "all_holdout_simulated": True,
            "all_holdout_synthesized": True, "holdout_timing_closed": outcomes_summary["timing_closed"],
            "holdout_formal_proofs": outcomes_summary["formal_proofs"],
            "same_candidate_generator": True, "same_workload_and_constraints": True,
            "same_evaluation_implementation_and_tool_hashes": True,
        },
        "target": "log(mapped Nangate45 cell area x finite-simulation transaction latency cycles)",
        "holdout_regression_metrics": regression,
        "selection_metrics": selection_metrics,
        "combined_seed11_cross_validation_and_seed23_holdout": combined_oof_holdout,
        "policy_order_by_mean_pool_regret": sorted(selection_metrics,
                                                    key=lambda name: selection_metrics[name]["mean_regret_ratio"]),
        "limitations": [
            "This is an independent proposal-seed holdout from the same N=2 workload, trained VAE generator, target library, and evaluation flow; it tests in-domain seed transfer only.",
            "The eight proposal slots and four candidates per slot are correlated and do not establish family-level generalization or a robust performance predictor.",
            "The ranking target is mapped area multiplied by simulated latency cycles, not routed area-delay product, energy, or silicon performance.",
            "All holdout candidates passed finite simulation and synthesis, but none has a formal proof; only a subset closed pre-layout timing and power/routing are unavailable.",
            "Generated descendants remain Tier D and are not admitted to the authentic source corpus.",
        ],
        "selection_snapshot": str(selection_path),
        "selection_predictions": str(predictions_path),
        "elapsed_seconds": time.monotonic() - started,
    }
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
