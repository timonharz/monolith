"""Matched-budget Transformer-prior reranking over contract-checked RTL graphs.

Candidates come from the existing v0.3 trained constructive composer. For each
slot, every policy sees the same deterministic pool of valid candidate graphs.
Policies choose (1) the first VAE sample, (2) a uniform pool member, (3) the
Stage-A trained Graph Transformer reconstruction prior, or (4) the paired
randomly initialized Transformer prior. Every selected candidate is evaluated
through the existing independent verification/synthesis/timing backend.

The Transformer score is masked node-kind reconstruction loss, not predicted
PPA. It measures source-graph compatibility and could rank useful architectures
poorly; the EDA comparison below determines that empirically.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
V1 = ROOT / "runs/monolith-architecture-intelligence-v1"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(V1 / "training"))

from monolith.architecture_graph import (  # noqa: E402
    architecture_fingerprint,
    build_architecture,
    matmul_workload,
    validate_architecture,
)
from monolith.architecture_learning import sample_architecture_decisions  # noqa: E402
from monolith.architecture_search import architecture_constraints, measured_metrics  # noqa: E402
from monolith.architecture_evaluation import evaluate_architecture  # noqa: E402
from graph_transformer import GraphTransformerConfig, HierarchicalGraphTransformer  # noqa: E402
from train_graph_transformer import _collate, _encode_record  # noqa: E402
from graph_ir import FEATURES, _edge_relation, _feature_map, _role  # noqa: E402


POLICIES = ("trained_vae_first", "uniform_from_shared_pool", "transformer_prior",
            "random_transformer_prior")


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _universal_candidate(graph: dict, candidate_id: str) -> dict:
    """Adapt an executable graph to the v1 model view without source claims."""
    group_ids = {group["id"] for group in graph.get("hierarchy", [])}
    nodes = []
    for item in graph["nodes"]:
        kind = "arch:" + str(item.get("kind", "unknown"))
        parent = item.get("parent")
        if parent is None and graph.get("hierarchy"):
            parent = graph["hierarchy"][0]["id"]
        if parent is not None and parent not in group_ids:
            raise ValueError("Generated candidate node references an absent hierarchy group")
        nodes.append({
            "id": str(item["id"]), "kind": kind,
            "role": _role(kind, item.get("role"), sequential=bool(item.get("sequential", False)),
                          semantic=item.get("semantic_class")),
            "parent": parent, "features": _feature_map(item),
        })
    groups = []
    hierarchy_edges = []
    for item in graph.get("hierarchy", []):
        parent = item.get("parent")
        groups.append({"id": str(item["id"]), "kind": "arch:" + str(item.get("kind", "unknown")),
                       "parent": parent})
        if parent is not None:
            hierarchy_edges.append([parent, str(item["id"])])
    edges = []
    for edge in graph.get("edges", []):
        edges.append({"src": str(edge["src"]), "dst": str(edge["dst"]),
                      "relation": _edge_relation(edge, "monolith-architecture-v03"),
                      "width": edge.get("width")})
    # The candidate is inference-only and never enters a source or label corpus.
    return {
        "schema_version": "monolith-universal-hw-graph-v1",
        "source_schema_version": "monolith-architecture-v03",
        "record_id": candidate_id,
        "split": "inference",
        "provenance": {"family": "generated_matmul_inference", "parent_design": "generated_matmul_inference",
                       "design_id": candidate_id, "authentic_source": False,
                       "provenance_kind": "generated_architecture_candidate", "inference_only": True},
        "source_reference": {"path": "generated-inference-only", "line": None,
                             "record_sha256": _digest(graph), "source_netlist_sha256": None, "view_id": None},
        "nodes": nodes,
        "edges": edges,
        "groups": groups,
        "hierarchy_edges": hierarchy_edges,
        "condition": {"values": {"technology_id": 1.0, "library_id": 1.0},
                      "source": "Same Nangate45 typical research-library ID as the Stage-A source corpus."},
        "measurement_labels": {},
        "admission": {"authentic_source": False, "training_eligible": False,
                      "quality_tier": "generated_inference_candidate", "inference_only": True},
    }


class MaskedTypePrior:
    def __init__(self, checkpoint_path: Path, initial_path: Path, corpus_sha256: str,
                 metadata: dict, config: GraphTransformerConfig, device: torch.device, seed: int):
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        initial = torch.load(initial_path, map_location="cpu", weights_only=False)
        if saved.get("identity", {}).get("corpus_sha256") != corpus_sha256:
            raise ValueError("Stage-A checkpoint does not match the audited source-architecture corpus")
        if saved.get("model_config") != initial.get("model_config") or initial.get("vocabulary") != metadata:
            raise ValueError("Trained and random Transformer controls do not share a vocabulary/configuration")
        self.metadata, self.config, self.device, self.seed = metadata, config, device, seed
        self.models = {}
        for name, state in (("trained", saved["model_state"]), ("random", initial["model_state"])):
            model = HierarchicalGraphTransformer(config)
            model.load_state_dict(state)
            model.to(device).eval()
            self.models[name] = model
        self.checkpoint_hashes = {"trained": _sha(checkpoint_path), "random": _sha(initial_path)}

    @torch.no_grad()
    def score(self, graph: dict, candidate_id: str, control: str) -> dict:
        record = _universal_candidate(graph, candidate_id)
        encoded = _encode_record(record, self.metadata)
        known = [index for index, value in enumerate(encoded["node_kind"]) if int(value) != 0]
        total = len(encoded["node_kind"])
        coverage = len(known) / max(1, total)
        if len(known) < 2:
            return {"score": None, "scored_masked_nodes": 0, "known_type_coverage": coverage,
                    "unknown_node_types": sorted({node["kind"] for node in record["nodes"]
                                                   if node["kind"] not in self.metadata["node_kinds"]})}
        model = self.models[control]
        repeat_losses = []
        repeat_counts = []
        for repeat in range(3):
            local_seed = int(_digest([self.seed, candidate_id, control, repeat])[:8], 16)
            rng = random.Random(local_seed)
            amount = min(len(known), max(1, round(len(known) * 0.15)))
            mask = set(rng.sample(known, amount))
            tensors = _collate([encoded], self.metadata, [mask])
            model_input = {key: value.to(self.device) for key, value in tensors.items()
                           if key not in {"target_kind", "target_features", "mask_targets", "target_feature_mask"}}
            output = model(model_input)
            targets = tensors["target_kind"].to(self.device)
            selected = tensors["mask_targets"].to(self.device) & (targets != 0)
            logits = output["node_kind_logits"][selected]
            labels = targets[selected]
            if not len(labels):
                raise ValueError("Pseudo-likelihood mask did not include a known node type")
            repeat_losses.append(float(F.cross_entropy(logits, labels).cpu()))
            repeat_counts.append(int(len(labels)))
        return {"score": float(np.mean(repeat_losses)), "repeat_loss": repeat_losses,
                "scored_masked_nodes": repeat_counts, "known_type_coverage": coverage,
                "unknown_node_types": sorted({node["kind"] for node in record["nodes"]
                                               if node["kind"] not in self.metadata["node_kinds"]}),
                "interpretation": "Lower mean masked-node-type cross-entropy means the source-pretrained model reconstructs more of this graph's node types from its observed context; it is not a PPA estimate."}


def _proposal_pool(size: int, slot: int, pool_size: int, seed: int, checkpoint: Path,
                   constraints: dict, device: str) -> list[dict]:
    workload = matmul_workload(size)
    rows = []
    for pool_index in range(pool_size):
        proposal_seed = int(_digest([seed, slot, pool_index, "trained_vae_candidate_pool"])[:8], 16)
        sampled = sample_architecture_decisions(size, proposal_seed, "trained", checkpoint,
                                                constraints, device=device)
        graph = build_architecture(workload, sampled["decisions"], constraints=constraints)
        validation = validate_architecture(graph)
        if not validation.get("valid"):
            raise ValueError(f"Shared composer returned an invalid candidate: {validation.get('errors')}")
        candidate_id = _digest({"graph": graph, "pool_index": pool_index, "proposal_seed": proposal_seed})
        rows.append({"slot": slot, "pool_index": pool_index, "proposal_seed": proposal_seed,
                     "candidate_id": candidate_id, "architecture_fingerprint": architecture_fingerprint(graph),
                     "architecture": graph, "decisions": sampled["decisions"],
                     "composer_trace": sampled["decision_trace"], "composer_provenance": sampled["provenance"],
                     "validation": validation, "universal_record": _universal_candidate(graph, candidate_id)})
    return rows


def _policy_index(policy: str, pool: list[dict], seed: int, prior: MaskedTypePrior) -> tuple[int, dict]:
    if policy == "trained_vae_first":
        return 0, {"selection": "first draw from the trained v0.3 VAE shared-grammar generator"}
    if policy == "uniform_from_shared_pool":
        index = int(_digest([seed, "uniform-pool-selection"])[:8], 16) % len(pool)
        return index, {"selection": "uniform pool member by deterministic hash; matched proposal pool"}
    control = "trained" if policy == "transformer_prior" else "random"
    scores = [prior.score(row["architecture"], row["candidate_id"], control) for row in pool]
    eligible = [(row["pool_index"], score) for row, score in zip(pool, scores) if score["score"] is not None]
    if not eligible:
        index = 0
        reason = "no candidate had sufficient known node-type coverage; fell back to first VAE sample"
    else:
        index = min(eligible, key=lambda item: (item[1]["score"], item[0]))[0]
        reason = "minimum mean of three deterministic masked-node-kind cross-entropy probes"
    return index, {"selection": reason, "transformer_control": control, "candidate_scores": scores,
                   "score_checkpoint_sha256": prior.checkpoint_hashes[control]}


def _evaluate(graph: dict, root: Path, *, seed: int, samples: int, timeout: float, constraints: dict) -> dict:
    from monolith.architecture_search import measured_metrics as _measured
    evaluation = evaluate_architecture(graph, root / "evaluation-cache", seed=seed, samples=samples,
                                       timeout=timeout, resume=True, constraints=constraints)
    return {"evaluation": evaluation, "measured": _measured(evaluation)}


def _summarize(policy_rows: list[dict]) -> dict:
    outcomes = [row for row in policy_rows if row.get("evaluation", {}).get("status") == "complete"]
    eligible = [row for row in outcomes if row.get("measured", {}).get("eligible") is True]
    closed = [row for row in eligible if row.get("measured", {}).get("timing_closed") is True]
    objectives = {}
    for key in ("area", "cycles", "execution_ns", "operating_period_ns"):
        values = [row["measured"].get(key) for row in eligible if row["measured"].get(key) is not None]
        objectives[key] = {"count": len(values), "best": min(values) if values else None,
                           "median": float(np.median(values)) if values else None,
                           "values": values}
    return {"selection_count": len(policy_rows), "completed_evaluations": len(outcomes),
            "verified_candidates": sum(row.get("evaluation", {}).get("functional_passed") is True for row in policy_rows),
            "synthesized_candidates": sum(row.get("evaluation", {}).get("synthesized") is True for row in policy_rows),
            "eligible_area_cycle_measurements": len(eligible), "timing_closed_measurements": len(closed),
            "objectives": objectives,
            "verification_status_counts": dict(Counter(row.get("evaluation", {}).get("status", "not_run") for row in policy_rows)),
            "evaluation_cost": {key: sum((row.get("evaluation", {}).get("cost") or {}).get(key, 0)
                                           for row in policy_rows)
                                for key in ("synthesis_requests", "new_synthesis_calls", "verification_requests",
                                            "new_verification_calls", "timing_requests", "new_timing_calls",
                                            "new_tool_invocations", "recorded_tool_invocations")}}


def run(*, output_dir: Path, matrix_size: int = 2, seed: int = 11, slots: int = 8,
        pool_size: int = 4, samples: int = 8, timeout: float = 180,
        device: str = "cpu", resume: bool = True) -> dict:
    if matrix_size not in {2, 4, 8} or slots < 1 or pool_size < 2:
        raise ValueError("Use matrix size 2, 4 or 8, positive slots and at least a two-candidate pool")
    if samples < 1 or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Evaluation samples and timeout must be positive")
    torch.set_num_threads(2)
    device_obj = torch.device("mps" if device == "auto" and torch.backends.mps.is_available() else
                              ("cpu" if device == "auto" else device))
    source_corpus = V1 / "dataset/source-architecture/graphs.jsonl"
    source_manifest = V1 / "dataset/source-architecture/manifest.json"
    stage_a_dir = V1 / "training/source-architecture-conditioned-pilot"
    stage_a_checkpoint = stage_a_dir / "checkpoint.pt"
    stage_a_initial = stage_a_dir / "initial.pt"
    generator_checkpoint = ROOT / "runs/monolith-v0.3/architecture-checkpoints/latest.pt"
    for path in (source_corpus, source_manifest, stage_a_checkpoint, stage_a_initial, generator_checkpoint):
        if not path.is_file():
            raise FileNotFoundError(path)
    corpus_sha = _sha(source_corpus)
    manifest = json.loads(source_manifest.read_text())
    if manifest.get("corpus_sha256") != corpus_sha:
        raise ValueError("Source architecture corpus differs from its admitted manifest")
    stage_a = torch.load(stage_a_checkpoint, map_location="cpu", weights_only=False)
    config = GraphTransformerConfig(**stage_a["model_config"])
    prior = MaskedTypePrior(stage_a_checkpoint, stage_a_initial, corpus_sha,
                            stage_a["metadata"], config, device_obj, seed)
    constraints = architecture_constraints(matrix_size)

    identities = {
        "search": "monolith-v1-transformer-prior-rerank-pilot-v1",
        "matrix_size": matrix_size, "workload": matmul_workload(matrix_size), "seed": seed,
        "selected_evaluations_per_policy": slots, "candidate_pool_size_per_slot": pool_size,
        "generated_candidates_per_policy_equivalent": slots * pool_size,
        "evaluation_samples": samples, "timeout_seconds": timeout,
        "constraints": constraints, "policies": list(POLICIES),
        "candidate_generator": str(generator_checkpoint), "candidate_generator_sha256": _sha(generator_checkpoint),
        "source_corpus_sha256": corpus_sha,
        "stage_a_checkpoint_sha256": _sha(stage_a_checkpoint),
        "stage_a_initial_checkpoint_sha256": _sha(stage_a_initial),
        "source_prior_score": "mean masked node-kind cross-entropy over three deterministic 15%-node masks; unknown node types omitted and coverage logged",
        "shared_candidate_generation": "Each policy selects from exactly the same per-slot pool from the trained v0.3 constructive VAE; contract is preserved by the shared composer and validator.",
        "selection_information": "No EDA evaluation results or PPA labels are used to choose candidates; the test backend is used only after selection.",
    }
    identities["campaign_digest"] = _digest(identities)
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    campaign_path = output_dir / "campaign.json"
    if campaign_path.exists():
        existing = json.loads(campaign_path.read_text())
        if existing != identities:
            raise ValueError("Existing Transformer prior pilot has a different configuration or model identity")
        if not resume:
            raise FileExistsError(f"Campaign already exists at {output_dir}")
    else:
        _write(campaign_path, identities)

    pool_path = output_dir / "candidate-pools.jsonl"
    if pool_path.exists():
        pools_flat = _read_jsonl(pool_path)
        pools_by_slot = {slot: [] for slot in range(slots)}
        for row in pools_flat:
            if row.get("campaign_digest") != identities["campaign_digest"]:
                raise ValueError("Saved candidate pool belongs to another campaign")
            slot = row["slot"]
            candidate = {key: value for key, value in row.items() if key not in {"campaign_digest"}}
            pools_by_slot[slot].append(candidate)
        if any(len(pools_by_slot[slot]) != pool_size for slot in range(slots)):
            raise ValueError("Saved candidate pool is incomplete")
    else:
        pools_by_slot = {slot: _proposal_pool(matrix_size, slot, pool_size, seed,
                                               generator_checkpoint, constraints, str(device_obj))
                         for slot in range(slots)}
        flat = [{"campaign_digest": identities["campaign_digest"], **row}
                for slot in range(slots) for row in pools_by_slot[slot]]
        _write_jsonl(pool_path, flat)
    pool_sha = _sha(pool_path)

    selection_dir = output_dir / "selections"
    started = time.monotonic()
    selected_flat = []
    for policy in POLICIES:
        for slot in range(slots):
            selection_path = selection_dir / policy / f"slot-{slot:03d}.json"
            if selection_path.exists():
                saved = json.loads(selection_path.read_text())
                if saved.get("campaign_digest") != identities["campaign_digest"]:
                    raise ValueError("Saved policy selection belongs to another campaign")
                if saved.get("evaluation") is not None:
                    selected_flat.append(saved)
                    continue
            else:
                pool = pools_by_slot[slot]
                pool_seed = int(_digest([seed, slot, policy, "policy-selection"])[:8], 16)
                index, selection_audit = _policy_index(policy, pool, pool_seed, prior)
                chosen = pool[index]
                saved = {"campaign_digest": identities["campaign_digest"], "policy": policy,
                         "slot": slot, "selected_candidate_id": chosen["candidate_id"],
                         "selected_pool_index": index,
                         "selected_architecture_fingerprint": chosen["architecture_fingerprint"],
                         "selection_audit": selection_audit,
                         "architecture": chosen["architecture"], "validation": chosen["validation"],
                         "inference_only": True, "authentic_training_record": False,
                         "evaluation": None, "measured": None}
                _write(selection_path, saved)
            evaluated = _evaluate(saved["architecture"], output_dir, seed=seed, samples=samples,
                                  timeout=timeout, constraints=constraints)
            saved.update(evaluated)
            _write(selection_path, saved)
            selected_flat.append(saved)
            _write(output_dir / "progress.json", {"completed_policy_selections": len(selected_flat),
                                                   "planned_policy_selections": slots * len(POLICIES),
                                                   "latest_policy": policy, "latest_slot": slot,
                                                   "candidate_pool_sha256": pool_sha})

    rows_by_policy = {policy: [row for row in selected_flat if row["policy"] == policy]
                      for policy in POLICIES}
    best_rows = {}
    for policy, rows in rows_by_policy.items():
        eligible = [row for row in rows if row.get("measured", {}).get("eligible") is True]
        best_rows[policy] = min(eligible, key=lambda row: (row["measured"].get("area", math.inf),
                                                           row["measured"].get("cycles", math.inf))) if eligible else None
    summary = {
        "schema_version": "monolith-v1-transformer-prior-rerank-summary-v1",
        "status": "complete" if len(selected_flat) == slots * len(POLICIES) else "incomplete",
        "campaign": identities,
        "candidate_pool_file": str(pool_path), "candidate_pool_sha256": pool_sha,
        "candidate_count": slots * pool_size,
        "candidate_validity": {"count": sum(bool(row["validation"].get("valid"))
                                            for rows in pools_by_slot.values() for row in rows),
                               "invalid_candidates": sum(not bool(row["validation"].get("valid"))
                                                         for rows in pools_by_slot.values() for row in rows),
                               "unique_architecture_fingerprints": len({row["architecture_fingerprint"]
                                                                         for rows in pools_by_slot.values() for row in rows})},
        "policies": {policy: {**_summarize(rows), "best_area_cycles_candidate": best_rows[policy]}
                     for policy, rows in rows_by_policy.items()},
        "paired_slots": [
            {"slot": slot,
             "candidate_pool_fingerprints": [row["architecture_fingerprint"] for row in pools_by_slot[slot]],
             "selected": {policy: next((row["selected_architecture_fingerprint"] for row in rows_by_policy[policy]
                                         if row["slot"] == slot), None) for policy in POLICIES}}
            for slot in range(slots)],
        "elapsed_seconds": time.monotonic() - started,
        "interpretation": "All policies receive the same trained-VAE candidate pool and the same selected-evaluation budget. The first-sample VAE baseline, uniform pool control, trained Transformer reconstruction prior, and random-initialized Transformer control differ only in candidate selection. Results apply to one bounded matmul workload and do not establish broad generalization or a PPA model.",
        "limitations": [
            "This is a model-guided selection experiment over a fixed matmul grammar; it does not invent outside that workload/operator language.",
            "The Transformer score is graph reconstruction compatibility, not synthesis-label prediction; its ranking quality must be judged solely by the measured EDA outcomes.",
            "Generated graphs are inference-only and excluded from authentic-source training data.",
            "Only selected candidates are functionally checked and synthesized; the unselected members of the shared candidate pools are not counted as verified designs.",
            "The generic library and backend metrics are research estimates; timing is usable only when the independent evaluator closes timing with measured cycles.",
        ],
    }
    _write_jsonl(output_dir / "selected-observations.jsonl", selected_flat)
    _write(output_dir / "summary.json", summary)
    return summary


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=V1 / "search/transformer-prior-rerank-pilot")
    parser.add_argument("--matrix-size", type=int, default=2, choices=(2, 4, 8))
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--slots", type=int, default=8)
    parser.add_argument("--pool-size", type=int, default=4)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="cpu")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    summary = run(output_dir=args.output_dir, matrix_size=args.matrix_size, seed=args.seed,
                  slots=args.slots, pool_size=args.pool_size, samples=args.samples,
                  timeout=args.timeout, device=args.device, resume=not args.no_resume)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
