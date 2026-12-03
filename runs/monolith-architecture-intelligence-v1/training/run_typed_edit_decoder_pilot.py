"""Generate and evaluate matched-budget held-out N=2 decoder proposals."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from statistics import median

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
V1 = ROOT / "runs/monolith-architecture-intelligence-v1"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from monolith.architecture_compiler import COMPILER_VERSION, compile_architecture  # noqa: E402
from monolith.architecture_evaluation import evaluate_architecture  # noqa: E402
from monolith.architecture_graph import architecture_fingerprint  # noqa: E402
from monolith.architecture_search import measured_metrics  # noqa: E402
from typed_edit_decoder import (  # noqa: E402
    OBJECTIVES,
    TypedEditDecoder,
    decode_proposal,
    encode_architecture,
    load_measured_candidates,
    load_stage_a_encoder,
    score_valid_compositions,
    sha256_file,
)


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rtl_hashes(artifact: dict) -> dict:
    files = artifact.get("rtl_files", artifact.get("files", []))
    return {str(Path(path).name): sha(Path(path)) for path in files}


def load_decoder(checkpoint_path: Path, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["model_config"]
    model = TypedEditDecoder(**config)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    return model, checkpoint


def summarize(rows: list[dict], known_fingerprints: set[str], source_by_id: dict[str, dict],
              policies: tuple[str, ...]) -> dict:
    result = {}
    for policy in policies:
        selected = [row for row in rows if row["policy"] == policy]
        evaluated = [row for row in selected if row.get("evaluation", {}).get("status") == "complete"]
        eligible = [row for row in evaluated if row.get("measured", {}).get("eligible") is True]
        closed = [row for row in eligible if row["measured"].get("timing_closed") is True]
        areas = [row["measured"]["area"] for row in eligible if row["measured"].get("area") is not None]
        cycles = [row["measured"]["cycles"] for row in eligible if row["measured"].get("cycles") is not None]
        paired = []
        for row in eligible:
            source = source_by_id[row["source_id"]]["metrics"]
            output = row["measured"]
            paired.append({"source_area": source["area"], "candidate_area": output["area"],
                           "area_delta": output["area"] - source["area"],
                           "source_cycles": source["cycles"], "candidate_cycles": output["cycles"],
                           "cycles_delta": output["cycles"] - source["cycles"]})
        result[policy] = {
            "proposal_count": len(selected), "completed_evaluations": len(evaluated),
            "verified": sum(row.get("evaluation", {}).get("functional_passed") is True for row in selected),
            "synthesized": sum(row.get("evaluation", {}).get("synthesized") is True for row in selected),
            "timing_closed": len(closed), "area_best": min(areas) if areas else None,
            "area_median": median(areas) if areas else None,
            "cycles_best": min(cycles) if cycles else None,
            "cycles_median": median(cycles) if cycles else None,
            "unique_generated_fingerprints": len({row["candidate_fingerprint"] for row in selected}),
            "unique_new_architectures_vs_all_seed11_and_seed23_pool_rows": len({
                row["candidate_fingerprint"] for row in selected
                if row["candidate_fingerprint"] not in known_fingerprints}),
            "paired_to_seed23_input": paired,
            "evaluation_cost": {key: sum((row.get("evaluation", {}).get("cost") or {}).get(key, 0)
                                           for row in selected)
                                for key in ("new_synthesis_calls", "new_verification_calls",
                                            "new_timing_calls", "new_tool_invocations")},
        }
    return result


def run(*, checkpoint_path: Path | None = None, output_dir: Path | None = None,
        slots: int = 8, seed: int = 23, samples: int = 8, timeout: float = 180,
        device_name: str = "cpu", explore: bool = False) -> dict:
    if slots < 2 or samples < 1 or timeout <= 0:
        raise ValueError("Use at least two matched slots, positive samples and a positive timeout")
    checkpoint_path = checkpoint_path or HERE / "typed-edit-decoder-pilot/checkpoint.pt"
    output_dir = output_dir or V1 / "search" / ("typed-edit-decoder-sampling-seed23" if explore
                                                 else "typed-edit-decoder-seed23")
    device = torch.device(device_name)
    torch.set_num_threads(2)
    model, saved = load_decoder(checkpoint_path, device)
    stage_a_checkpoint = HERE / "source-architecture-conditioned-pilot/checkpoint.pt"
    source_corpus = V1 / "dataset/source-architecture/graphs.jsonl"
    encoder, metadata, _, source_corpus_sha = load_stage_a_encoder(
        stage_a_checkpoint, source_corpus, device)
    if saved["identity"].get("source_architecture_corpus_sha256") != source_corpus_sha:
        raise ValueError("Decoder and Stage-A graph encoder were trained against different source corpora")

    train_search = V1 / "search/transformer-prior-rerank-pilot"
    test_search = V1 / "search/transformer-prior-rerank-seed23"
    train_rows = load_measured_candidates(train_search)
    test_rows = load_measured_candidates(test_search)
    known_fingerprints = {row["architecture_fingerprint"] for row in (*train_rows, *test_rows)}
    heldout_ids = {row["candidate_id"] for row in test_rows}
    if heldout_ids & {row["candidate_id"] for row in train_rows}:
        raise ValueError("Seed-11 and seed-23 proposal pools share candidate identifiers")
    constraints = deepcopy(saved["constraints"])
    catalogs = saved["catalogs"]
    source_by_id = {row["candidate_id"]: row for row in test_rows}
    # The eight source contexts were reserved by the prior seed-23 pilot; this
    # run uses the same number of proposal slots for the learned and uniform
    # action policies, with four area and four latency objectives.
    selected_sources = test_rows[:slots]
    if len(selected_sources) != slots:
        raise ValueError("The held-out seed-23 pool does not have enough measured source contexts")
    objectives = [OBJECTIVES[index % len(OBJECTIVES)] for index in range(slots)]
    rows = []
    policies = (("decoder_search", "uniform_search") if explore
                else ("decoder", "uniform"))
    seen_by_policy = {policy: set() for policy in policies}
    campaign = {
        "protocol": ("monolith-v1-typed-edit-decoder-exploration-v1" if explore
                     else "monolith-v1-typed-edit-decoder-heldout-pilot-v1"),
        "matrix_size": 2, "seed": seed, "slots_per_policy": slots,
        "objective_schedule": objectives, "samples_per_candidate": samples,
        "timeout_seconds": timeout, "constraints": constraints,
        "policies": list(policies),
        "decoder_checkpoint_sha256": sha256_file(checkpoint_path),
        "stage_a_checkpoint_sha256": sha256_file(stage_a_checkpoint),
        "source_architecture_corpus_sha256": source_corpus_sha,
        "training_pool_sha256": saved["identity"]["seed11_candidate_pool_sha256"],
        "heldout_pool_sha256": sha256_file(test_search / "candidate-pools.jsonl"),
        "selection_information": "Only source graph, contract and constraints are available during proposal generation. EDA is run after all raw proposals are durably written.",
        "proposal_method": ("autoregressive typed operations; per-action arguments are contract-masked"
                            + ("; temperature-0.8 sampling and full-architecture novelty rejection" if explore else "")),
        "uniform_baseline": "uniform choice among contract-valid operation types and action arguments from the same training action catalogs",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    campaign_path = output_dir / "campaign.json"
    if campaign_path.exists() and json.loads(campaign_path.read_text()) != campaign:
        raise ValueError("Existing typed-decoder campaign identity differs; choose a new output directory")
    write_json(campaign_path, campaign)

    proposal_started = time.perf_counter()
    for slot, (source, objective) in enumerate(zip(selected_sources, objectives)):
        memory, memory_mask = encode_architecture(source["architecture"], source["candidate_id"],
                                                  encoder, metadata, device)
        for policy in policies:
            search_metadata = None
            if explore:
                compositions = score_valid_compositions(
                    model, memory, memory_mask, objective, source["decisions"],
                    catalogs, constraints)
                unique = {}
                for item in compositions:
                    fingerprint = item["candidate_fingerprint"]
                    if fingerprint not in unique or item["log_probability"] > unique[fingerprint]["log_probability"]:
                        unique[fingerprint] = item
                available = [item for fingerprint, item in unique.items()
                             if fingerprint not in known_fingerprints]
                ranked = sorted(available, key=lambda item: (-item["log_probability"],
                                                             item["candidate_fingerprint"]))
                if policy == "decoder_search" and ranked:
                    proposal = ranked[0]
                elif policy == "uniform_search" and ranked:
                    uniform_seed = int(hashlib.sha256(f"{seed}:{slot}:{policy}".encode()).hexdigest()[:8], 16)
                    proposal = random.Random(uniform_seed).choice(ranked)
                else:
                    fallback = sorted(unique.values(), key=lambda item: (-item["log_probability"],
                                                                         item["candidate_fingerprint"]))
                    if not fallback:
                        raise RuntimeError("No contract-valid edit composition was available")
                    proposal = fallback[0]
                search_metadata = {
                    "valid_action_pair_count": len(compositions),
                    "unique_valid_architecture_count": len(unique),
                    "unseen_novel_architecture_count": len(ranked),
                    "selection_rank_by_decoder_score": (ranked.index(proposal) + 1) if proposal in ranked else None,
                    "selection_log_probability": proposal["log_probability"],
                    "structural_novelty_filter": "exclude every seed11 and seed23 pool fingerprint; repeated new designs remain eligible",
                }
                proposal = {**proposal, "policy": policy, "search_metadata": search_metadata}
            else:
                proposal = decode_proposal(model, memory, memory_mask, objective,
                                           source["decisions"], catalogs, constraints,
                                           policy=policy,
                                           seed=int(hashlib.sha256(f"{seed}:{slot}:{policy}".encode()).hexdigest()[:8], 16))
            graph = proposal["architecture"]
            fingerprint = architecture_fingerprint(graph)
            candidate_id = hashlib.sha256(json.dumps(
                {"policy": policy, "slot": slot, "source_id": source["candidate_id"],
                 "objective": objective, "graph": graph}, sort_keys=True,
                separators=(",", ":"), allow_nan=False).encode()).hexdigest()
            rows.append({"slot": slot, "policy": policy, "source_id": source["candidate_id"],
                         "source_metrics": source["metrics"], "objective": objective,
                         "candidate_id": candidate_id, "candidate_fingerprint": fingerprint,
                         "structurally_novel_vs_seed11_and_seed23_pools": fingerprint not in known_fingerprints,
                         "search_metadata": search_metadata,
                         "proposal": proposal, "architecture": graph,
                         "provenance_tier": "D_generated_descendant_inference_only",
                         "training_eligible": False})
            seen_by_policy[policy].add(fingerprint)
    proposal_seconds = time.perf_counter() - proposal_started
    write_jsonl(output_dir / "raw-proposals.jsonl", rows)

    # Compile all proposals once before evaluation and replay the first RTL in a
    # clean directory. The evaluator subsequently compiles its own receipt.
    determinism = None
    for index, row in enumerate(rows):
        candidate_id = row["candidate_id"]
        compile_dir = output_dir / "compiler" / candidate_id
        artifact = compile_architecture(row["architecture"], compile_dir, resume=True)
        row["compiler_receipt"] = {"status": artifact.get("status"),
                                   "compiler_version": COMPILER_VERSION,
                                   "compiler_sha256": sha(Path(compile_architecture.__code__.co_filename)),
                                   "rtl_sha256": rtl_hashes(artifact),
                                   "receipt_path": str(compile_dir / "compile.json")}
        if artifact.get("status") != "complete":
            raise ValueError(f"Deterministic RTL compiler rejected proposal {candidate_id}")
        if index == 0:
            replay = compile_architecture(row["architecture"],
                                          output_dir / "compiler-determinism-replay" / candidate_id,
                                          resume=False)
            determinism = {"first_rtl_sha256": rtl_hashes(artifact),
                           "replay_rtl_sha256": rtl_hashes(replay),
                           "deterministic": rtl_hashes(artifact) == rtl_hashes(replay),
                           "compiler_version": COMPILER_VERSION,
                           "compiler_sha256": sha(Path(compile_architecture.__code__.co_filename))}
            if not determinism["deterministic"]:
                raise ValueError("Two clean compiler runs emitted different RTL bytes")
    write_jsonl(output_dir / "raw-proposals.jsonl", rows)

    for row in rows:
        evaluation = evaluate_architecture(row["architecture"], output_dir / "evaluation-cache",
                                           seed=seed, samples=samples, timeout=timeout,
                                           resume=True, constraints=constraints)
        row["evaluation"] = evaluation
        row["measured"] = measured_metrics(evaluation)
        write_jsonl(output_dir / "candidate-evaluations.jsonl", rows)
        write_json(output_dir / "progress.json", {
            "completed": sum("evaluation" in item for item in rows),
            "total": len(rows), "last_candidate_id": row["candidate_id"],
            "evaluation_status": evaluation.get("status"),
        })

    summary = {
        "protocol": campaign["protocol"], "status": "complete",
        "decoder_training_summary": saved["summary"],
        "proposal_generation_seconds": proposal_seconds,
        "rtl_compiler_determinism": determinism,
        "proposal_count": len(rows), "source_contexts": len(selected_sources),
        "all_proposals_contract_valid": all(row["proposal"]["validation"].get("valid") is True
                                             and row["proposal"]["validation"].get("symbolic_correct") is True
                                             for row in rows),
        "policies": summarize(rows, known_fingerprints, source_by_id, policies),
        "limitations": [
            "The model was trained from 24 Tier-D generated descendants, not authentic source architectures.",
            "Action values are bounded to individually observed candidate components; only their combinations can be novel in this pilot.",
            "Verification is the existing independent finite transaction simulation; this campaign does not add formal sequential equivalence proofs.",
            "Timing is pre-layout OpenSTA; no placed-and-routed area, power, or silicon performance was measured.",
        ],
    }
    write_json(output_dir / "summary.json", summary)
    write_jsonl(output_dir / "candidate-evaluations.jsonl", rows)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--slots", type=int, default=8)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--explore", action="store_true",
                        help="Sample decoder arguments and reject full architectures in either source pool")
    args = parser.parse_args()
    print(json.dumps(run(checkpoint_path=args.checkpoint, output_dir=args.output_dir,
                         slots=args.slots, seed=args.seed, samples=args.samples,
                         timeout=args.timeout, device_name=args.device, explore=args.explore),
                     sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
