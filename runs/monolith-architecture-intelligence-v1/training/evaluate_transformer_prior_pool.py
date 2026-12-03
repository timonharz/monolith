"""Measure every N=2 candidate from the shared pool, including unselected ones."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
V1 = ROOT / "runs/monolith-architecture-intelligence-v1"
sys.path.insert(0, str(ROOT))
from monolith.architecture_evaluation import evaluate_architecture  # noqa: E402
from monolith.architecture_search import measured_metrics  # noqa: E402


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def run(output_dir: Path, *, resume: bool = True) -> dict:
    output_dir = output_dir.resolve()
    campaign_path = output_dir / "campaign.json"
    pool_path = output_dir / "candidate-pools.jsonl"
    if not campaign_path.is_file() or not pool_path.is_file():
        raise FileNotFoundError("The parent Transformer-prior candidate-pool campaign is incomplete")
    campaign = json.loads(campaign_path.read_text())
    pools = read_jsonl(pool_path)
    if sha(pool_path) != json.loads((output_dir / "summary.json").read_text())["candidate_pool_sha256"]:
        raise ValueError("Candidate pool differs from its completed search summary")
    if any(row.get("campaign_digest") != campaign.get("campaign_digest") for row in pools):
        raise ValueError("A candidate belongs to a different campaign")
    expected = campaign["selected_evaluations_per_policy"] * campaign["candidate_pool_size_per_slot"]
    if len(pools) != expected or len({row["candidate_id"] for row in pools}) != expected:
        raise ValueError("The parent campaign does not contain the expected unique candidate pool")

    result_path = output_dir / "candidate-pool-evaluations.jsonl"
    summary_path = output_dir / "candidate-pool-outcomes.json"
    saved_rows = read_jsonl(result_path)
    saved = {row["candidate_id"]: row for row in saved_rows}
    config = {"schema_version": "monolith-v1-generated-candidate-pool-evaluation-v1",
              "parent_campaign_digest": campaign["campaign_digest"],
              "candidate_pool_sha256": sha(pool_path),
              "candidate_count": expected,
              "seed": campaign["seed"], "samples": campaign["evaluation_samples"],
              "timeout_seconds": campaign["timeout_seconds"],
              "constraints": campaign["constraints"],
              "technology_context": "Same Nangate45 typical current evaluator context as the parent search campaign.",
              "provenance_tier": "D_generated_descendant_inference_only",
              "training_eligible": False}
    config_digest = digest(config)
    if summary_path.exists():
        previous = json.loads(summary_path.read_text())
        for key, value in config.items():
            if previous.get(key) != value:
                raise ValueError("Existing full-pool outcome campaign changed identity")
        if previous.get("status") == "complete" and not resume:
            raise FileExistsError(summary_path)
    elif not resume and result_path.exists():
        raise FileExistsError(result_path)

    started = time.monotonic()
    for index, candidate in enumerate(pools):
        candidate_id = candidate["candidate_id"]
        current = saved.get(candidate_id)
        if current and current.get("evaluation", {}).get("status") == "complete":
            continue
        if candidate.get("validation", {}).get("valid") is not True:
            raise ValueError(f"Candidate was not hard-contract-valid: {candidate_id}")
        evaluation = evaluate_architecture(candidate["architecture"], output_dir / "evaluation-cache",
            seed=config["seed"], samples=config["samples"], timeout=config["timeout_seconds"], resume=True,
            constraints=config["constraints"])
        row = {"candidate_id": candidate_id, "slot": candidate["slot"],
               "pool_index": candidate["pool_index"],
               "architecture_fingerprint": candidate["architecture_fingerprint"],
               "candidate_body_sha256": digest(candidate["architecture"]),
               "composer_method": "trained_v0.3_vae_shared_grammar",
               "provenance_tier": config["provenance_tier"], "training_eligible": False,
               "authentic_training_record": False, "contract_validation": candidate["validation"],
               "evaluation": evaluation, "measured": measured_metrics(evaluation)}
        saved[candidate_id] = row
        ordered = [saved[row["candidate_id"]] for row in pools if row["candidate_id"] in saved]
        write_jsonl(result_path, ordered)
        write_json(output_dir / "candidate-pool-progress.json", {
            "campaign_digest": campaign["campaign_digest"],
            "completed_candidate_evaluations": len(saved), "planned_candidate_evaluations": expected,
            "latest_candidate_id": candidate_id, "latest_pool_position": index})

    rows = [saved[row["candidate_id"]] for row in pools]
    statuses = Counter(row["evaluation"].get("status", "missing") for row in rows)
    eligible = [row for row in rows if row.get("measured", {}).get("eligible") is True]
    timings = [row for row in rows if row.get("measured", {}).get("timing_closed") is True]
    total_cost = {key: sum((row["evaluation"].get("cost") or {}).get(key, 0) for row in rows)
                  for key in ("synthesis_requests", "new_synthesis_calls", "verification_requests",
                              "new_verification_calls", "timing_requests", "new_timing_calls",
                              "new_tool_invocations", "recorded_tool_invocations")}
    metrics = {}
    metric_sources = {
        "area": lambda row: row.get("measured", {}).get("area"),
        "latency_cycles": lambda row: row.get("measured", {}).get("cycles"),
        "initiation_interval_cycles": lambda row: row["evaluation"].get("metrics", {}).get("initiation_interval_cycles"),
        "execution_ns": lambda row: row.get("measured", {}).get("execution_ns"),
        "matrices_per_second": lambda row: row["evaluation"].get("metrics", {}).get("estimated_matrices_per_second"),
    }
    for name, get_value in metric_sources.items():
        values = [get_value(row) for row in (timings if name in {"execution_ns", "matrices_per_second"} else eligible)]
        values = [float(value) for value in values if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)]
        metrics[name] = {"count": len(values), "minimum": min(values) if values else None,
                         "median": float(np.median(values)) if values else None,
                         "maximum": max(values) if values else None}
    summary = {**config, "config_digest": config_digest,
        "status": "complete" if len(rows) == expected and all(row["evaluation"].get("status") == "complete" for row in rows) else "incomplete",
        "candidate_evaluations": len(rows),
        "verification_passed": sum(row["evaluation"].get("functional_passed") is True for row in rows),
        "formal_proofs": sum(row["evaluation"].get("formal_proof") is True for row in rows),
        "synthesized": sum(row["evaluation"].get("synthesized") is True for row in rows),
        "area_latency_eligible": len(eligible), "timing_closed": len(timings),
        "status_counts": dict(statuses), "metrics": metrics, "total_cost": total_cost,
        "results_path": str(result_path), "results_sha256": sha(result_path),
        "elapsed_seconds": time.monotonic() - started,
        "limitations": [
            "All 32 designs share one matmul workload, one VAE generator family, one target library and one search seed; these are variants, not 32 independent architectures.",
            "Generated descendants remain Tier D and training-ineligible for the authentic-source corpus.",
            "Verification is finite independent simulation, not formal equivalence; timing is pre-layout and power is unavailable.",
        ]}
    write_json(summary_path, summary)
    return summary


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=V1 / "search/transformer-prior-rerank-pilot")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.output_dir, resume=not args.no_resume), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
