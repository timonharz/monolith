"""Re-evaluate the pinned public N=2 matmul references under the v1 pilot flow."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
V1 = ROOT / "runs/monolith-architecture-intelligence-v1"
sys.path.insert(0, str(ROOT))
from monolith.architecture_evaluation import evaluate_compiled_architecture  # noqa: E402


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def run(output_dir: Path, *, seed=11, samples=8, timeout=180):
    baseline_path = ROOT / "runs/monolith-v0.3/architecture-baselines/summary-v2.json"
    baseline_summary = json.loads(baseline_path.read_text())
    if baseline_summary.get("status") != "complete":
        raise ValueError("Pinned external-reference baseline manifest is incomplete")
    entries = [row for row in baseline_summary["entries"]
               if row["artifact"].get("matrix_size") == 2]
    if {row["artifact"].get("architecture") for row in entries} != {"sequential", "systolic"}:
        raise ValueError("Expected the sequential and systolic N=2 public reference baselines")
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / "reference-baselines.json"
    prior = json.loads(result_path.read_text()) if result_path.exists() else None
    baseline_manifest_sha = sha(baseline_path)
    config = {"schema_version": "monolith-v1-current-flow-reference-baseline-campaign-v1",
              "source_baseline_summary": str(baseline_path.relative_to(ROOT)),
              "source_baseline_summary_sha256": baseline_manifest_sha,
              "matrix_size": 2, "seed": seed, "samples": samples, "timeout_seconds": timeout,
              "technology": "Nangate45 typical", "evaluator": "monolith.architecture_evaluation.evaluate_compiled_architecture",
              "flow": "Current evaluator, compile/synthesis/timing backends, same workload protocol and constraints as the Transformer rerank pilot."}
    if prior:
        for key, value in config.items():
            if prior.get(key) != value:
                raise ValueError("Existing reference-baseline campaign identity changed")
        by_name = {row["architecture"]: row for row in prior.get("baselines", [])}
    else:
        by_name = {}
    started = time.monotonic()
    for entry in entries:
        artifact = entry["artifact"]
        name = artifact["architecture"]
        if name in by_name and by_name[name].get("evaluation", {}).get("status") == "complete":
            continue
        files = [Path(item) for item in artifact.get("files", [])]
        if not files:
            raise ValueError(f"Reference {name} has no actual RTL files")
        source_hashes = {}
        for source in files:
            if not source.is_file():
                raise FileNotFoundError(source)
            expected = artifact.get("artifact_sha256", {}).get(source.name)
            if expected is None or sha(source) != expected:
                raise ValueError(f"Reference RTL hash mismatch: {source}")
            source_hashes[str(source)] = expected
        source_manifest = Path(artifact["manifest_path"])
        manifest_digest = sha(source_manifest)
        request_artifact = {"files": [str(path.resolve()) for path in files], "top": artifact["top"],
                            "resource_accounting": artifact.get("resource_accounting", {})}
        evaluation = evaluate_compiled_architecture(
            request_artifact, size=2, run_dir=output_dir / "evaluation-cache",
            seed=seed, samples=samples, timeout=timeout, resume=True,
            constraints=entry["constraints"],
        )
        row = {
            "architecture": name,
            "reference_class": artifact.get("reference_class"),
            "repository": artifact.get("repository"),
            "source_commit": artifact.get("commit"),
            "license": artifact.get("license"),
            "source_baseline_manifest": str(source_manifest),
            "source_baseline_manifest_sha256": manifest_digest,
            "original_artifact_hashes": artifact.get("artifact_sha256"),
            "rtl_inputs": source_hashes,
            "constraints": entry["constraints"],
            "evaluation": evaluation,
        }
        by_name[name] = row
        write(result_path, {**config, "baselines": [by_name[key] for key in sorted(by_name)],
                            "status": "running"})
    final = {**config, "baselines": [by_name[key] for key in sorted(by_name)],
             "elapsed_seconds": time.monotonic() - started,
             "status": "complete" if len(by_name) == 2 and all(row["evaluation"].get("status") == "complete" for row in by_name.values()) else "incomplete",
             "limitations": [
                 "These are published external source references under MIT, retained as reference hardware rather than authentic pretraining records.",
                 "The current evaluator runs a finite independent transaction simulation, not formal equivalence.",
                 "Timing is a generic Nangate45 pre-layout estimate; it is not routed or silicon timing.",
             ]}
    write(result_path, final)
    return final


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=V1 / "search/transformer-prior-rerank-pilot")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=180)
    args = parser.parse_args()
    print(json.dumps(run(args.output_dir, seed=args.seed, samples=args.samples, timeout=args.timeout),
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
