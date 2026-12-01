"""Sequential, resumable Monolith v0.1 experiments; v0 artifacts are read-only."""
from __future__ import annotations

import hashlib
import fcntl
import json
import math
import os
import platform
import shutil
import time
from pathlib import Path
from typing import Any

from .data import generate_dataset, load_records
from .evaluator import EVALUATOR_VERSION
from .generalization import (assert_family_holdout, assert_workload_holdout,
                             default_workloads, evaluate_family_generalization)
from .learning import load_model, resolve_device, train_model
from .research_search import METHODS, create_untrained_checkpoint, run_control_search
from .workload import ResourceBudget

PROTOCOL = "monolith-validation-v0.1"
DEFAULT_SEEDS = (11, 23, 37, 41, 53)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def derive_seed(master: int, namespace: str) -> int:
    """Stable independent seed streams; never Python's process-randomized hash."""
    return int.from_bytes(hashlib.sha256(f"{PROTOCOL}:{master}:{namespace}".encode()).digest()[:4], "big")


def seed_map(master: int, mode: str = "regenerated") -> dict:
    prefix = mode + "/"
    return {name: derive_seed(master, prefix + name)
            for name in ("dataset", "initialization", "shuffle", "training_sampling", "family_sampling")}


def _digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _environment(device: str) -> dict:
    import torch
    import numpy as np
    import networkx as nx
    result = {"python": platform.python_version(), "platform": platform.platform(),
            "torch": torch.__version__, "numpy": np.__version__, "networkx": nx.__version__,
            "device_requested": device, "device_selected": str(resolve_device(device)),
            "dtype": "float32", "batch_size": 32,
            "gpu_determinism": "Seeds recorded; cross-device or bitwise MPS reproducibility is not promised."}
    if platform.system() == "Darwin":
        import subprocess
        try:
            cpu, memory = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string", "hw.memsize"],
                text=True, stderr=subprocess.DEVNULL, timeout=5).splitlines()
            result.update(cpu_model=cpu, installed_memory_bytes=int(memory),
                          installed_memory_gib=int(memory) / 2**30)
        except (OSError, ValueError, subprocess.SubprocessError):
            result["hardware_query"] = "unavailable in this execution environment"
    return result


def _core_sources() -> dict:
    root = Path(__file__).parent
    names = ("graph.py", "data.py", "evaluator.py", "workload.py", "search.py",
             "model.py", "tensors.py", "learning.py", "research_search.py", "research_controls.py")
    return {name: _digest_file(root / name) for name in names if (root / name).exists()}


def _check_source_manifest(root: Path, index: dict) -> None:
    current, saved = _core_sources(), index.get("core_source_sha256", {})
    if saved == current:
        return
    # First v0.1 launch froze the numeric core but omitted two imported modules.
    # Expand that guard only with independently saved early-run hash evidence.
    extra = set(current) - set(saved)
    audit = root / "audit" / "full-run-source-sha256.json"
    if extra and extra <= {"workload.py", "search.py"} and all(saved.get(k) == current[k] for k in saved) and audit.exists():
        evidence = json.loads(audit.read_text()).get("files", {})
        if all(evidence.get(f"monolith/{name}") == current[name] for name in extra):
            index["source_guard_expansion"] = {"added": sorted(extra), "evidence": str(audit),
                                               "numeric_sources_changed": False}
            index["core_source_sha256"] = current
            return
    raise ValueError("Core generator/evaluator/training/search source changed during this experiment; preserve it and use a new directory")


def _event(root: Path, stage: str, **details: Any) -> None:
    row = {"stage": stage, "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **details}
    with (root / "events.jsonl").open("a") as handle:
        handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps(row, sort_keys=True), flush=True)


def _dataset_stage(path: Path, count: int, streams: dict, resource: ResourceBudget,
                   holdout_family: str | None = None, fixed_source: Path | None = None) -> dict:
    manifest_path = path / "data-stage.json"
    specification = {"count": count, "dataset_seed": streams["dataset"],
                     "resource": resource.to_dict(), "evaluator_version": EVALUATOR_VERSION,
                     "holdout_family": holdout_family,
                     "fixed_source": str(fixed_source.resolve()) if fixed_source else None}
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if existing["specification"] != specification:
            raise ValueError(f"Dataset specification changed for {path}; use a separate run directory")
        if _digest_file(path / "data" / "dataset.jsonl") != existing["dataset_sha256"]:
            raise ValueError(f"Saved dataset changed since stage completion: {path}")
        return existing["summary"]
    summary_path = path / "data" / "summary.json"
    reservation_path = path / "data-generation-reservation.json"
    if reservation_path.exists() and not summary_path.exists():
        previous = json.loads(reservation_path.read_text())
        if previous.get("status") != "complete":
            raise RuntimeError(f"Interrupted dataset generation at {path}; evaluator cost is unknown because no final corpus journal exists. "
                               "Automatic restart is blocked to avoid repeating unrecorded evaluations. Preserve this run and start a separate directory.")
    if fixed_source:
        source_summary = json.loads((fixed_source / "data" / "summary.json").read_text())
        path.mkdir(parents=True, exist_ok=True)
        shutil.copytree(fixed_source / "data", path / "data", dirs_exist_ok=True)
        summary = source_summary | {"reused_fixed_corpus": str(fixed_source), "new_evaluator_calls": 0}
        write_json(summary_path, summary)
    elif summary_path.exists():
        # Recovery after generation completed but before our stage marker committed.
        summary = json.loads(summary_path.read_text())
        if not (summary.get("complete") and summary.get("seed") == streams["dataset"]
                and summary.get("requested_configurations") == count
                and summary.get("evaluator_version") == EVALUATOR_VERSION
                and summary.get("holdout_family") == holdout_family):
            raise ValueError(f"Existing incomplete or incompatible dataset at {path}; preserve it and use another directory")
    else:
        # The inherited generator is atomic at corpus completion, not at each
        # evaluation. Reserve the stage durably and refuse silent replay after
        # interruption; never pretend lost calls were free.
        write_json(reservation_path, {"status": "started", "specification": specification,
                                      "evaluator_calls": None, "cost_status": "unknown_until_completed"})
        summary = generate_dataset(count, streams["dataset"], path, max_nodes=resource.max_nodes,
                                   resource_budget=resource, holdout_family=holdout_family)
    if not summary.get("complete"):
        raise RuntimeError(f"Dataset shortfall at {path}: {summary.get('shortfall')}; no hidden retries")
    records = load_records(path / "data" / "dataset.jsonl")
    if any(record.get("evaluator_version") != EVALUATOR_VERSION for record in records):
        raise ValueError("Dataset contains labels from a different evaluator; do not mix analytical versions")
    write_json(manifest_path, {"specification": specification, "summary": summary,
                              "dataset_sha256": _digest_file(path / "data" / "dataset.jsonl")})
    write_json(reservation_path, {"status": "complete", "specification": specification,
                                  "evaluator_calls": summary.get("evaluator_calls"), "cost_status": "known"})
    return summary


def _recover_completed_training(path: Path, saved: dict, device: str) -> dict:
    """Recreate reports after a crash following the final checkpoint; no updates."""
    from .learning import _load_dataset, _prediction_metrics, _plot_history, parameter_count
    from .tensors import Normalizer, RecordDataset
    model, saved = load_model(path / "checkpoints" / "latest.pt", device)
    splits, total = _load_dataset(path)
    cn = Normalizer.from_dict(saved["normalizers"]["condition"])
    tn = Normalizer.from_dict(saved["normalizers"]["target"])
    metrics = {}
    selected = resolve_device(device)
    for split in ("val", "test"):
        dataset = RecordDataset(splits[split], model.config.max_nodes, cn, tn) if splits[split] else None
        metrics[split] = _prediction_metrics(model, dataset, selected, tn, 32)
    report = path / "training"
    report.mkdir(parents=True, exist_ok=True)
    write_json(report / "prediction_metrics.json", metrics)
    write_json(report / "history.json", saved["history"])
    _plot_history(saved["history"], report / "learning_curve.png")
    summary = {"model_identifier": saved["model_identifier"], "parameter_count": parameter_count(model),
               "checkpoint": str(path / "checkpoints" / "latest.pt"), "epochs": saved["epoch"],
               "device": saved["device"], "dtype": "float32", "batch_size": saved["training"]["batch_size"],
               "gradient_updates": saved["epoch"] * math.ceil(len(splits["train"]) / saved["training"]["batch_size"]),
               "total_gradient_updates": saved["epoch"] * math.ceil(len(splits["train"]) / saved["training"]["batch_size"]),
               "gradient_updates_scope": "cumulative, reconstructed from completed epochs and fixed batch size",
               "evaluator_version": saved.get("dataset_evaluator_version", saved.get("evaluator_version")),
               "elapsed_seconds": saved.get("elapsed_training_seconds"),
               "training_total_seconds": saved.get("elapsed_training_seconds"),
               "split_counts": {key: len(value) for key, value in splits.items()},
               "excluded_records": total - sum(map(len, splits.values())),
               "prediction_metrics": metrics, "final_train_loss": saved["history"][-1]["train"]["loss"],
               "seed_map": saved.get("seed_map"), "recovered_after_final_checkpoint": True,
               "weights_changed": None, "memory": {"peak_not_recovered": True}}
    write_json(report / "summary.json", summary)
    return summary


def _training_stage(path: Path, epochs: int, streams: dict, device: str) -> dict:
    import torch
    checkpoint = path / "checkpoints" / "latest.pt"
    report = path / "training" / "summary.json"
    existing = torch.load(checkpoint, map_location="cpu", weights_only=False) if checkpoint.exists() else None
    if existing and existing.get("evaluator_version") != EVALUATOR_VERSION:
        raise ValueError("Training checkpoint uses another evaluator; regenerate/retrain in a separate run")
    if existing and existing["epoch"] > epochs:
        raise ValueError("Checkpoint exceeds requested epoch count; cannot silently change research protocol")
    if existing and existing["epoch"] == epochs:
        if report.exists():
            summary = json.loads(report.read_text())
            if summary.get("epochs") == epochs:
                return summary
        return _recover_completed_training(path, existing, device)
    summary = train_model(path, epochs=epochs, device=device, seed=streams["training_sampling"],
                          batch_size=32, resume=existing is not None, max_nodes=24, hidden=128, latent=64,
                          initialization_seed=streams["initialization"], shuffle_seed=streams["shuffle"],
                          sampling_seed=streams["training_sampling"])
    # The inherited trainer reports updates for its current invocation. Keep
    # that value and expose the full, fixed-batch count across resumptions.
    summary["total_gradient_updates"] = epochs * math.ceil(summary["split_counts"]["train"] / 32)
    summary["gradient_updates_scope"] = "current invocation; total_gradient_updates spans all completed epochs"
    write_json(report, summary)
    return summary


def _save_index(root: Path, index: dict) -> None:
    write_json(root / "research_index.json", index)


def _guard_interrupted_legacy_generation(root: Path, index: dict) -> None:
    """Recover uncertainty from early-run events predating stage reservations."""
    events = root / "events.jsonl"
    if index.get("status") not in ("failed", "interrupted", "running") or not events.exists():
        return
    substantive = []
    for line in events.read_text().splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue  # A killed process can leave its last event line incomplete.
        if event.get("stage") not in ("failed", "interrupted"):
            substantive.append(event)
    if not substantive or substantive[-1].get("stage") not in ("dataset", "family_dataset"):
        return
    event = substantive[-1]
    if event["stage"] == "dataset":
        if index["config"]["dataset_mode"] == "fixed" and event["seed"] != index["seeds"][0]:
            return  # Copying an already evaluated corpus incurs no hidden calls.
        path = root / "seeds" / f"seed_{event['seed']}"
    else:
        path = root / "family_holdout"
    if (path / "data" / "summary.json").exists() or (path / "data-stage.json").exists():
        return
    write_json(path / "data-generation-reservation.json", {
        "status": "interrupted", "evaluator_calls": None, "cost_status": "unknown",
        "evidence": event, "explanation": "No completed corpus or per-call journal; silent regeneration is prohibited."})
    raise RuntimeError(f"Interrupted dataset generation at {path}; offline evaluation cost is unknown. "
                       "Preserve this partial experiment and use a separate run directory.")


def _search_suite(root: Path, index: dict, run: dict, workloads: list,
                  budget: int, resource: ResourceBudget, device: str, extended: bool = False) -> None:
    path = Path(run["run_dir"])
    key = "extended_search_summaries" if extended else "search_summaries"
    run.setdefault(key, [])
    records = load_records(path / "data" / "dataset.jsonl", split="train")
    leakage = assert_workload_holdout(records, workloads)
    run.setdefault("generalization", {})["extended_workload_holdout" if extended else "workload_holdout"] = leakage
    checkpoint = path / "checkpoints" / "latest.pt"
    untrained = path / "checkpoints" / "untrained.pt"
    # Matched random initialization isolates learning, rather than a lucky init.
    create_untrained_checkpoint(checkpoint, untrained, run["seed_map"]["initialization"])
    for workload_index, workload in enumerate(workloads):
        for method in METHODS:
            namespace = ("extended" if extended else "core") + f"/{workload_index}/{method}"
            search_seed = derive_seed(run["seed"], run["mode"] + "/search/" + namespace)
            destination = path / ("extended_search" if extended else "search") / f"{workload_index}_{workload.kind}" / method
            _event(root, "search", seed=run["seed"], mode=run["mode"], workload=workload.to_dict(), method=method, extended=extended)
            summary = run_control_search(method, workload, resource, budget, path,
                seed=search_seed, checkpoint=untrained if method == "untrained" else checkpoint,
                device=device, training_records=records, output_dir=destination, resume=True, artifacts=False)
            summary["research_seed"] = run["seed"]
            summary["research_mode"] = run["mode"]
            # Replace, do not duplicate, a resumed method/workload entry.
            run[key] = [s for s in run[key] if not (s["method"] == method and s["workload"] == workload.to_dict())] + [summary]
            _save_index(root, index)


def _total_cost(root: Path, index: dict, resource: ResourceBudget, device: str, budget: int) -> dict:
    primary = next(run for run in index["runs"] if run["mode"] == index["config"]["dataset_mode"])
    path = Path(primary["run_dir"])
    offline = int(primary["dataset_summary"]["evaluator_calls"])
    workloads = default_workloads()
    matched = math.ceil(offline / len(workloads)) + budget
    result = index.setdefault("total_cost", {"seed": primary["seed"], "offline_calls": offline,
        "online_model_calls": len(workloads) * budget, "matched_budget_per_workload": matched,
        "model_total_budget": offline + len(workloads) * budget,
        "conventional_total_budget_per_method": matched * len(workloads),
        "scope": "One representative seed; pretraining amortized over three core tasks, not five-seed evidence.",
        "runs": [], "status": "running"})
    records = load_records(path / "data" / "dataset.jsonl", split="train")
    for i, workload in enumerate(workloads):
        for method in ("random", "evolutionary"):
            _event(root, "total_cost_search", workload=workload.kind, method=method, budget=matched)
            summary = run_control_search(method, workload, resource, matched, path,
                seed=derive_seed(primary["seed"], f"total_cost/{i}/{method}"), device=device,
                training_records=records, output_dir=root / "total_cost" / f"{i}_{workload.kind}" / method,
                resume=True, artifacts=False)
            result["runs"] = [s for s in result["runs"] if not(s["method"] == method and s["workload"] == workload.to_dict())] + [summary]
            _save_index(root, index)
    result["status"] = "complete"
    return result


def _validate_v0(run_dir: str | Path = "runs/monolith-v0.1", seeds: list[int] | tuple = DEFAULT_SEEDS,
                epochs: int = 20, count: int = 10000, budget: int = 200, device: str = "auto",
                *, dataset_mode: str = "regenerated", extended: bool = True,
                family: str | None = "systolic", total_cost: bool = True,
                diagnostics: bool = True, resume: bool = True) -> dict:
    """Execute research stages sequentially, automatically reusing completed work."""
    if not seeds or len(set(seeds)) != len(seeds) or any(not isinstance(s, int) or s < 0 for s in seeds):
        raise ValueError("Provide unique nonnegative master seeds")
    if min(epochs, count, budget) <= 0 or dataset_mode not in ("regenerated", "fixed"):
        raise ValueError("Positive count/epochs/budget and dataset-mode regenerated|fixed required")
    root = Path(run_dir).resolve()
    old_root = Path("runs/monolith-v0").resolve()
    if root == old_root or old_root in root.parents:
        raise ValueError("v0.1 research must use a separate directory outside runs/monolith-v0")
    root.mkdir(parents=True, exist_ok=True)
    resource = ResourceBudget()
    config = {"seeds": list(seeds), "epochs": epochs, "count": count, "budget": budget,
              "dataset_mode": dataset_mode, "extended": extended, "family": family,
              "total_cost": total_cost, "diagnostics": diagnostics,
              "resource_budget": resource.to_dict(), "evaluator_version": EVALUATOR_VERSION,
              "model": {"hidden": 128, "latent": 64, "layers": 3, "max_nodes": 24}}
    index_path = root / "research_index.json"
    if index_path.exists():
        if not resume:
            raise ValueError("Research run exists; resume it or choose another directory")
        index = json.loads(index_path.read_text())
        if index.get("protocol") != PROTOCOL or index["config"] != config:
            raise ValueError("Research configuration changed; use the original flags or a separate run directory")
        _check_source_manifest(root, index)
        _guard_interrupted_legacy_generation(root, index)
    else:
        index = {"protocol": PROTOCOL, "config": config, "status": "running", "seeds": list(seeds),
                 "runs": [], "core_source_sha256": _core_sources(), "environment": _environment(device),
                 "observations": [], "cost_policy": "Offline, online, diagnostics and matched-cost experiments are distinct ledgers.",
                 "seed_policy": "SHA256-derived independent corpus/init/shuffle/training-sampling/method-workload streams; master seeds paired across methods."}
    # Resolve device before starting expensive work; explicit MPS never falls back.
    selected_device = str(resolve_device(device))
    index.setdefault("invocations", []).append({"device": selected_device, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    index["status"] = "running"
    correction = root / "audit" / "evaluator-correction.json"
    if correction.exists():
        index["evaluator_audit"] = json.loads(correction.read_text())
    _save_index(root, index)
    started = time.monotonic()
    try:
        fixed_source = None
        for master in seeds:
            path = root / "seeds" / f"seed_{master}"
            run = next((r for r in index["runs"] if r["seed"] == master and r["mode"] == dataset_mode), None)
            if run is None:
                run = {"seed": master, "mode": dataset_mode, "run_dir": str(path),
                       "seed_map": seed_map(master, dataset_mode), "search_summaries": [], "status": "running"}
                index["runs"].append(run)
            if dataset_mode == "fixed" and fixed_source is not None:
                source_summary = json.loads((fixed_source / "data" / "summary.json").read_text())
                run["seed_map"]["dataset"] = source_summary["seed"]
                run["shared_corpus_source"] = str(fixed_source)
            _event(root, "dataset", seed=master, mode=dataset_mode)
            run["dataset_summary"] = _dataset_stage(path, count, run["seed_map"], resource,
                fixed_source=fixed_source if dataset_mode == "fixed" else None)
            if fixed_source is None:
                fixed_source = path
            _save_index(root, index)
            _event(root, "training", seed=master, epochs=epochs, device=selected_device)
            run["training_summary"] = _training_stage(path, epochs, run["seed_map"], selected_device)
            _save_index(root, index)
            _search_suite(root, index, run, default_workloads(), budget, resource, selected_device)
            if extended:
                _search_suite(root, index, run, default_workloads(True)[3:], budget, resource, selected_device, extended=True)
            run["status"] = "complete"
            _save_index(root, index)
            _event(root, "seed_complete", seed=master)
        if family:
            path = root / "family_holdout"
            master = seeds[0]
            run = next((r for r in index["runs"] if r["mode"] == "family_holdout"), None)
            if run is None:
                run = {"seed": master, "mode": "family_holdout", "run_dir": str(path),
                       "seed_map": seed_map(master, "family_holdout"), "search_summaries": [], "status": "running"}
                index["runs"].append(run)
            _event(root, "family_dataset", family=family)
            run["dataset_summary"] = _dataset_stage(path, count, run["seed_map"], resource, holdout_family=family)
            run["family_audit"] = assert_family_holdout(load_records(path / "data" / "dataset.jsonl"), family)
            _save_index(root, index)
            _event(root, "family_training", family=family, epochs=epochs)
            run["training_summary"] = _training_stage(path, epochs, run["seed_map"], selected_device)
            _search_suite(root, index, run, default_workloads(), budget, resource, selected_device)
            run["generalization"]["family"] = evaluate_family_generalization(path, family,
                device=selected_device, seed=run["seed_map"]["family_sampling"], sample_count=budget, resume=True)
            run["status"] = "complete"
            _save_index(root, index)
        if total_cost:
            index["total_cost"] = _total_cost(root, index, resource, selected_device, budget)
            _save_index(root, index)
        if diagnostics:
            from .inspection import inspect_best
            from .sensitivity import run_sensitivity
            _event(root, "inspection")
            index["inspection"] = inspect_best(root, resume=True)
            _save_index(root, index)
            _event(root, "sensitivity")
            index["sensitivity"] = run_sensitivity(root, resume=True)
            _save_index(root, index)
        index["status"] = "complete"
        index["invocations"][-1]["elapsed_seconds"] = time.monotonic() - started
        _save_index(root, index)
        from .research_report import build_research_report
        _event(root, "report")
        report = build_research_report(root)
        _event(root, "complete", completed_primary_seeds=len(seeds))
        return {"status": "complete", "run_dir": str(root), "completed_seeds": list(seeds), "report": report}
    except BaseException as exc:
        index["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        index["last_error"] = f"{type(exc).__name__}: {exc}"
        index["invocations"][-1]["elapsed_seconds"] = time.monotonic() - started
        _save_index(root, index)
        _event(root, index["status"], error=index["last_error"])
        raise


def validate_v0(run_dir: str | Path = "runs/monolith-v0.1", seeds: list[int] | tuple = DEFAULT_SEEDS,
                epochs: int = 20, count: int = 10000, budget: int = 200, device: str = "auto",
                *, dataset_mode: str = "regenerated", extended: bool = True,
                family: str | None = "systolic", total_cost: bool = True,
                diagnostics: bool = True, resume: bool = True) -> dict:
    """Hold a run-directory OS lock across dataset, training and index writes."""
    root = Path(run_dir).resolve()
    old_root = Path("runs/monolith-v0").resolve()
    if root == old_root or old_root in root.parents:
        raise ValueError("v0.1 research must use a separate directory outside runs/monolith-v0")
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".validation.lock").open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another validation process is active in {root}; do not run training concurrently") from exc
        try:
            return _validate_v0(root, seeds, epochs, count, budget, device,
                dataset_mode=dataset_mode, extended=extended, family=family,
                total_cost=total_cost, diagnostics=diagnostics, resume=resume)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
