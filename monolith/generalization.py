"""Auditable workload and architecture-family generalization diagnostics.

Family labels describe generator lineage, not a new instruction set. These
checks and reports preserve the trained v0 model and analytical evaluator.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Iterable

import numpy as np

from .data import FAMILIES, load_records
from .evaluator import EVALUATOR_VERSION, evaluate
from .graph import Architecture, GraphIndex, validate_graph
from .workload import ResourceBudget, Workload

GENERALIZATION_VERSION = "monolith-generalization-v0.1"


def default_workloads(extended: bool = False) -> list[Workload]:
    """Core v0 held-out sizes, optionally followed by larger extrapolations."""
    result = [Workload(kind="matmul", m=96, n=96, k=96),
              Workload(kind="elementwise", size=6144),
              Workload(kind="reduction", size=12288)]
    if extended:
        result += [Workload(kind="matmul", m=128, n=128, k=128),
                   Workload(kind="elementwise", size=16384),
                   Workload(kind="reduction", size=32768)]
    return result


def _workload_key(workload: Workload) -> tuple:
    dimensions = (workload.m, workload.n, workload.k) if workload.kind == "matmul" else (workload.size,)
    return workload.kind, workload.precision, *dimensions


def assert_workload_holdout(records: Iterable[dict], workloads: Iterable[Workload]) -> dict:
    """Reject exact workload repeats and reuse of any active size dimension.

    Every training row is checked, even rows excluded from model training due to
    invalid evaluator targets. Unused serialized dimensions do not affect a
    workload's identity. Matrix dimensions are pooled across m/n/k positions.
    This deliberately stronger rule rejects a new rectangular combination of
    otherwise seen dimensions as a *size-domain* holdout.
    """
    records, workloads = list(records), list(workloads)
    training = [record for record in records if record.get("split", "train") == "train"]
    if not training or not workloads:
        raise ValueError("Workload holdout requires training records and at least one test workload")
    seen = set()
    dimensions = {kind: set() for kind in ("matmul", "elementwise", "reduction")}
    for record in training:
        workload = Workload.from_dict(record["workload"])
        seen.add(_workload_key(workload))
        dimensions[workload.kind].update((workload.m, workload.n, workload.k)
                                        if workload.kind == "matmul" else (workload.size,))
    checks = []
    for raw in workloads:
        workload = raw if isinstance(raw, Workload) else Workload.from_dict(raw)
        if _workload_key(workload) in seen:
            raise ValueError(f"Exact workload leakage into holdout: {workload.to_dict()}")
        active = {workload.m, workload.n, workload.k} if workload.kind == "matmul" else {workload.size}
        overlap = sorted(active & dimensions[workload.kind])
        if overlap:
            raise ValueError(f"Workload size-domain leakage for {workload.kind}: seen dimensions {overlap}")
        checks.append({"workload": workload.to_dict(), "exact_match": False,
                       "active_dimension_overlap": [], "operation_kind_seen": bool(dimensions[workload.kind])})
    return {"passed": True, "training_records_checked": len(training),
            "training_workload_instances": len(seen),
            "training_dimension_domains": {kind: sorted(values) for kind, values in dimensions.items()},
            "checks": checks,
            "interpretation": "Unseen workload instances and active size dimensions; known operation semantics are unchanged."}


def _lineage_families(record: dict) -> set[str]:
    metadata = record.get("architecture", {}).get("metadata", {})
    result = set(metadata.get("families", []))
    if metadata.get("family"):
        result.add(metadata["family"])
    for entry in list(metadata.get("lineage", [])) + list(record.get("lineage", [])):
        if entry.get("family"):
            result.add(entry["family"])
        result.update(entry.get("families", []))
    return result


def assert_family_holdout(records: Iterable[dict], family: str) -> dict:
    """Audit lineage exclusion and exact typed topology separation across splits."""
    if family not in FAMILIES:
        raise ValueError(f"Unknown architecture family {family!r}; choose one of {FAMILIES}")
    records = list(records)
    training = [record for record in records if record.get("split") == "train"]
    family_records = [record for record in records if family in _lineage_families(record)]
    if not training or not family_records:
        raise ValueError("Family holdout requires nonempty training and held-out family records")
    if any(record.get("split") != "test" for record in family_records):
        raise ValueError(f"Held-out family {family!r} leaks into training or validation lineage")
    indices = {split: GraphIndex() for split in ("train", "validation", "test")}
    counts = Counter()
    for record in records:
        split = "validation" if record.get("split") == "val" else record.get("split")
        if split not in indices:
            raise ValueError(f"Unknown dataset split {split!r}")
        graph = Architecture.from_dict(record["architecture"])
        for other, index in indices.items():
            if other != split and index.contains(graph):
                raise ValueError(f"Typed topology leakage across {other}/{split}, including parameter variants and renumberings")
        indices[split].add(graph)
        counts[split] += 1
    return {"passed": True, "family": family, "family_records": len(family_records),
            "split_records": dict(counts), "split_topologies": {key: len(value) for key, value in indices.items()},
            "lineage_excluded_from_train_and_validation": True,
            "typed_isomorphism_split_check": True,
            "interpretation": "Generator-lineage holdout including compositions and isomorphic parameter variants; primitives and workload operators remain shared."}


def assert_train_only_normalization(saved: dict, training: list[dict]) -> dict:
    """Recompute fresh-run normalizers from the training rows and compare values.

    This research diagnostic requires the original normalization corpus. A
    checkpoint resumed after corpus augmentation needs its original fit corpus;
    checking metadata alone would not prove which rows supplied the statistics.
    """
    from .learning import _record_digest, _usable_record
    from .tensors import Normalizer, record_arrays
    rows = [row for row in training if row.get("split", "train") == "train" and _usable_record(row)]
    if not rows or saved.get("training_digest") != _record_digest(rows):
        raise ValueError("Checkpoint training digest does not match family diagnostic training records")
    conditions, targets = record_arrays(rows)
    expected = {"condition": Normalizer.fit(conditions), "target": Normalizer.fit(targets, log=True)}
    for name, normalizer in expected.items():
        observed = saved["normalizers"][name]
        if observed.get("fit_split") != "train" or observed.get("fit_count") != len(rows):
            raise ValueError(f"Cannot verify {name} normalization: original training fit corpus/count required")
        if observed.get("log", False) != normalizer.log or not all(
                np.allclose(observed[field], getattr(normalizer, field), rtol=1e-10, atol=1e-10)
                for field in ("mean", "std")):
            raise ValueError(f"Stored {name} normalization differs from statistics fitted only on training rows")
    return {"passed": True, "fit_split": "train", "fit_count": len(rows),
            "statistics_recomputed": True, "heldout_rows_used": 0}


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        json.dump(value, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _seed(seed: int, name: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}:family:{name}".encode()).digest()[:4], "big")


def _reserve_evaluation(output: Path, identity: dict, proposal: dict) -> None:
    """Persist a charged slot before entering the evaluator.

    An exclusive reservation prevents a second process from starting the same
    slot. If a process dies before its result is committed, its execution cannot
    be inferred from the filesystem; resume must not silently repeat that call.
    """
    path = output / "reservations" / f"{proposal['index']:05d}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    reservation = {"index": proposal["index"], "state": "reserved_before_evaluation",
                   "identity_sha256": hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(),
                   "proposal_sha256": hashlib.sha256(json.dumps(proposal, sort_keys=True).encode()).hexdigest(),
                   "charged_slots": 1}
    try:
        with path.open("x") as handle:
            json.dump(reservation, handle, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError as exc:
        raise RuntimeError(f"Family evaluation slot already reserved: {path}; automatic re-evaluation is refused") from exc


def _evaluation_accounting(output: Path) -> dict:
    """Count legacy committed results as well as new pre-evaluation slots."""
    completed = set()
    for path in (output / "evaluations").glob("[0-9]*.json"):
        try:
            record = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        if record.get("evaluation") is not None:
            completed.add(path.stem)
    reservations = {path.stem for path in (output / "reservations").glob("[0-9]*.json")}
    unknown = sorted(reservations - completed)
    return {"completed_evaluator_calls": len(completed), "reserved_evaluator_slots": len(reservations),
            "unknown_evaluator_slots": len(unknown),
            "charged_diagnostic_evaluator_calls": len(completed) + len(unknown),
            "unknown_slot_ids": unknown,
            "accounting_note": "An uncommitted reservation is conservatively charged even if the evaluator may not have started; it is never automatically repeated."}


def _record_interruption(output: Path, identity: dict) -> dict:
    accounting = _evaluation_accounting(output)
    report = {"version": GENERALIZATION_VERSION, "identity": identity,
              "status": "requires_reconciliation" if accounting["unknown_evaluator_slots"] else "interrupted_after_commit",
              "diagnostic_evaluator_calls": accounting["completed_evaluator_calls"],
              **accounting,
              "recovery": "Committed results are reusable. Preserve unknown reservations and reconcile their status explicitly before continuing; automatic replay is disabled."}
    _atomic_json(output / "interruption.json", report)
    return report


def _prediction_and_reconstruction(model, saved: dict, records: list[dict], device) -> dict:
    import torch
    from .learning import _prediction_metrics, _to_device, _usable_record, reconstruction_losses
    from .tensors import Normalizer, RecordDataset
    usable = [row for row in records if _usable_record(row)]
    if not usable:
        return {"count": 0, "prediction": None, "reconstruction": None}
    conditions = Normalizer.from_dict(saved["normalizers"]["condition"])
    targets = Normalizer.from_dict(saved["normalizers"]["target"])
    dataset = RecordDataset(usable, model.config.max_nodes, conditions, targets)
    metrics = _prediction_metrics(model, dataset, device, targets, 32)
    totals = Counter()
    with torch.no_grad():
        for batch in torch.utils.data.DataLoader(dataset, batch_size=32):
            batch = _to_device(batch, device)
            output = model(batch, batch["condition"])
            losses = reconstruction_losses(output, batch, beta=0.05)
            for key, value in losses.items():
                totals[key] += float(value.detach().cpu()) * len(batch["size"])
    return {"count": len(usable), "prediction": metrics["metrics"],
            "reconstruction": {key: value / len(usable) for key, value in totals.items()},
            "reconstruction_note": "Deterministic posterior mean; KL weight 0.05 for all comparison subsets."}


class _FeatureReferences:
    """Fast feature-distance nearest references, explicitly not exact graph edits."""
    def __init__(self, records: list[dict]):
        from .structural import structural_features
        self.features = [structural_features(Architecture.from_dict(row["architecture"])) for row in records]
        self.signatures = []
        for feature in self.features:
            self.signatures.append({f"{kind}:{key}": float(value)
                                    for kind in ("type_counts", "typed_edge_counts")
                                    for key, value in feature[kind].items()})
        self.vocabulary = sorted({key for signature in self.signatures for key in signature})
        self.matrix = np.array([[signature.get(key, 0.) for key in self.vocabulary]
                                for signature in self.signatures], dtype=np.float32)
        self.motifs = set().union(*(set(feature["data_path_motifs"]) for feature in self.features)) if self.features else set()
        self.functional_motifs = set().union(*(set(feature.get("functional_subgraph_motifs", {})) for feature in self.features)) if self.features else set()

    def compare(self, feature: dict) -> dict:
        from .structural import feature_distance
        if not self.features:
            return {"nearest_feature_distance": None, "motif_coverage": None}
        signature = {f"{kind}:{key}": float(value)
                     for kind in ("type_counts", "typed_edge_counts") for key, value in feature[kind].items()}
        query = np.array([signature.get(key, 0.) for key in self.vocabulary], dtype=np.float32)
        distances = np.abs(self.matrix - query).sum(1)
        shortlist = np.argsort(distances, kind="stable")[:8]
        score, best = min((float(feature_distance(feature, self.features[index])), int(index)) for index in shortlist)
        motifs = set(feature["data_path_motifs"])
        functional = set(feature.get("functional_subgraph_motifs", {}))
        return {"nearest_feature_distance": score, "nearest_reference_index": best,
                "typed_histogram_shortlist_size": len(shortlist),
                "motif_coverage": len(motifs & self.motifs) / len(motifs) if motifs else None,
                "functional_motif_coverage": len(functional & self.functional_motifs) / len(functional) if functional else None,
                "unseen_motif_count": len(motifs - self.motifs)}


def evaluate_family_generalization(run_dir: str | Path, family: str, device: str = "auto",
                                   seed: int = 42, sample_count: int = 200,
                                   resume: bool = True) -> dict:
    """Measure family-specific prediction/reconstruction and generated structure.

    Sampling is unguided: every raw learned sample is retained. Diagnostic
    evaluations use training-domain workload instances occurring in the held-out
    family, separating family shift from the independent unseen-size benchmark.
    """
    from .learning import load_model, resolve_device, sample_candidates
    from .structural import structural_features
    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    run_dir = Path(run_dir).resolve()
    output = run_dir / "generalization"
    checkpoint = run_dir / "checkpoints" / "latest.pt"
    dataset_path = run_dir / "data" / "dataset.jsonl"
    chosen_device = resolve_device(device)
    identity = {"version": GENERALIZATION_VERSION, "family": family, "seed": seed,
                "sample_count": sample_count, "checkpoint_sha256": _sha(checkpoint),
                "dataset_sha256": _sha(dataset_path), "device": str(chosen_device),
                "evaluator_version": EVALUATOR_VERSION}
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != identity:
            raise ValueError("Family diagnostic request changed; use a separate run directory to preserve existing results")
        if not resume:
            raise ValueError("Family diagnostic already exists; resume it or choose a separate run directory")
        accounting = _evaluation_accounting(output)
        if accounting["unknown_evaluator_slots"]:
            _record_interruption(output, identity)
            raise RuntimeError(f"Family diagnostic has {accounting['unknown_evaluator_slots']} uncertain evaluator slot(s), "
                               f"conservatively charged but not automatically repeated. Inspect {output / 'interruption.json'}")
        if (output / "summary.json").exists():
            return json.loads((output / "summary.json").read_text()) | {"resumed_complete": True, "new_evaluator_calls_this_invocation": 0}
    else:
        _atomic_json(manifest, identity)
    started = time.monotonic()
    records = load_records(dataset_path)
    audit = assert_family_holdout(records, family)
    training = [row for row in records if row["split"] == "train"]
    family_rows = [row for row in records if family in _lineage_families(row)]
    validation = [row for row in records if row["split"] in ("val", "validation")]
    model, saved = load_model(checkpoint, str(chosen_device))
    normalization = assert_train_only_normalization(saved, training)
    metrics_path = output / "prediction_metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text())
    else:
        metrics = {"heldout_family": _prediction_and_reconstruction(model, saved, family_rows, chosen_device),
                   "nonfamily_validation": _prediction_and_reconstruction(model, saved, validation, chosen_device),
                   "training": _prediction_and_reconstruction(model, saved, training, chosen_device)}
        _atomic_json(metrics_path, metrics)
    # Same workload sizes as the held-out family test rows, not cherry-picked by
    # graph performance. Median sorted semantic workload per operator is fixed.
    by_kind = {}
    for row in family_rows:
        workload = Workload.from_dict(row["workload"])
        by_kind.setdefault(workload.kind, {})[_workload_key(workload)] = workload
    workloads = [dict(sorted(values.items()))[sorted(values)[len(values) // 2]]
                 for _, values in sorted(by_kind.items())]
    budget = ResourceBudget(max_nodes=model.config.max_nodes)
    samples_path = output / "samples.json"
    if samples_path.exists():
        proposals = json.loads(samples_path.read_text())
    else:
        proposals = []
        for index, workload in enumerate(workloads):
            count = sample_count // len(workloads) + int(index < sample_count % len(workloads))
            sampled = sample_candidates(checkpoint, workload, budget, count, str(chosen_device),
                                        _seed(seed, workload.kind), objective="latency")
            for sample in sampled:
                proposals.append({"architecture": sample["architecture"].to_dict(),
                                  "workload": workload.to_dict(), "budget": budget.to_dict(),
                                  "prediction": sample.get("prediction"), "index": len(proposals)})
        _atomic_json(samples_path, proposals)
    train_index = GraphIndex()
    for row in training:
        train_index.add(Architecture.from_dict(row["architecture"]))
    family_index = GraphIndex()
    for row in family_rows:
        family_index.add(Architecture.from_dict(row["architecture"]))
    train_features, family_features = _FeatureReferences(training), _FeatureReferences(family_rows)
    counts = Counter(raw_proposals=len(proposals), invalid=0, repaired=0, executable=0, feasible=0,
                     evaluator_calls=0, exact_training_topology_matches=0,
                     exact_heldout_family_topology_matches=0, novel_feasible_topologies=0)
    novel_feasible = GraphIndex()
    all_rows, new_calls = [], 0
    for proposal in proposals:
        graph = Architecture.from_dict(proposal["architecture"])
        path = output / "evaluations" / f"{proposal['index']:05d}.json"
        if path.exists():
            record = json.loads(path.read_text())
        else:
            errors = validate_graph(graph, max_nodes=budget.max_nodes)
            result = None
            try:
                if not errors:
                    _reserve_evaluation(output, identity, proposal)
                    result = evaluate(graph, Workload.from_dict(proposal["workload"]), budget).to_dict()
                    new_calls += 1
                feature = structural_features(graph)
                record = proposal | {"structural_errors": errors, "evaluation": result,
                                     "training_topology_match": train_index.contains(graph) if not errors else None,
                                     "heldout_family_topology_match": family_index.contains(graph) if not errors else None,
                                     "training_feature_similarity": train_features.compare(feature),
                                     "heldout_family_feature_similarity": family_features.compare(feature)}
                _atomic_json(path, record)
            except BaseException:
                _record_interruption(output, identity)
                raise
        all_rows.append(record)
        counts["invalid"] += int(bool(record["structural_errors"]))
        if record["evaluation"] is not None:
            counts["evaluator_calls"] += 1
            counts["executable"] += int(record["evaluation"]["executable"])
            counts["feasible"] += int(record["evaluation"]["feasible"])
            counts["exact_training_topology_matches"] += int(record["training_topology_match"])
            counts["exact_heldout_family_topology_matches"] += int(record["heldout_family_topology_match"])
            if record["evaluation"]["feasible"] and not record["training_topology_match"]:
                novel_feasible.add(graph)
    counts["novel_feasible_topologies"] = len(novel_feasible)
    similarities = {}
    for group in ("training", "heldout_family"):
        values = [row[f"{group}_feature_similarity"]["nearest_feature_distance"] for row in all_rows]
        values = [value for value in values if value is not None]
        similarities[group] = {"mean_nearest_feature_distance": float(np.mean(values)) if values else None,
                               "median_nearest_feature_distance": float(np.median(values)) if values else None,
                               "reference_records": len(training) if group == "training" else len(family_rows)}
    generated_performance = []
    for workload in workloads:
        subset = [row for row in all_rows if _workload_key(Workload.from_dict(row["workload"])) == _workload_key(workload)]
        feasible = [row for row in subset if row.get("evaluation") and row["evaluation"]["feasible"]]
        values = [row["evaluation"]["latency"] for row in feasible]
        generated_performance.append({"workload": workload.to_dict(), "raw_proposals": len(subset),
                                      "feasible": len(feasible),
                                      "best_feasible_latency": min(values) if values else None,
                                      "median_feasible_latency": float(np.median(values)) if values else None,
                                      "latency_unit": "estimated cycles"})
    result = {"version": GENERALIZATION_VERSION, "family": family, "status": "complete",
              "identity": identity, "holdout_audit": audit, "normalization_audit": normalization,
              "prediction_metrics": metrics, "counts": dict(counts), "structural_similarity": similarities,
              "generated_performance": generated_performance,
              "sampling_workloads": [workload.to_dict() for workload in workloads],
              "diagnostic_evaluator_calls": counts["evaluator_calls"],
              "new_evaluator_calls_this_invocation": new_calls,
              "evaluation_accounting": _evaluation_accounting(output),
              "selection": "Unguided learned decoder; all sampled proposals retained; no family classifier or repair",
              "nearest_distance_definition": "Typed node/edge histogram shortlist of eight, then normalized type/edge/degree/path-motif L1; approximate structural feature distance, not optimal graph edit distance",
              "elapsed_seconds_this_invocation": time.monotonic() - started,
              "artifacts": {"samples": str(samples_path), "evaluations": str(output / "evaluations"),
                            "prediction_metrics": str(metrics_path)},
              "interpretation": "Held-out generator ancestry tests transfer across synthetic structural distributions. Shared primitives, composition overlap, unequal corpus sizes and heuristic feature distance prevent identifying a new computational principle or proving family invention.",
              "limitations": ["Predictor errors and reconstruction compare different architecture distributions, not causal matched experiments.",
                              "A graph may resemble the held-out family without having that generator lineage.",
                              "Nearest feature distances depend on reference corpus size and ignore many attributed implementation details.",
                              "These diagnostic evaluations are additional to online search budgets."]}
    _atomic_json(output / "summary.json", result)
    return result
