"""Local, provenance-preserving Monolith Real-1 orchestration.

Authentic source, extracted views, neural proposals and EDA measurements have
separate artifacts. No analytical-v0 scores enter this workflow.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import time

PROTOCOL = "monolith-real-1-v1"
DEFAULT_FAMILIES = {"train": ["ibex", "picorv32"], "validation": ["serv"], "test": ["aes"]}


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        json.dump(value, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def _jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def _event(root, stage, **details):
    row = {"stage": stage, "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **details}
    with (root / "events.jsonl").open("a") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")
    print(json.dumps(row, sort_keys=True), flush=True)


def _protect(root):
    root = Path(root).resolve()
    legacy = Path(__file__).resolve().parents[1] / "runs"
    if any(root.is_relative_to(legacy / name) for name in ("monolith-v0", "monolith-v0.1")):
        raise ValueError("Real-1 requires a separate directory; historical v0/v0.1 artifacts are protected")
    if (root / "research_index.json").exists():
        raise ValueError("Existing v0.1 research directory cannot be used for Real-1")
    return root


def _environment(device):
    import torch
    import numpy
    import networkx
    from .real_eda import discover_toolchain
    from .learning import resolve_device
    return {"python": platform.python_version(), "platform": platform.platform(),
            "torch": torch.__version__, "numpy": numpy.__version__, "networkx": networkx.__version__,
            "device_requested": device, "device_selected": str(resolve_device(device)),
            "eda": discover_toolchain(), "determinism": "Seeds and RNG states are recorded; bitwise cross-device MPS reproducibility is not promised."}


def _source_stage(root, source_dir=None):
    from .real_sources import acquire_sources
    if source_dir is None:
        return acquire_sources(root)
    path = Path(source_dir).resolve()
    if path.is_dir():
        path = path / "manifest.json"
    manifest = json.loads(path.read_text())
    original_path = Path(manifest.get("reused_source_manifest", path)).resolve()
    if original_path.name != "manifest.json" or original_path.parent.name != "sources":
        raise ValueError("Reuse an authentic source manifest produced by real1-fetch")
    # Rebuild the complete manifest against immutable catalog Git blobs. This
    # verifies compilation lists, dependencies, parameters and family identity,
    # as well as bytes: caller-supplied hashes alone do not establish provenance.
    original = acquire_sources(original_path.parent.parent,
        source_ids=manifest["specification"]["selected_sources"], allow_download=False)
    core = {k: v for k, v in manifest.items() if k not in {"reused_source_manifest", "reused_source_manifest_sha256"}}
    if core != original:
        raise ValueError("Source manifest designs or provenance differ from the frozen upstream catalog")
    if manifest.get("reused_source_manifest_sha256", _hash(original_path)) != _hash(original_path):
        raise ValueError("Reused source manifest checksum changed")
    if original_path == (root / "sources/manifest.json").resolve():
        return original
    manifest = dict(original, reused_source_manifest=str(original_path), reused_source_manifest_sha256=_hash(original_path))
    destination = root / "sources/manifest.json"
    if destination.exists() and json.loads(destination.read_text()) != manifest:
        raise ValueError("Existing reused source manifest changed; use another run directory")
    _write(root / "sources/manifest.json", manifest)
    return manifest


def extract_corpus(root, sources, *, max_cells=32, max_views_per_module=16, design_ids=None, resume=True):
    extraction_started = time.monotonic()
    from .real_eda import elaborate_rtl
    from .rtl_graph import (extract_yosys_graph, extract_training_views, assign_family_splits,
                            audit_split_leakage, views_isomorphic)
    root = Path(root).resolve()
    directory = root / "extraction"
    summary_path = directory / "summary.json"
    specification = {"manifest_sha256": _hash(root / "sources/manifest.json"), "max_cells": max_cells,
                     "max_views_per_module": max_views_per_module, "design_ids": sorted(design_ids or []),
                     "family_split": DEFAULT_FAMILIES, "extractor_sha256": _hash(Path(__file__).with_name("rtl_graph.py"))}
    if summary_path.exists():
        saved = json.loads(summary_path.read_text())
        if saved["specification"] != specification:
            raise ValueError("Extraction configuration or sources changed; preserve this corpus and use a new run directory")
        if not resume:
            raise ValueError("Completed corpus exists and resume is disabled")
        if _hash(saved["views_path"]) != saved["views_sha256"]:
            raise ValueError("Extracted training corpus checksum changed")
        for design in saved["designs"]:
            if _hash(design["graph_path"]) != design["graph_sha256"]:
                raise ValueError("Saved hierarchical graph checksum changed")
            graph = json.loads(Path(design["graph_path"]).read_text())
            from .rtl_graph import restore_yosys_json
            if json.loads(Path(design["netlist_json"]).read_text()) != restore_yosys_json(graph):
                raise ValueError("Saved raw netlist diverges from its immutable hierarchical graph")
        return dict(saved, new_elaboration_tool_calls_this_invocation=0)
    requested = set(design_ids or [])
    available = {d["design_id"] for d in sources["designs"]}
    if requested - available:
        raise ValueError(f"Unknown source designs: {sorted(requested - available)}")
    designs, graphs, raw_views, failures = [], [], [], []
    new_calls = total_calls = 0
    for design in sources["designs"]:
        if requested and design["design_id"] not in requested:
            continue
        name = design["design_id"]
        _event(root, "elaborate", design_id=name, top=design["top"])
        result = elaborate_rtl(design["files"], design["top"], root / "eda/elaboration" / name,
                               include_dirs=design.get("include_dirs", ()), defines=design.get("defines", ()),
                               parameters=design.get("parameters", {}), resume=resume)
        new_calls += result.get("new_tool_calls", 0)
        total_calls += result.get("tool_calls", 0)
        if result["status"] != "complete":
            failures.append({"design_id": name, "result": result})
            continue
        provenance = {key: design.get(key) for key in (
            "design_id", "source_id", "parent_design", "family", "split_group", "commit", "repo_url",
            "authentic_source", "authenticity", "augmentation", "quality_tier", "license_spdx", "configuration_origin")}
        provenance["source_files"] = [{"path": row["relative_path"], "sha256": row["sha256"]}
                                      for row in design.get("source_files", [])]
        provenance["elaboration_result"] = str(root / "eda/elaboration" / name / "result.json")
        graph = extract_yosys_graph(result["hierarchical_json"], provenance, top=design["top"])
        graph_path = directory / "graphs" / (name + ".json")
        _write(graph_path, graph)
        views = extract_training_views(graph, max_cells=max_cells, min_cells=2,
                                       max_views_per_module=max_views_per_module)
        raw_views.extend(views)
        graphs.append(graph)
        designs.append({**design, "netlist_json": result["hierarchical_json"], "graph_path": str(graph_path),
                        "graph_sha256": _hash(graph_path), "counts": graph["counts"], "raw_view_count": len(views),
                        "elaboration": result})
    if not designs:
        raise RuntimeError("No authentic RTL design elaborated successfully; see EDA logs")
    # Deduplicate structurally identical views inside each family, retaining
    # lineage for all origins. Cross-family shared motifs remain explicit.
    _event(root, "deduplicate_views", raw_views=len(raw_views), parent_graphs=len(graphs))
    buckets, views, duplicates = defaultdict(list), [], []
    for position, view in enumerate(raw_views):
        if position and position % 100 == 0:
            _event(root, "deduplicate_progress", checked=position, total=len(raw_views), unique=len(views))
        key = view["provenance"]["family"], view["attributed_fingerprint"]
        existing = next((other for other in buckets[key] if views_isomorphic(view, other)), None)
        if existing is not None:
            origin = {"view_id": view["view_id"], "design_id": view["provenance"]["design_id"],
                      "source_module": view["source_module"], "source_cells": view["source_cells"]}
            existing.setdefault("duplicate_origins", []).append(origin)
            duplicates.append({"kept_view_id": existing["view_id"], **origin})
        else:
            buckets[key].append(view)
            views.append(view)
    views = assign_family_splits(views, train_families=DEFAULT_FAMILIES["train"],
                                 validation_families=DEFAULT_FAMILIES["validation"], test_families=DEFAULT_FAMILIES["test"])
    audit = audit_split_leakage(views, parent_graphs=graphs)
    path = directory / "views.jsonl"
    _jsonl(path, views)
    _write(directory / "deduplicated-origins.json", duplicates)
    _write(directory / "leakage-audit.json", audit)
    summary = {"status": "complete" if not failures else "partial", "specification": specification,
               "views_path": str(path), "views_sha256": _hash(path), "designs": designs, "failures": failures,
               "source_families": sorted({d["family"] for d in designs}),
               "independent_parent_designs": len({d["parent_design"] for d in designs}),
               "elaborated_module_tops": len(designs), "raw_views": len(raw_views),
               "unique_within_family_views": len(views), "deduplicated_views": len(duplicates),
               "trainable_views": sum(v["trainable"] for v in views),
               "views_by_split": dict(Counter(v["split"] for v in views)),
               "views_by_family": dict(Counter(v["provenance"]["family"] for v in views)),
               "leakage_audit": audit, "elaboration_tool_calls": total_calls,
               "new_elaboration_tool_calls_this_invocation": new_calls,
               "extraction_elapsed_seconds": time.monotonic() - extraction_started,
               "interpretation": "Views are dependent regions of four parent designs, not independent processor architectures. No fabricated workload or physical labels are attached. Extraction time records this completed construction pass; interrupted development attempts remain in the event log."}
    _write(summary_path, summary)
    return summary


def _candidate_designs(extraction, targets):
    from .rtl_graph import extract_training_views
    lookup = {d["design_id"]: d for d in extraction["designs"]}
    result = []
    for target in targets:
        if target not in lookup:
            raise ValueError(f"Candidate target was not extracted: {target}")
        design = lookup[target]
        # Corpus deduplication may retain the same module under a different
        # top-level hierarchy. Re-extract target-local names and bit bindings
        # from the saved parent graph; never transplant another module's IDs.
        graph = json.loads(Path(design["graph_path"]).read_text())
        spec = extraction["specification"]
        selected = [row for row in extract_training_views(graph, max_cells=spec["max_cells"],
            min_cells=2, max_views_per_module=spec["max_views_per_module"])
            if row["source_module"] == design["top"]]
        result.append({**design, "views": selected})
    return result


def run_real1(run_dir="runs/monolith-real-1", *, epochs=20, device="auto", seed=11,
              max_cells=32, max_views_per_module=16, candidate_budget=24,
              targets=None, design_ids=None, source_dir=None, liberty=None,
              stop_after="report", resume=True, simulation=True):
    root = _protect(run_dir)
    if min(epochs, max_views_per_module, candidate_budget) < 1 or max_cells < 2:
        raise ValueError("Epochs, view cap and candidate budget must be positive; max_cells must be >=2")
    if stop_after not in ("sources", "extract", "train", "candidates", "report"):
        raise ValueError("Unknown Real-1 stopping stage")
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".real1.lock").open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another Real-1 workflow owns this run directory") from exc
        return _run_locked(root, epochs, device, seed, max_cells, max_views_per_module, candidate_budget,
                           targets, design_ids, source_dir, liberty, stop_after, resume, simulation)


def _run_locked(root, epochs, device, seed, max_cells, max_views_per_module, candidate_budget,
                targets, design_ids, source_dir, liberty, stop_after, resume, simulation):
    targets = list(targets or ["serv__serv_alu", "aes__aes_encipher_block"])
    config = {"epochs": epochs, "seed": seed, "hidden": 128, "batch_size": 32, "max_cells": max_cells,
              "max_views_per_module": max_views_per_module, "candidate_budget": candidate_budget,
              "targets": targets, "design_ids": sorted(design_ids or []), "family_split": DEFAULT_FAMILIES,
              "source_dir": str(Path(source_dir).resolve()) if source_dir else None,
              "liberty": str(Path(liberty).resolve()) if liberty else None, "simulation": simulation}
    index_path = root / "real1_index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())
        if index["config"] != config:
            raise ValueError("Real-1 configuration changed; preserve this run and use a new directory")
        if not resume:
            raise ValueError("Existing Real-1 run requires resume")
    else:
        index = {"protocol": PROTOCOL, "config": config, "environment": _environment(device)}
    index["status"] = "running"
    index.pop("error", None)
    index.pop("completed_through", None)
    index.setdefault("invocations", []).append({"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                               "stop_after": stop_after, "environment": _environment(device)})
    _write(index_path, index)
    try:
        _event(root, "sources")
        index["sources"] = _source_stage(root, source_dir)
        _write(index_path, index)
        if stop_after == "sources":
            return _stop(root, index, stop_after)
        index["extraction"] = extract_corpus(root, index["sources"], max_cells=max_cells,
            max_views_per_module=max_views_per_module, design_ids=design_ids, resume=resume)
        _write(index_path, index)
        if stop_after == "extract":
            return _stop(root, index, stop_after)
        from .real_learning import train_real_model
        _event(root, "training", epochs=epochs, device=device)
        index["training"] = train_real_model(index["extraction"]["views_path"], root,
            epochs=epochs, device=device, seed=seed, hidden=128, batch_size=32, resume=resume)
        _write(index_path, index)
        if stop_after == "train":
            return _stop(root, index, stop_after)
        from .real_candidates import run_candidate_experiment
        _event(root, "candidates", budget_per_method_per_target=candidate_budget, targets=targets)
        designs = _candidate_designs(index["extraction"], targets)
        index["candidates"] = run_candidate_experiment(root, designs, root / "checkpoints/latest.pt",
            budget=candidate_budget, seed=seed, device=device, resume=resume, liberty=liberty)
        _write(index_path, index)
        if simulation:
            from .real_simulation import run_authentic_simulation
            _event(root, "authentic_simulation")
            index["simulation"] = run_authentic_simulation(root, index["sources"], resume=resume)
            _write(index_path, index)
        if stop_after == "candidates":
            return _stop(root, index, stop_after)
        statuses = [index[name].get("status", "complete") for name in ("extraction", "training", "candidates")]
        if simulation:
            statuses.append(index["simulation"].get("status", "complete"))
        index["status"] = "complete" if all(status == "complete" for status in statuses) else "partial"
        proofs = root / "independent-validation/ibex-alu-roundtrip-typed/validation.json"
        if proofs.exists():
            index["independent_validation"] = str(proofs)
        _write(index_path, index)
        from .real_report import build_real_report
        _event(root, "report")
        report = build_real_report(root)
        _event(root, index["status"])
        return {"status": index["status"], "run_dir": str(root), "report": report}
    except BaseException as exc:
        index.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=f"{type(exc).__name__}: {exc}")
        _write(index_path, index)
        _event(root, index["status"], error=index["error"])
        raise


def _stop(root, index, stage):
    index.update(status="partial", completed_through=stage)
    _write(root / "real1_index.json", index)
    return {"status": "partial", "completed_through": stage, "run_dir": str(root), "index": str(root / "real1_index.json")}
