"""Frozen-candidate output-load sensitivity; never a new search or training set.

The original 5 fF synthesis mapping is retained. Only operational STA output
loading changes. All evaluations use the same shared backend as the main study.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
from pathlib import Path
import re

from .architecture_search import COST_KEYS, _event, _lock, _write, candidate_body, measured_metrics

SENSITIVITY_VERSION = "monolith-v0.3-output-load-sensitivity-v2"
GENERATED_METHODS = ("trained", "random", "evolutionary", "empirical", "untrained")
LOADS_FF = (5.0, 2.5, 10.0)
SCOPE = ("Frozen selected architectures and original 5 fF synthesis mapping; only operational "
         "timing output load varies. Pre-layout Liberty estimates, not silicon frequency, power or energy. "
         "This post-selection sensitivity is not a new search, an independent test set or training data.")


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read(path):
    return json.loads(Path(path).read_text())


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _strict_metrics(evaluation):
    """Never infer a frequency from a setup-only period or an electrical failure."""
    result = measured_metrics(evaluation)
    timing = evaluation.get("timing") or {}
    verified = (timing.get("verification") or {}).get("timing_data") or {}
    no_electrical_failures = all(_finite(verified.get(key)) and verified[key] == 0 for key in
        ("max_slew_violation_count", "max_capacitance_violation_count", "max_fanout_violation_count"))
    closed = (result["timing_closed"] and timing.get("status") == "complete"
              and verified.get("status") == "characterized"
              and verified.get("clock_check_violations") is False and no_electrical_failures
              and all(_finite(verified.get(key)) and verified[key] >= -0.000001
                      for key in ("worst_setup_slack_ns", "worst_hold_slack_ns")))
    timing_period = (timing.get("metrics") or {}).get("operating_period_ns")
    closed = (closed and _finite(timing_period) and timing_period > 0
              and math.isclose(timing_period, result["operating_period_ns"], rel_tol=1e-10))
    result["timing_closed"] = bool(closed)
    result["estimated_frequency_hz"] = 1e9 / result["operating_period_ns"] if closed else None
    if not closed:
        result.update(execution_ns=None, operating_period_ns=None)
    return result


def _cost():
    return {key: 0 for key in COST_KEYS}


def _add_cost(total, evaluation):
    for key in COST_KEYS:
        value = (evaluation.get("cost") or {}).get(key, 0)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            total[key] += value


def _settings(evaluation, constraints):
    """Recover exact mapping options, avoiding {} versus explicit-default cache drift."""
    from .architecture_evaluation import _physical_specification

    request = evaluation["request"]
    hardware_dir = Path(evaluation["artifacts"]["hardware_directory"]).resolve()
    specification_path = hardware_dir / "hardware-specification.json"
    specification = _read(specification_path)
    # Physical mapping specifications are immutable across evidence-only
    # revisions. A refreshed request binds its current evaluator/verifier/STA
    # implementation separately; do not mistake old mapping metadata for the
    # code that produced the selected current timing evidence.
    request_fields = {
        "evaluation_implementation_sha256": "architecture_evaluation.py",
        "verification_implementation_sha256": "architecture_verification.py",
        "timing_implementation_sha256": "architecture_timing.py",
    }
    evaluation_path = evaluation.get("artifacts", {}).get("evaluation")
    evidence_path = Path(evaluation_path).resolve().parent / "evaluation-specification.json" if evaluation_path else None
    if evidence_path is not None and evidence_path.is_file():
        evidence_specification = _read(evidence_path)
        if _physical_specification(evidence_specification) != _physical_specification(specification):
            raise ValueError("Request evidence and original physical mapping specifications disagree")
        for request_key, code_key in request_fields.items():
            expected = evidence_specification.get("code", {}).get(code_key)
            if not isinstance(expected, str) or not expected or request.get(request_key) != expected:
                raise ValueError(f"Request evidence implementation identity mismatch: {code_key}")
    else:
        if any(key in request for key in request_fields):
            raise ValueError("Current request evidence specification is missing")
        # Legacy requests predate stage identities. They remain usable only if
        # their complete original code identity still matches current code.
        evidence_path = None
        evidence_specification = specification
    synthesis = evaluation["synthesis"]
    synthesis_spec = synthesis["specification"]
    library = Path(synthesis_spec["liberty"]).resolve()
    if _sha(library) != specification["library_sha256"] or _sha(library) != synthesis_spec["liberty_sha256"]:
        raise ValueError("The original Liberty library is missing or changed")
    if specification.get("constraints") != constraints:
        raise ValueError("Saved candidate and backend resource constraints disagree")
    if synthesis["constraints"].get("output_load_ff") != 5.0:
        raise ValueError("Sensitivity requires the unchanged original 5 fF mapping")
    if evaluation["timing"]["constraints"].get("output_load_ff") != 5.0:
        raise ValueError("Default timing must use the original 5 fF output load")
    if (not isinstance(request.get("seed"), int) or isinstance(request.get("seed"), bool)
            or not isinstance(request.get("samples"), int) or isinstance(request.get("samples"), bool)):
        raise ValueError("Original verification seed/sample count missing")
    mapped = Path(synthesis["mapped_verilog"]).resolve()
    return {"cache_root": str(hardware_dir.parent), "hardware_id": evaluation["hardware_id"],
            "seed": request["seed"], "samples": request["samples"], "constraints": constraints,
            "liberty": str(library), "liberty_sha256": _sha(library),
            "synthesis_options": specification.get("mapping_options", {}),
            "timing_options": request.get("timing_options", {}),
            "default_timing_constraints": evaluation["timing"]["constraints"],
            "original_mapped_verilog": str(mapped), "original_mapped_sha256": _sha(mapped),
            "hardware_specification": str(specification_path),
            "hardware_specification_sha256": _sha(specification_path),
            "evaluation_specification": str(evidence_path) if evidence_path is not None else None,
            "evaluation_specification_sha256": _sha(evidence_path) if evidence_path is not None else None,
            "backend_code_sha256": evidence_specification.get("code", {})}


def _freeze_selected(selected, record, constraints):
    selected.update(selection_status="selected", default_evaluation=copy.deepcopy(record["evaluation"]),
                    default_metrics=_strict_metrics(record["evaluation"]), training_eligible=False)
    try:
        if selected["source_kind"] == "generated":
            graph = copy.deepcopy(record["architecture"])
            body_hash = _digest(candidate_body(graph))
            if record.get("body_digest") and record["body_digest"] != body_hash:
                raise ValueError("Saved generated architecture body digest changed")
            selected.update(architecture=graph, body_digest=body_hash, architecture_sha256=_digest(graph))
        else:
            artifact = copy.deepcopy(record["artifact"])
            files = artifact.get("rtl_files", artifact.get("files", []))
            if not files:
                raise ValueError("Published baseline contains no saved RTL files")
            files = set(files)
            files.update(artifact[key] for key in ("adapter_path", "manifest_path") if artifact.get(key))
            selected.update(artifact=artifact, artifact_sha256=_digest(artifact),
                            rtl_sha256={str(Path(path).resolve()): _sha(path) for path in sorted(files)})
        selected["settings"] = _settings(record["evaluation"], constraints)
    except (KeyError, ValueError, OSError, TypeError) as error:
        selected.update(selection_status="selection_error", error=f"{type(error).__name__}: {error}")
    selected["candidate_id"] = _digest({key: value for key, value in selected.items()
                                        if key not in ("default_evaluation", "default_metrics", "settings")})
    return selected


def _select(root, campaign_name):
    campaign_dir = root / "architecture-benchmarks" / campaign_name
    summary_path = campaign_dir / "summary.json"
    benchmark = _read(summary_path)
    if benchmark.get("status") != "complete":
        raise ValueError("Freeze sensitivity only after the main benchmark completes")
    sizes = benchmark["campaign"]["matrix_sizes"]
    source_hashes = {str(summary_path): _sha(summary_path)}
    candidates = {(size, method): [] for size in sizes for method in GENERATED_METHODS}
    audit = []
    for run in benchmark.get("runs", []):
        config = run["config"]
        size, method = config["workload"]["size"], config["method"]
        if (size, method) not in candidates:
            continue
        path = Path(run["generated_observations"]).resolve()
        source_hashes[str(path)] = _sha(path)
        for line, text in enumerate(path.read_text().splitlines(), 1):
            if not text.strip():
                continue
            record = json.loads(text)
            evaluation = record.get("evaluation") or {}
            metrics = _strict_metrics(evaluation)
            reference = {"path": str(path), "line": line, "proposal_index": record.get("proposal_index"),
                         "campaign_seed": config["seed"], "record_sha256": _digest(record)}
            audit.append({"matrix_size": size, "method": method, "source": reference,
                          "outcome": record.get("outcome"), "backend_status": evaluation.get("status"),
                          "measurement_status": (evaluation.get("timing") or {}).get("measurement_status"),
                          "timing_closed": metrics["timing_closed"],
                          "error": record.get("error") or evaluation.get("error")})
            if metrics["timing_closed"] and record.get("architecture"):
                candidates[size, method].append((metrics["execution_ns"], config["seed"],
                    record.get("proposal_index", line), reference, record, config["constraints"]))
    baselines_path = root / "architecture-baselines" / "summary.json"
    baselines = _read(baselines_path) if baselines_path.exists() else {"entries": []}
    if baselines_path.exists():
        source_hashes[str(baselines_path)] = _sha(baselines_path)
    selected = []
    for size in sizes:
        for method in GENERATED_METHODS:
            base = {"matrix_size": size, "method": method, "source_kind": "generated"}
            options = candidates[size, method]
            if not options:
                selected.append({**base, "selection_status": "unavailable", "training_eligible": False,
                                 "reason": "No saved generated candidate has verified closed timing", "candidate_id": _digest(base)})
                continue
            _, _, _, reference, record, constraints = min(options, key=lambda item: item[:3])
            selected.append(_freeze_selected({**base, "source": reference}, record, constraints))
        options = []
        for index, record in enumerate(baselines.get("entries", [])):
            if record.get("matrix_size") != size:
                continue
            metrics = _strict_metrics(record.get("evaluation") or {})
            audit.append({"matrix_size": size, "method": "published_baseline", "variant": record.get("method"),
                          "source": {"path": str(baselines_path), "entry": index},
                          "backend_status": record.get("evaluation", {}).get("status"),
                          "timing_closed": metrics["timing_closed"], "error": record.get("evaluation", {}).get("error")})
            if metrics["timing_closed"]:
                options.append((metrics["execution_ns"], str(record.get("method")), index, record))
        base = {"matrix_size": size, "method": "published_baseline", "source_kind": "published_rtl"}
        if options:
            _, variant, index, record = min(options, key=lambda item: item[:3])
            selected.append(_freeze_selected({**base, "variant": variant,
                "source": {"path": str(baselines_path), "entry": index, "record_sha256": _digest(record)}},
                record, record["constraints"]))
        else:
            selected.append({**base, "selection_status": "unavailable", "training_eligible": False,
                             "reason": "No saved published baseline has verified closed timing", "candidate_id": _digest(base)})
    result = {"protocol": SENSITIVITY_VERSION, "campaign_name": campaign_name, "matrix_sizes": sizes,
              "generated_methods": list(GENERATED_METHODS),
              "loads_ff": list(LOADS_FF), "selection": selected, "source_sha256": source_hashes,
              "selection_audit": audit, "training_eligible": False, "scope": SCOPE,
              "selection_policy": "Lowest default closed-timing execution_ns per method and N across saved campaign seeds; published baseline uses fastest closed variant. No selection at perturbed loads."}
    result["selection_digest"] = _digest(result)
    return result


def _validate_frozen(manifest):
    if _digest({key: value for key, value in manifest.items() if key != "selection_digest"}) != manifest["selection_digest"]:
        raise ValueError("Frozen sensitivity selection manifest changed")
    if (manifest.get("protocol") != SENSITIVITY_VERSION
            or manifest.get("generated_methods") != list(GENERATED_METHODS)
            or manifest.get("loads_ff") != list(LOADS_FF)):
        raise ValueError("Frozen sensitivity protocol, method set or loads changed; preserve the original run and use a new campaign")
    for path, expected in manifest["source_sha256"].items():
        if not Path(path).is_file() or _sha(path) != expected:
            raise ValueError(f"Frozen sensitivity source changed: {path}")


def _validate_candidate(selected, injected=False):
    settings = selected["settings"]
    expected_files = {settings["liberty"]: settings["liberty_sha256"],
                           settings["original_mapped_verilog"]: settings["original_mapped_sha256"],
                           settings["hardware_specification"]: settings["hardware_specification_sha256"],
                           **selected.get("rtl_sha256", {})}
    if settings.get("evaluation_specification"):
        expected_files[settings["evaluation_specification"]] = settings["evaluation_specification_sha256"]
    for path, expected in expected_files.items():
        if not Path(path).is_file() or _sha(path) != expected:
            raise ValueError(f"Frozen sensitivity hardware/library evidence changed: {path}")
    if selected["source_kind"] == "generated" and _digest(selected["architecture"]) != selected["architecture_sha256"]:
        raise ValueError("Frozen generated graph changed")
    if selected["source_kind"] == "published_rtl" and _digest(selected["artifact"]) != selected["artifact_sha256"]:
        raise ValueError("Frozen published artifact changed")
    if not injected:
        from .architecture_evaluation import _code_identity
        if settings["backend_code_sha256"] != _code_identity():
            raise ValueError("Default evaluation backend implementation changed; do not reinterpret historical mapping")


def _run_case(selected, load, directory, selection_digest, timeout, evaluate_fn, compiled_fn):
    path = directory / f"N{selected['matrix_size']}" / selected["method"] / f"load-{load:g}ff.json"
    request_id = _digest([selection_digest, selected["candidate_id"], load])
    old = _read(path) if path.exists() else None
    if old and old.get("request_id") != request_id:
        raise ValueError(f"Sensitivity case identity changed: {path}")
    if old and old.get("phase") == "complete":
        return old, False
    record = {"request_id": request_id, "candidate_id": selected["candidate_id"],
              "matrix_size": selected["matrix_size"], "method": selected["method"],
              "variant": selected.get("variant"), "output_load_ff": load, "mapping_output_load_ff": 5.0,
              "phase": "planned", "training_eligible": False, "evaluation_requested": False,
              "cost": _cost(), "new_call_attribution_may_be_lower_bound": bool(old),
              "source": selected.get("source"), "selection_status": selected["selection_status"]}
    called = False
    if selected["selection_status"] != "selected":
        record.update(status=selected["selection_status"], error=selected.get("error") or selected.get("reason"),
                      measured=_strict_metrics({}))
    elif load == 5.0:
        record.update(status="saved_default", evaluation=selected["default_evaluation"],
                      measured=selected["default_metrics"], reused=True)
    else:
        record.update(phase="requested", evaluation_requested=True)
        _write(path, record)
        _event(directory / "ledger.jsonl", {"event": "sensitivity_requested", "request_id": request_id,
                                            "candidate_id": selected["candidate_id"], "load_ff": load})
        try:
            settings = selected["settings"]
            injected = evaluate_fn is not None if selected["source_kind"] == "generated" else compiled_fn is not None
            _validate_candidate(selected, injected=injected)
            kwargs = {key: copy.deepcopy(settings[key]) for key in
                      ("seed", "samples", "constraints", "liberty", "synthesis_options")}
            kwargs.update(timeout=timeout, resume=True,
                          timing_options={**settings["timing_options"], "output_load_ff": load})
            if selected["source_kind"] == "generated":
                if evaluate_fn is None:
                    from .architecture_evaluation import evaluate_architecture
                    evaluate_fn = evaluate_architecture
                called = True
                evaluation = evaluate_fn(copy.deepcopy(selected["architecture"]), Path(settings["cache_root"]), **kwargs)
            else:
                if compiled_fn is None:
                    from .architecture_evaluation import evaluate_compiled_architecture
                    compiled_fn = evaluate_compiled_architecture
                called = True
                evaluation = compiled_fn(copy.deepcopy(selected["artifact"]), selected["matrix_size"],
                                         Path(settings["cache_root"]), **kwargs)
            record.update(evaluation=evaluation, cost=evaluation.get("cost", _cost()),
                          status=evaluation.get("status", "evaluation_error"), reused=evaluation.get("reused", False),
                          measured=_strict_metrics(evaluation), error=evaluation.get("error"))
            if evaluation.get("hardware_id") != settings["hardware_id"]:
                raise ValueError("Sensitivity backend changed the original hardware/cache identity")
            if evaluation.get("synthesized"):
                mapped = evaluation.get("synthesis", {}).get("mapped_verilog")
                if not mapped or _sha(mapped) != settings["original_mapped_sha256"]:
                    raise ValueError("Sensitivity backend changed the original 5 fF mapped netlist")
            _validate_candidate(selected, injected=injected)
        except Exception as error:
            record.update(status="sensitivity_error", error=f"{type(error).__name__}: {error}",
                          measured=_strict_metrics({}), actual_call_cost_unknown=called and "evaluation" not in record)
    evidence = record.get("evaluation") or {}
    record.update(phase="complete", backend_called=called, backend_status=evidence.get("status"),
                  timing_status=(evidence.get("timing") or {}).get("measurement_status"),
                  verification_status=(evidence.get("verification") or {}).get("status"),
                  synthesis_status=(evidence.get("synthesis") or {}).get("status"))
    _write(path, record)
    _event(directory / "ledger.jsonl", {"event": "sensitivity_completed", "request_id": request_id,
                                        "status": record["status"], "cost": record["cost"]})
    return record, called


def _rankings(records, sizes):
    reports = []
    for size in sizes:
        default = {row["candidate_id"]: row for row in records if row["matrix_size"] == size and row["output_load_ff"] == 5.0
                   and row["measured"]["timing_closed"]}
        for load in LOADS_FF:
            rows = [row for row in records if row["matrix_size"] == size and row["output_load_ff"] == load]
            closed = {row["candidate_id"]: row for row in rows if row["measured"]["timing_closed"]}
            common = sorted(default.keys() & closed.keys())
            changed = 0
            for i, left in enumerate(common):
                for right in common[i + 1:]:
                    a = default[left]["measured"]["execution_ns"] - default[right]["measured"]["execution_ns"]
                    b = closed[left]["measured"]["execution_ns"] - closed[right]["measured"]["execution_ns"]
                    changed += ((a > 0) - (a < 0)) != ((b > 0) - (b < 0))
            for row in rows:
                value = row["measured"]["execution_ns"]
                row["rank"] = 1 + sum(other["measured"]["execution_ns"] < value for other in closed.values()) if value is not None else None
                old = default.get(row["candidate_id"])
                row["default_rank"] = 1 + sum(other["measured"]["execution_ns"] < old["measured"]["execution_ns"] for other in default.values()) if old else None
                row["rank_change"] = row["rank"] - row["default_rank"] if row["rank"] is not None and row["default_rank"] is not None else None
                row["execution_ratio_to_default"] = value / old["measured"]["execution_ns"] if value is not None and old else None
            reports.append({"matrix_size": size, "output_load_ff": load,
                "timing_closed": len(closed), "selected_slots": len(rows), "default_timing_closed": len(default),
                "lost_closure": [default[key]["method"] for key in default.keys() - closed.keys()],
                "winner_methods": sorted(row["method"] for row in rows if row["rank"] == 1),
                "comparable_pairs": len(common) * (len(common) - 1) // 2, "changed_pairwise_orderings": changed,
                "ordering_unchanged_on_common_candidates": changed == 0,
                "full_rank_stable": bool(default) and len(closed) == len(rows) == len(default) and changed == 0})
    return reports


def run_architecture_sensitivity(run_dir, campaign_name="main", resume=True, timeout=180, *,
                                 evaluate_fn=None, evaluate_compiled_fn=None):
    """Re-evaluate frozen winners at 2.5/10 fF, retaining 5 fF mapping and defaults.

    Explicit evaluator injection is for unit tests; production uses the shared
    architecture backend. Completed cases, including failures, are never retried
    or replaced on resume. Interrupted reservations resume the same candidate.
    """
    if not re.fullmatch(r"[A-Za-z0-9_-]+", campaign_name):
        raise ValueError("campaign_name must use letters, digits, underscores or hyphens")
    if not _finite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")
    root = Path(run_dir).resolve()
    directory = root / "architecture-sensitivity" / campaign_name
    with _lock(directory):
        selection_path = directory / "selection.json"
        if selection_path.exists():
            if not resume:
                raise FileExistsError("Sensitivity already exists; use resume or a new campaign")
            manifest = _read(selection_path)
        else:
            manifest = _select(root, campaign_name)
            manifest["timeout"] = timeout
            manifest["selection_digest"] = _digest({key: value for key, value in manifest.items() if key != "selection_digest"})
            _write(selection_path, manifest)
        _validate_frozen(manifest)
        if manifest.get("timeout") != timeout:
            raise ValueError("Frozen sensitivity timeout changed; use original invocation settings")
        rows, current_cost, current_requests = [], _cost(), 0
        for selected in manifest["selection"]:
            if selected["selection_status"] == "selected":
                injected = evaluate_fn is not None if selected["source_kind"] == "generated" else evaluate_compiled_fn is not None
                _validate_candidate(selected, injected=injected)
            for load in LOADS_FF:
                record, called = _run_case(selected, load, directory, manifest["selection_digest"], timeout,
                                           evaluate_fn, evaluate_compiled_fn)
                rows.append(record)
                if called:
                    current_requests += 1
                    _add_cost(current_cost, record)
        rankings = _rankings(rows, manifest["matrix_sizes"])
        total_cost = _cost()
        for row in rows:
            _add_cost(total_cost, row)
        result = {"protocol": SENSITIVITY_VERSION, "status": "complete" if all(row["selection_status"] == "selected" and row["status"] != "sensitivity_error" for row in rows) else "complete_with_shortfalls",
                  "selection": str(selection_path), "selection_digest": manifest["selection_digest"],
                  "campaign_name": campaign_name, "scope": SCOPE, "training_eligible": False,
                  "generated_methods": list(GENERATED_METHODS),
                  "records": rows, "rank_stability": rankings, "total_cost": total_cost,
                  "cost_this_invocation": current_cost, "backend_calls_this_invocation": current_requests,
                  "evaluation_requests": sum(bool(row["evaluation_requested"]) for row in rows),
                  "backend_calls_recorded": sum(bool(row.get("backend_called")) for row in rows),
                  "backend_cache_hits": sum(bool(row.get("reused")) for row in rows if row["evaluation_requested"]),
                  "cost_accounting": {"default_observations_cost_no_new_requests": True,
                    "new_calls_are_actual_backend_reported_invocations": True,
                    "recorded_tool_invocations_are_not_deduplicated_physical_cost": True,
                    "new_call_attribution_may_be_lower_bound": any(row.get("actual_call_cost_unknown") or row["new_call_attribution_may_be_lower_bound"] for row in rows)},
                  "csv": str(directory / "sensitivity.csv"), "ledger": str(directory / "ledger.jsonl")}
        columns = ("matrix_size", "method", "variant", "candidate_id", "output_load_ff", "mapping_output_load_ff",
                   "status", "backend_status", "timing_status", "verification_status", "synthesis_status",
                   "timing_closed", "area", "cycles", "operating_period_ns", "estimated_frequency_hz",
                   "execution_ns", "rank", "default_rank", "rank_change", "execution_ratio_to_default", "reused", "error")
        with (directory / "sensitivity.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for row in rows:
                values = {**row, **row["measured"]}
                writer.writerow({key: values.get(key) for key in columns})
        _write(directory / "summary.json", result)
        return result
