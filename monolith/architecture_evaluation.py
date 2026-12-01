"""Shared independent backend for generated and external-reference accelerators."""
from __future__ import annotations

import copy
import fcntl
import hashlib
import json
import math
from pathlib import Path
import time

EVALUATION_VERSION = "monolith-v03-evaluation-v1"


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _empty_cost():
    return {key: 0 for key in ("synthesis_requests", "new_synthesis_calls", "verification_requests",
        "new_verification_calls", "timing_requests", "new_timing_calls", "new_tool_invocations", "recorded_tool_invocations")}


def _remember(result, stage, value):
    cost = result["cost"]
    cost[stage + "_requests"] += 1
    new = int(value.get("new_tool_invocations", value.get("new_tool_calls", 0)))
    total = int(value.get("tool_invocations", value.get("tool_calls", 0)))
    cost["new_" + stage + "_calls"] += new
    cost["new_tool_invocations"] += new
    cost["recorded_tool_invocations"] += total


def _library(path):
    from .real_timing import default_liberty
    library = Path(path).resolve() if path else default_liberty()
    if library is None or not library.is_file():
        raise ValueError("v0.3 independent mapping requires an explicitly installed Liberty library")
    return library.resolve()


def _code_identity():
    names = ("architecture_compiler.py", "architecture_graph.py", "architecture_verification.py",
             "architecture_eda.py", "architecture_timing.py", "architecture_evaluation.py")
    return {name: _sha(Path(__file__).with_name(name)) for name in names}


def _physical_specification(specification):
    value = copy.deepcopy(specification)
    # Evidence stages do not alter compiled/mapped hardware. Their exact code
    # identities instead bind the request and corresponding verification/timing
    # cache, so a reporting/timing change does not repeat unrelated synthesis.
    for name in ("architecture_evaluation.py", "architecture_verification.py", "architecture_timing.py"):
        value.get("code", {}).pop(name, None)
    return value


def _verification_request_identity(request, original_specification):
    return {**{key: request[key] for key in ("body_id", "seed", "samples", "timeout", "max_cycles")},
            "implementation": request.get("verification_implementation_sha256",
                original_specification.get("code", {}).get("architecture_verification.py"))}


def _check_saved_artifacts(saved):
    for filename, expected in saved.get("artifact_hashes", {}).items():
        if not Path(filename).is_file() or _sha(filename) != expected:
            raise ValueError(f"Cached evaluation artifact changed: {filename}")


def _hardware_graph(graph, constraints):
    # These fields determine actual hardware and its explicit schedule. Proposal
    # scores, RNG traces and method names must not defeat cross-method reuse.
    keys = ("schema_version", "mode", "workload", "nodes", "edges", "hierarchy", "program")
    value = {key: copy.deepcopy(graph.get(key)) for key in keys}
    limits = copy.deepcopy(graph.get("constraints", {}))
    if not isinstance(limits, dict):
        raise ValueError("Architecture constraints must be an object")
    for key, maximum in (constraints or {}).items():
        if key in limits and limits[key] != maximum:
            raise ValueError(f"Candidate and campaign disagree on constraint {key}")
        limits[key] = maximum
    value["constraints"] = limits
    value["provenance"] = {"origin": "evaluation_normalization", "authentic_source": False,
                           "training_eligible": False, "interpretation": "Original proposal lineage remains in the search ledger."}
    value["transformations"] = []
    return value


def _artifacts(result):
    paths = set()
    required = set()
    compilation = result.get("compilation", {})
    paths.update(compilation.get("rtl_files", compilation.get("files", [])))
    if compilation.get("status", "complete") == "complete":
        required.update(paths)
    for filename, expected in compilation.get("artifact_hashes", {}).items():
        if not Path(filename).is_file() or _sha(filename) != expected:
            raise ValueError(f"Compiler evidence missing or changed: {filename}")
        paths.add(filename)
    verification = result.get("verification", {})
    paths.update(verification.get("artifacts", {}).values())
    if verification.get("status") == "pass":
        required.update(verification.get("artifacts", {}).values())
    synthesis = result.get("synthesis", {})
    synthesis_paths = {synthesis.get(key) for key in ("mapped_verilog", "mapped_json", "log_path") if synthesis.get(key)}
    paths.update(synthesis_paths)
    if synthesis.get("status") == "complete":
        required.update(synthesis_paths)
    timing = result.get("timing", {})
    for phase in (timing.get("reference") or {}, timing.get("verification") or {}):
        directory = phase.get("run_dir")
        if directory:
            for name, expected in phase.get("output_sha256", {}).items():
                filename = str(Path(directory) / name)
                if not Path(filename).is_file() or _sha(filename) != expected:
                    raise ValueError(f"Timing evidence missing or changed: {filename}")
                paths.add(filename)
    for filename in required:
        if not filename or not Path(filename).is_file():
            raise ValueError(f"Declared evaluation evidence missing: {filename}")
    return {str(Path(path).resolve()): _sha(path) for path in sorted(paths) if path and Path(path).is_file()}


def _observed_cycles_valid(verification):
    metrics = verification.get("metrics", {})
    def valid(values):
        return isinstance(values, list) and bool(values) and all(
            isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in values)
    return verification.get("measured_performance_valid") is True and all(
        valid(metrics.get(key)) for key in ("latency_cycles", "output_accept_intervals_cycles"))


def _evaluate(graph, artifact, cache_root, *, size, seed, samples, timeout, resume,
              constraints, liberty, synthesis_options, timing_options, compiler_variant):
    from .architecture_compiler import compile_architecture
    from .architecture_verification import verify_rtl
    from .architecture_eda import synthesize_architecture
    from .architecture_timing import run_sequential_timing, combine_execution_metrics
    from .real_eda import discover_toolchain
    from .real_timing import discover_opensta

    library = _library(liberty)
    if graph is not None:
        hardware = _hardware_graph(graph, constraints)
        input_identity = {"graph": hardware, "compiler_variant": compiler_variant}
        constraints = hardware["constraints"]
    else:
        artifact_variant = artifact.get("compiler_variant", "legacy")
        if compiler_variant != artifact_variant:
            raise ValueError("Requested compiler variant does not match the supplied compiled artifact")
        files = artifact.get("rtl_files", artifact.get("files", []))
        input_identity = {"files": {str(Path(path).resolve()): _sha(path) for path in files},
                          "top": artifact["top"], "size": size, "compiler_variant": compiler_variant}
    specification = {"version": EVALUATION_VERSION, "input": input_identity, "code": _code_identity(),
                     "library_sha256": _sha(library), "toolchain": discover_toolchain(),
                     "mapping_options": synthesis_options or {}, "constraints": constraints or {}}
    physical = _physical_specification(specification)
    body_id = _digest(physical)
    cache_root = Path(cache_root).resolve()
    directory = cache_root / body_id
    if not directory.exists():
        # Reuse pre-existing caches whose evidence-stage source hashes differed.
        # Every physical input, implementation hash and constraint must
        # agree. Original specifications and old evaluations remain untouched.
        for existing in sorted(cache_root.glob("*/hardware-specification.json")):
            if _physical_specification(json.loads(existing.read_text())) == physical:
                directory, body_id = existing.parent, existing.parent.name
                break
    directory.mkdir(parents=True, exist_ok=True)
    request = {"body_id": body_id, "seed": seed, "samples": samples, "timeout": timeout,
               "compiler_variant": compiler_variant,
               "max_cycles": (constraints or {}).get("max_cycles", 20000),
               "timing_options": timing_options or {}, "timing_tool": discover_opensta(),
               "evaluation_implementation_sha256": specification["code"].get("architecture_evaluation.py"),
               "verification_implementation_sha256": specification["code"].get("architecture_verification.py"),
               "timing_implementation_sha256": specification["code"].get("architecture_timing.py")}
    request_id = _digest(request)
    request_dir = directory / "requests" / request_id
    request_dir.mkdir(parents=True, exist_ok=True)
    path = request_dir / "evaluation.json"
    with (directory / ".evaluation.lock").open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another evaluator owns this hardware cache entry") from error
        if path.exists():
            if not resume:
                raise ValueError("Completed evaluation exists; use resume or a new cache")
            saved = json.loads(path.read_text())
            _check_saved_artifacts(saved)
            cost = dict(saved["cost"])
            for key in cost:
                if key.startswith("new_"):
                    cost[key] = 0
            return {**saved, "reused": True, "cost": cost, "elapsed_seconds_this_invocation": 0.0}
        if not (directory / "hardware-specification.json").exists():
            _write(directory / "hardware-specification.json", specification)
        _write(request_dir / "request.json", request)
        _write(request_dir / "evaluation-specification.json", specification)
        started = time.monotonic()
        result = {"protocol": EVALUATION_VERSION, "evaluation_id": request_id, "hardware_id": body_id,
                  "compiler_variant": compiler_variant,
                  "status": "running", "reused": False, "functional_passed": False, "synthesized": False,
                  "size": size, "cost": _empty_cost(), "metrics": {}, "request": request,
                  "artifacts": {"evaluation": str(path), "hardware_directory": str(directory)},
                  "training_eligible": False, "scope": "Independent finite RTL verification and pre-layout library estimates; no physical silicon or energy measurement."}
        try:
            compiled = (compile_architecture(hardware, directory / "compile", resume=resume,
                                             compiler_variant=compiler_variant)
                        if graph is not None else copy.deepcopy(artifact))
            result["compilation"] = compiled
            result["activity"] = compiled.get("static_analysis", {}).get("activity", {})
            if compiled.get("status", "complete") != "complete":
                result["status"] = "rejected"
            else:
                unit_limits = [(constraints or {})[key] for key in ("max_compute_units", "max_units") if key in (constraints or {})]
                unit_count = compiled.get("resource_accounting", {}).get("physical_compute_units")
                if unit_limits and (not isinstance(unit_count, int) or isinstance(unit_count, bool)
                                    or not all(unit_count <= limit for limit in unit_limits)):
                    raise ValueError("Physical compute-unit budget is exceeded or not accounted for")
                files = compiled.get("rtl_files", compiled.get("files", []))
                verification_dir = request_dir / "verification"
                original_specification = json.loads((directory / "hardware-specification.json").read_text())
                compare_request = _verification_request_identity(request, specification)
                if resume and not (verification_dir / "verification.json").exists():
                    for prior_path in sorted((directory / "requests").glob("*/request.json")):
                        prior = json.loads(prior_path.read_text())
                        if _verification_request_identity(prior, original_specification) == compare_request:
                            previous = prior_path.parent / "verification"
                            if (previous / "verification.json").is_file():
                                prior_evaluation = prior_path.parent / "evaluation.json"
                                if prior_evaluation.is_file():
                                    _check_saved_artifacts(json.loads(prior_evaluation.read_text()))
                                verification_dir = previous
                                break
                verified = verify_rtl(files, compiled["top"], size, verification_dir,
                    seed=seed, samples=samples, timeout=timeout, max_cycles=request["max_cycles"], resume=resume)
                result["verification"] = verified
                _remember(result, "verification", verified)
                if verified["status"] != "pass" or not _observed_cycles_valid(verified):
                    result["status"] = "verification_failed"
                else:
                    result["functional_passed"] = True
                    synthesis = synthesize_architecture(files, compiled["top"], directory / "synthesis",
                        liberty=library, timeout=timeout, resume=resume, **(synthesis_options or {}))
                    result["synthesis"] = synthesis
                    _remember(result, "synthesis", synthesis)
                    if synthesis["status"] != "complete":
                        result["status"] = "synthesis_failed"
                    else:
                        result["synthesized"] = True
                        result["metrics"].update(synthesis["metrics"])
                        ff_limits = [(constraints or {})[key] for key in ("max_register_bits", "max_storage_bits") if key in (constraints or {})]
                        within_budget = all(synthesis["metrics"]["ff_count"] <= limit for limit in ff_limits)
                        result["mapped_resource_budget_passed"] = within_budget
                        if not within_budget:
                            result["status"] = "resource_rejected"
                        else:
                            timing_id = _digest({"options": timing_options or {}, "tool": request["timing_tool"],
                                                 "implementation": request["timing_implementation_sha256"]})
                            timing = run_sequential_timing(synthesis["mapped_verilog"], compiled["top"], library,
                                directory / "timing" / timing_id, timeout=timeout, resume=resume, **(timing_options or {}))
                            result["timing"] = timing
                            _remember(result, "timing", timing)
                            observed = verified["metrics"]
                            latency = max(observed["latency_cycles"])
                            interval = max(observed["output_accept_intervals_cycles"])
                            result["execution_metrics"] = combine_execution_metrics(timing, latency, interval)
                            result["metrics"].update(result["execution_metrics"])
                            result["metrics"].update(latency_cycles=latency, initiation_interval_cycles=interval,
                                operating_period_ns=timing.get("metrics", {}).get("operating_period_ns"))
                            result["status"] = "complete"
        except (ValueError, RuntimeError, OSError, KeyError, TypeError) as error:
            result.update(status="evaluation_error", error=f"{type(error).__name__}: {error}")
        result["elapsed_seconds_this_invocation"] = time.monotonic() - started
        try:
            result["artifact_hashes"] = _artifacts(result)
        except (ValueError, OSError) as error:
            result.update(status="evaluation_error", error=f"{type(error).__name__}: {error}",
                          functional_passed=False, synthesized=False, metrics={}, artifact_hashes={})
        _write(path, result)
        return result


def evaluate_architecture(graph, run_dir, *, seed=42, samples=8, timeout=180, resume=True,
                          constraints=None, liberty=None, synthesis_options=None, timing_options=None,
                          compiler_variant="legacy"):
    if isinstance(graph, (str, Path)):
        graph = json.loads(Path(graph).read_text())
    return _evaluate(graph, None, run_dir, size=graph["workload"]["size"], seed=seed, samples=samples,
        timeout=timeout, resume=resume, constraints=constraints, liberty=liberty,
        synthesis_options=synthesis_options, timing_options=timing_options,
        compiler_variant=compiler_variant)


def evaluate_compiled_architecture(artifact, size, run_dir, *, seed=42, samples=8, timeout=180,
                                   resume=True, constraints=None, liberty=None,
                                   synthesis_options=None, timing_options=None, compiler_variant=None):
    compiler_variant = compiler_variant or artifact.get("compiler_variant", "legacy")
    return _evaluate(None, artifact, run_dir, size=size, seed=seed, samples=samples, timeout=timeout,
        resume=resume, constraints=constraints, liberty=liberty,
        synthesis_options=synthesis_options, timing_options=timing_options,
        compiler_variant=compiler_variant)
