"""Injected backend fixtures only: no EDA, simulation or tool discovery."""
import copy
import hashlib
import json
from pathlib import Path

import pytest

from monolith.architecture_graph import build_architecture, matmul_workload
from monolith.architecture_search import architecture_constraints, candidate_body
from monolith.architecture_sensitivity import (
    GENERATED_METHODS, SENSITIVITY_VERSION, _digest, _settings, _strict_metrics,
    _validate_candidate, run_architecture_sensitivity,
)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def source_evaluation(root, identity, constraints, period=2, cycles=10, seed=11):
    library = root / "test-only.lib"
    library.write_text("Not a real Liberty file. Unit tests inject all backends.\n")
    library_sha = hashlib.sha256(library.read_bytes()).hexdigest()
    directory = root / "shared-cache" / identity
    directory.mkdir(parents=True, exist_ok=True)
    mapped = directory / "mapped.v"
    mapped.write_text(f"// unchanged fake mapped fixture {identity}\n")
    specification = {"library_sha256": library_sha, "mapping_options": {}, "constraints": constraints, "code": {}}
    write(directory / "hardware-specification.json", specification)
    return {"status": "complete", "functional_passed": True, "synthesized": True,
            "mapped_resource_budget_passed": True, "hardware_id": identity,
            "request": {"seed": seed, "samples": 7, "timing_options": {"input_slew_ns": 0.05}},
            "artifacts": {"hardware_directory": str(directory)},
            "synthesis": {"mapped_verilog": str(mapped), "constraints": {"output_load_ff": 5.0},
                "specification": {"liberty": str(library), "liberty_sha256": library_sha}},
            "timing": {"status": "complete", "measurement_status": "measured", "constraints": {"output_load_ff": 5.0},
                "metrics": {"operating_period_ns": period, "estimated_frequency_hz": 1e9 / period},
                "verification": {"timing_data": {"status": "characterized", "clock_check_violations": False,
                    "worst_setup_slack_ns": .1, "worst_hold_slack_ns": .1,
                    "max_slew_violation_count": 0, "max_capacitance_violation_count": 0, "max_fanout_violation_count": 0}}},
            "metrics": {"latency_cycles": cycles, "operating_period_ns": period,
                        "estimated_execution_time_ns": cycles * period, "cell_area_library_units": 100},
            "cost": {"new_tool_invocations": 6, "new_synthesis_calls": 1,
                     "new_verification_calls": 3, "new_timing_calls": 2, "recorded_tool_invocations": 6}}


def fixture_campaign(root, matrix_size=2, closed_methods=None):
    constraints = architecture_constraints(matrix_size)
    runs, defaults, graphs = [], {}, {}
    for units, method in enumerate(GENERATED_METHODS, 1):
        graph = build_architecture(matmul_workload(matrix_size), {
            "chunk_sizes": [[matrix_size]] * (matrix_size * matrix_size),
            "unit_counts": {"mul": 0, "mac": units, "add": 0},
            "bank_counts": {"A": 1, "B": 1, "C": 1, "temp": 1},
        }, constraints=constraints)
        graphs[method] = graph
        evaluation = source_evaluation(root, method, constraints, period=units)
        if closed_methods is not None and method not in closed_methods:
            evaluation["timing"]["measurement_status"] = "timing_violations"
        defaults[method] = evaluation
        # An apparently faster failure must never win selection.
        failed = copy.deepcopy(evaluation)
        failed["timing"]["measurement_status"] = "design_rule_violations"
        failed["metrics"]["estimated_execution_time_ns"] = .1
        failed["error"] = "preserved original electrical failure"
        path = root / f"architecture-benchmarks/main/N{matrix_size}/seed11" / method / "observations.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        records = [
            {"proposal_index": 0, "architecture": graph, "body_digest": _digest(candidate_body(graph)),
             "evaluation": failed, "outcome": "evaluated"},
            {"proposal_index": 1, "architecture": graph, "body_digest": _digest(candidate_body(graph)),
             "evaluation": evaluation, "outcome": "evaluated"}]
        path.write_text("\n".join(json.dumps(row) for row in records) + "\n")
        runs.append({"config": {"workload": {"size": matrix_size}, "method": method, "seed": 11, "constraints": constraints},
                     "generated_observations": str(path)})
    write(root / "architecture-benchmarks/main/summary.json",
          {"status": "complete", "campaign": {"matrix_sizes": [matrix_size]}, "runs": runs})
    baseline_entries = []
    for variant, period in (("sequential", 7), ("systolic", 4)):
        rtl = root / f"published-{variant}.sv"
        rtl.write_text(f"// immutable published fixture {variant}\n")
        artifact = {"top": "fixture", "files": [str(rtl)], "matrix_size": matrix_size, "variant": variant}
        evaluation = source_evaluation(root, variant, constraints, period=period)
        defaults[variant] = evaluation
        baseline_entries.append({"matrix_size": matrix_size, "method": variant, "artifact": artifact,
                                 "constraints": constraints, "evaluation": evaluation})
    write(root / "architecture-baselines/summary.json", {"status": "complete", "entries": baseline_entries})
    return defaults, graphs


def backends(defaults, graphs, calls, *, failure_method=None):
    def evaluate(identity, kwargs):
        calls.append((identity, copy.deepcopy(kwargs)))
        result = copy.deepcopy(defaults[identity])
        load = kwargs["timing_options"]["output_load_ff"]
        # At 10 fF the selected trained graph loses to random; no reselection.
        factor = 4 if identity == "trained" and load == 10 else 1
        period = result["metrics"]["operating_period_ns"] * factor
        result["metrics"].update(operating_period_ns=period,
                                 estimated_execution_time_ns=period * result["metrics"]["latency_cycles"])
        result["timing"]["metrics"]["operating_period_ns"] = period
        result["timing"]["constraints"]["output_load_ff"] = load
        result["cost"] = {"new_tool_invocations": 2, "new_timing_calls": 2,
                          "new_synthesis_calls": 0, "new_verification_calls": 0, "recorded_tool_invocations": 6}
        if identity == failure_method and load == 10:
            # Even a stale successful label and numeric frequency cannot hide DRC.
            result["timing"]["verification"]["timing_data"]["max_capacitance_violation_count"] = 1
        return result

    def generated(graph, directory, **kwargs):
        identity = next(method for method, original in graphs.items() if graph == original)
        assert directory == Path(defaults[identity]["artifacts"]["hardware_directory"]).parent
        return evaluate(identity, kwargs)

    def compiled(artifact, size, directory, **kwargs):
        assert size == artifact["matrix_size"]
        return evaluate(artifact["variant"], kwargs)
    return generated, compiled


def test_frozen_selection_and_only_timing_load_changes(tmp_path):
    defaults, graphs = fixture_campaign(tmp_path)
    calls = []
    generated, compiled = backends(defaults, graphs, calls)
    result = run_architecture_sensitivity(tmp_path, evaluate_fn=generated, evaluate_compiled_fn=compiled)
    manifest = json.loads(Path(result["selection"]).read_text())
    assert len(calls) == 12  # Five generated controls plus reference, two perturbations.
    assert len(result["records"]) == 18
    assert set(manifest["generated_methods"]) == {"random", "evolutionary", "empirical", "untrained", "trained"}
    assert manifest["protocol"] == result["protocol"] == SENSITIVITY_VERSION
    assert manifest["selection"][-1]["variant"] == "systolic"
    assert all(item["source"]["proposal_index"] == 1 for item in manifest["selection"][:5])
    assert any(row["error"] == "preserved original electrical failure" for row in manifest["selection_audit"])
    for identity, kwargs in calls:
        assert kwargs["seed"] == 11 and kwargs["samples"] == 7
        assert kwargs["constraints"] == architecture_constraints(2)
        assert kwargs["synthesis_options"] == {}
        assert kwargs["timing_options"] == {"input_slew_ns": .05, "output_load_ff": kwargs["timing_options"]["output_load_ff"]}
        assert kwargs["timing_options"]["output_load_ff"] in (2.5, 10)
        assert kwargs["resume"] is True
    for method, graph in graphs.items():
        selected = next(item for item in manifest["selection"] if item["method"] == method)
        assert selected["architecture"] == graph
        assert selected["settings"]["original_mapped_sha256"] == hashlib.sha256(Path(defaults[method]["synthesis"]["mapped_verilog"]).read_bytes()).hexdigest()
    assert result["total_cost"]["new_tool_invocations"] == 24
    assert result["total_cost"]["new_synthesis_calls"] == 0
    assert Path(result["csv"]).read_text().count("\n") == 19
    at10 = next(row for row in result["rank_stability"] if row["output_load_ff"] == 10)
    assert not at10["full_rank_stable"] and at10["winner_methods"] == ["random"]
    assert at10["changed_pairwise_orderings"] > 0


def test_completed_resume_makes_no_backend_calls_and_preserves_costs(tmp_path):
    defaults, graphs = fixture_campaign(tmp_path)
    generated, compiled = backends(defaults, graphs, [])
    first = run_architecture_sensitivity(tmp_path, evaluate_fn=generated, evaluate_compiled_fn=compiled)
    fail = lambda *args, **kwargs: pytest.fail("completed sensitivity unexpectedly reevaluated")
    second = run_architecture_sensitivity(tmp_path, evaluate_fn=fail, evaluate_compiled_fn=fail)
    assert first["total_cost"] == second["total_cost"]
    assert second["backend_calls_this_invocation"] == 0
    assert second["cost_this_invocation"]["new_tool_invocations"] == 0
    with pytest.raises(FileExistsError, match="already exists"):
        run_architecture_sensitivity(tmp_path, resume=False)
    with pytest.raises(ValueError, match="timeout changed"):
        run_architecture_sensitivity(tmp_path, timeout=181)


def test_electrical_failure_has_no_frequency_execution_or_rank(tmp_path):
    defaults, graphs = fixture_campaign(tmp_path)
    generated, compiled = backends(defaults, graphs, [], failure_method="trained")
    result = run_architecture_sensitivity(tmp_path, evaluate_fn=generated, evaluate_compiled_fn=compiled)
    failed = next(row for row in result["records"] if row["method"] == "trained" and row["output_load_ff"] == 10)
    assert not failed["measured"]["timing_closed"]
    assert failed["measured"]["estimated_frequency_hz"] is None
    assert failed["measured"]["execution_ns"] is None and failed["rank"] is None
    assert failed["evaluation"]["timing"]["verification"]["timing_data"]["max_capacitance_violation_count"] == 1
    at10 = next(row for row in result["rank_stability"] if row["output_load_ff"] == 10)
    assert at10["lost_closure"] == ["trained"] and not at10["full_rank_stable"]


@pytest.mark.parametrize("mutation", ["rtl", "mapped", "library", "ledger", "selection"])
def test_changed_frozen_evidence_refuses_resume(tmp_path, mutation):
    defaults, graphs = fixture_campaign(tmp_path)
    generated, compiled = backends(defaults, graphs, [])
    result = run_architecture_sensitivity(tmp_path, evaluate_fn=generated, evaluate_compiled_fn=compiled)
    paths = {"rtl": tmp_path / "published-systolic.sv", "mapped": Path(defaults["trained"]["synthesis"]["mapped_verilog"]),
             "library": tmp_path / "test-only.lib", "ledger": tmp_path / "architecture-benchmarks/main/N2/seed11/trained/observations.jsonl",
             "selection": Path(result["selection"])}
    path = paths[mutation]
    if mutation == "selection":
        data = json.loads(path.read_text()); data["loads_ff"] = [5, 99]; path.write_text(json.dumps(data))
    else:
        path.write_text(path.read_text() + "\nchanged")
    with pytest.raises(ValueError, match="changed"):
        run_architecture_sensitivity(tmp_path, evaluate_fn=generated, evaluate_compiled_fn=compiled)


def test_backend_exception_is_preserved_and_not_retried(tmp_path):
    defaults, graphs = fixture_campaign(tmp_path)
    generated, compiled = backends(defaults, graphs, [])
    def failing(graph, *args, **kwargs):
        if graph == graphs["trained"]:
            raise RuntimeError("injected native job failure")
        return generated(graph, *args, **kwargs)
    result = run_architecture_sensitivity(tmp_path, evaluate_fn=failing, evaluate_compiled_fn=compiled)
    failures = [row for row in result["records"] if row["status"] == "sensitivity_error"]
    assert len(failures) == 2
    assert all("injected native job failure" in row["error"] for row in failures)
    assert result["cost_accounting"]["new_call_attribution_may_be_lower_bound"]
    again = run_architecture_sensitivity(tmp_path, evaluate_fn=lambda *a, **k: pytest.fail("retry"), evaluate_compiled_fn=compiled)
    assert again["backend_calls_this_invocation"] == 0


def test_changed_hardware_identity_is_retained_but_not_ranked(tmp_path):
    defaults, graphs = fixture_campaign(tmp_path)
    generated, compiled = backends(defaults, graphs, [])
    def changed(graph, *args, **kwargs):
        result = generated(graph, *args, **kwargs)
        result["hardware_id"] = "different mapping body"
        return result
    result = run_architecture_sensitivity(tmp_path, evaluate_fn=changed, evaluate_compiled_fn=compiled)
    failures = [row for row in result["records"] if row["status"] == "sensitivity_error"]
    assert len(failures) == 10
    assert all("hardware/cache identity" in row["error"] for row in failures)
    assert all(row["measured"]["estimated_frequency_hz"] is None for row in failures)
    assert result["total_cost"]["new_tool_invocations"] == 24


def test_interruption_resumes_same_reserved_candidate(tmp_path):
    defaults, graphs = fixture_campaign(tmp_path)
    seen = []
    def interrupt(graph, *args, **kwargs):
        seen.append(copy.deepcopy(graph))
        raise KeyboardInterrupt("test-only process interruption")
    with pytest.raises(KeyboardInterrupt):
        run_architecture_sensitivity(tmp_path, evaluate_fn=interrupt)
    pending = json.loads((tmp_path / "architecture-sensitivity/main/N2/trained/load-2.5ff.json").read_text())
    assert pending["phase"] == "requested"
    generated, compiled = backends(defaults, graphs, [])
    result = run_architecture_sensitivity(tmp_path, evaluate_fn=generated, evaluate_compiled_fn=compiled)
    assert seen[0] == graphs["trained"]
    assert result["cost_accounting"]["new_call_attribution_may_be_lower_bound"]


def test_missing_closed_method_is_an_explicit_shortfall(tmp_path):
    defaults, graphs = fixture_campaign(tmp_path)
    path = tmp_path / "architecture-benchmarks/main/N2/seed11/trained/observations.jsonl"
    records = [json.loads(text) for text in path.read_text().splitlines()]
    for record in records:
        record["evaluation"]["timing"]["measurement_status"] = "timing_violations"
    path.write_text("\n".join(json.dumps(row) for row in records) + "\n")
    calls = []
    generated, compiled = backends(defaults, graphs, calls)
    result = run_architecture_sensitivity(tmp_path, evaluate_fn=generated, evaluate_compiled_fn=compiled)
    assert result["status"] == "complete_with_shortfalls" and len(calls) == 10
    assert all(row["status"] == "unavailable" for row in result["records"] if row["method"] == "trained")


def test_untrained_only_closed_n4_control_is_frozen_and_perturbed(tmp_path):
    defaults, graphs = fixture_campaign(tmp_path, matrix_size=4, closed_methods={"untrained"})
    calls = []
    generated, compiled = backends(defaults, graphs, calls)
    def require_complete_selection_before_call(graph, *args, **kwargs):
        manifest = json.loads((tmp_path / "architecture-sensitivity/main/selection.json").read_text())
        assert len(manifest["selection"]) == 6
        assert {row["method"] for row in manifest["selection"]} == {
            "random", "evolutionary", "empirical", "untrained", "trained", "published_baseline"}
        return generated(graph, *args, **kwargs)
    result = run_architecture_sensitivity(tmp_path, evaluate_fn=require_complete_selection_before_call,
                                           evaluate_compiled_fn=compiled)
    manifest = json.loads(Path(result["selection"]).read_text())
    untrained = next(row for row in manifest["selection"] if row["method"] == "untrained")
    assert untrained["selection_status"] == "selected"
    assert untrained["architecture"] == graphs["untrained"]
    assert untrained["settings"]["original_mapped_sha256"] == hashlib.sha256(
        Path(defaults["untrained"]["synthesis"]["mapped_verilog"]).read_bytes()).hexdigest()
    assert all(row["selection_status"] == "unavailable" for row in manifest["selection"]
               if row["method"] not in ("untrained", "published_baseline"))
    assert {identity for identity, _ in calls} == {"untrained", "systolic"}
    assert len(calls) == 4
    records = [row for row in result["records"] if row["method"] == "untrained"]
    assert {row["output_load_ff"] for row in records} == {5.0, 2.5, 10.0}
    assert all(row["mapping_output_load_ff"] == 5.0 and not row["training_eligible"] for row in records)
    saved = next(row for row in records if row["output_load_ff"] == 5.0)
    assert saved["status"] == "saved_default" and not saved["evaluation_requested"]
    assert saved["cost"]["new_tool_invocations"] == 0
    assert result["total_cost"]["new_tool_invocations"] == 8
    assert result["status"] == "complete_with_shortfalls"


def test_old_three_method_manifest_cannot_silently_resume_as_five_method_study(tmp_path):
    defaults, graphs = fixture_campaign(tmp_path)
    generated, compiled = backends(defaults, graphs, [])
    result = run_architecture_sensitivity(tmp_path, evaluate_fn=generated, evaluate_compiled_fn=compiled)
    path = Path(result["selection"])
    manifest = json.loads(path.read_text())
    manifest["protocol"] = "monolith-v0.3-output-load-sensitivity-v1"
    manifest.pop("generated_methods")
    manifest["selection_digest"] = _digest({key: value for key, value in manifest.items() if key != "selection_digest"})
    write(path, manifest)
    fail = lambda *args, **kwargs: pytest.fail("incompatible frozen selection invoked backend")
    with pytest.raises(ValueError, match="protocol, method set or loads changed"):
        run_architecture_sensitivity(tmp_path, evaluate_fn=fail, evaluate_compiled_fn=fail)


@pytest.mark.parametrize("field,value", [("worst_hold_slack_ns", -.1), ("clock_check_violations", True),
                                         ("max_slew_violation_count", 1), ("max_fanout_violation_count", 1)])
def test_strict_metric_gate_rejects_stale_success_labels(tmp_path, field, value):
    evaluation = source_evaluation(tmp_path, "gate", architecture_constraints(2))
    evaluation["timing"]["verification"]["timing_data"][field] = value
    metrics = _strict_metrics(evaluation)
    assert not metrics["timing_closed"] and metrics["estimated_frequency_hz"] is None


def refreshed_evidence_fixture(root):
    constraints = architecture_constraints(2)
    evaluation = source_evaluation(root, "reused-physical-mapping", constraints)
    hardware_dir = Path(evaluation["artifacts"]["hardware_directory"])
    physical_path = hardware_dir / "hardware-specification.json"
    physical = json.loads(physical_path.read_text())
    old_code = {"architecture_compiler.py": "same-compiler", "architecture_graph.py": "same-graph",
                "architecture_eda.py": "same-mapper", "architecture_evaluation.py": "old-wrapper",
                "architecture_verification.py": "same-verifier", "architecture_timing.py": "timing-v2"}
    physical["code"] = old_code
    write(physical_path, physical)
    evidence = copy.deepcopy(physical)
    evidence["code"].update({"architecture_evaluation.py": "current-wrapper", "architecture_timing.py": "timing-v3"})
    evidence_path = hardware_dir / "requests/refreshed/evaluation-specification.json"
    write(evidence_path, evidence)
    evaluation["artifacts"]["evaluation"] = str(evidence_path.parent / "evaluation.json")
    for stage in ("evaluation", "verification", "timing"):
        evaluation["request"][f"{stage}_implementation_sha256"] = evidence["code"][f"architecture_{stage}.py"]
    return evaluation, constraints, evidence, evidence_path


def test_refreshed_timing_evidence_accepts_original_mapping_identity(tmp_path, monkeypatch):
    import monolith.architecture_evaluation as backend
    evaluation, constraints, evidence, evidence_path = refreshed_evidence_fixture(tmp_path)
    settings = _settings(evaluation, constraints)
    assert settings["synthesis_options"] == {}
    assert settings["hardware_id"] == "reused-physical-mapping"
    assert settings["backend_code_sha256"] == evidence["code"]
    assert settings["evaluation_specification"] == str(evidence_path)
    graph = {"frozen_test_graph": True}
    selected = {"settings": settings, "source_kind": "generated", "architecture": graph,
                "architecture_sha256": _digest(graph)}
    monkeypatch.setattr(backend, "_code_identity", lambda: evidence["code"])
    _validate_candidate(selected)  # Old physical timing-v2 hash must not reject v3 evidence.
    monkeypatch.setattr(backend, "_code_identity", lambda: {**evidence["code"], "architecture_timing.py": "different-timing"})
    with pytest.raises(ValueError, match="implementation changed"):
        _validate_candidate(selected)


@pytest.mark.parametrize("mutation", ["request_hash", "physical_code", "missing_specification"])
def test_current_evidence_must_match_request_and_physical_mapping(tmp_path, mutation):
    evaluation, constraints, evidence, evidence_path = refreshed_evidence_fixture(tmp_path)
    if mutation == "request_hash":
        evaluation["request"]["timing_implementation_sha256"] = "stale-timing"
    elif mutation == "physical_code":
        evidence["code"]["architecture_eda.py"] = "different-mapper"
        write(evidence_path, evidence)
    else:
        evidence_path.unlink()
    with pytest.raises(ValueError, match="mismatch|disagree|missing"):
        _settings(evaluation, constraints)


def test_frozen_current_evidence_specification_cannot_change(tmp_path, monkeypatch):
    evaluation, constraints, evidence, evidence_path = refreshed_evidence_fixture(tmp_path)
    settings = _settings(evaluation, constraints)
    graph = {"frozen_test_graph": True}
    selected = {"settings": settings, "source_kind": "generated", "architecture": graph,
                "architecture_sha256": _digest(graph)}
    evidence_path.write_text(evidence_path.read_text() + "\n")
    with pytest.raises(ValueError, match="evidence changed"):
        _validate_candidate(selected, injected=True)
