"""Shared evaluator policy tests. Mock labels are software fixtures, never data."""
import copy
import json
from pathlib import Path

import pytest

from monolith import architecture_evaluation as evaluation


@pytest.fixture
def backend(tmp_path, monkeypatch):
    from monolith import architecture_compiler, architecture_verification, architecture_eda, architecture_timing
    from monolith import real_eda, real_timing
    state = {"compile_status": "complete", "verification_status": "pass", "measured_performance_valid": True,
             "synthesis_status": "complete", "timing_status": "measured", "ff_count": 100,
             "latency_cycles": [9, 11, 10], "intervals": [13, 14], "calls": [], "mapped": set(), "timed": set()}
    library = tmp_path / "test-only.lib"
    library.write_text("test-only mocked library: no measured technology claims")
    graph = {"schema_version": "test-only", "mode": "executable", "workload": {"kind": "matmul", "size": 2},
             "nodes": [], "edges": [], "hierarchy": [], "program": [], "provenance": {"method": "trained"}}
    monkeypatch.setattr(evaluation, "_code_identity", lambda: {"test-only-stable-code": "v1"})
    monkeypatch.setattr(real_eda, "discover_toolchain", lambda: {"available": True, "test_only": True})
    monkeypatch.setattr(real_timing, "discover_opensta", lambda: {"available": True, "test_only": True})

    def compile_graph(graph, run_dir, compiler_variant="legacy", resume=True):
        state["calls"].append("compile")
        folder = Path(run_dir)
        folder.mkdir(parents=True, exist_ok=True)
        rtl, trace = folder / "test-only.v", folder / "trace.json"
        if not rtl.exists():
            rtl.write_text("module test_only; endmodule\n")
            trace.write_text('{"test_only": true}\n')
        return {"status": state["compile_status"], "rtl_files": [str(rtl)], "top": "test_only",
                "expected_latency_cycles": 1, "expected_schedule_cycles": 1,
                "static_analysis": {"activity": {}},
                "artifact_hashes": {str(rtl): evaluation._sha(rtl), str(trace): evaluation._sha(trace)}}

    def verify(files, top, size, run_dir, **kwargs):
        state["calls"].append(("verify", kwargs["seed"]))
        folder = Path(run_dir)
        folder.mkdir(parents=True, exist_ok=True)
        report = folder / "verification.json"
        report.write_text(json.dumps({"test_only": True, "seed": kwargs["seed"]}))
        artifacts = {"summary": str(report)}
        if state.get("missing_verification_artifact"):
            artifacts["simulator_log"] = str(folder / "missing-log.txt")
        return {"status": state["verification_status"], "measured_performance_valid": state["measured_performance_valid"],
                "metrics": {"latency_cycles": state["latency_cycles"], "output_accept_intervals_cycles": state["intervals"]},
                "new_tool_invocations": 2, "tool_invocations": 2, "artifacts": artifacts}

    def synthesize(files, top, run_dir, **kwargs):
        state["calls"].append("synthesize")
        if state.get("unknown_synthesis_attempt"):
            raise RuntimeError("Unfinished tool attempt; refusing an ambiguous rerun")
        folder = Path(run_dir)
        folder.mkdir(parents=True, exist_ok=True)
        mapped = folder / "mapped.v"
        netlist = folder / "mapped.json"
        log = folder / "tool.log"
        for path, content in ((mapped, "module test_only; endmodule\n"), (netlist, "{}"), (log, "test-only mock mapping\n")):
            if not path.exists():
                path.write_text(content)
        new = int(str(folder) not in state["mapped"])
        state["mapped"].add(str(folder))
        return {"status": state["synthesis_status"], "metrics": {"cell_count": 300, "cell_area_library_units": 123.0,
                "ff_count": state["ff_count"]}, "mapped_verilog": str(mapped), "mapped_json": str(netlist), "log_path": str(log),
                "new_tool_invocations": new, "tool_invocations": 1}

    def timing(netlist, top, library, run_dir, **kwargs):
        state["calls"].append("timing")
        folder = Path(run_dir)
        new = int(str(folder) not in state["timed"])
        state["timed"].add(str(folder))
        return {"status": "complete", "measurement_status": state["timing_status"],
                "metrics": {"operating_period_ns": 2.5 if state["timing_status"] == "measured" else None},
                "new_tool_invocations": new*2, "tool_invocations": 2, "reference": {},
                "verification": None if state["timing_status"] == "failed" else {}}

    monkeypatch.setattr(architecture_compiler, "compile_architecture", compile_graph)
    monkeypatch.setattr(architecture_verification, "verify_rtl", verify)
    monkeypatch.setattr(architecture_eda, "synthesize_architecture", synthesize)
    monkeypatch.setattr(architecture_timing, "run_sequential_timing", timing)
    state.update(graph=graph, library=library, cache=tmp_path / "cache")
    return state


def run(backend, **kwargs):
    return evaluation.evaluate_architecture(backend["graph"], backend["cache"], liberty=backend["library"], **kwargs)


@pytest.mark.parametrize("status", ["fail", "error", "timeout"])
def test_failed_verification_cannot_synthesize_or_enter_leaderboard(backend, status):
    from monolith.architecture_search import measured_metrics
    backend["verification_status"] = status
    result = run(backend)
    assert result["status"] == "verification_failed" and result["functional_passed"] is False
    assert "synthesize" not in backend["calls"] and "timing" not in backend["calls"]
    assert result["metrics"] == {} and result["synthesized"] is False
    assert measured_metrics(result)["eligible"] is False


def test_rejected_compiler_never_reaches_independent_tools(backend):
    backend["compile_status"] = "rejected"
    result = run(backend)
    assert result["status"] == "rejected" and backend["calls"] == ["compile"]
    assert result["cost"]["new_tool_invocations"] == 0


@pytest.mark.parametrize("status", ["failed", "timeout", "partial"])
def test_partial_or_failed_mapping_cannot_publish_partial_area(backend, status):
    from monolith.architecture_search import measured_metrics
    backend["synthesis_status"] = status
    result = run(backend)
    assert result["status"] == "synthesis_failed"
    assert result["functional_passed"] is True and result["synthesized"] is False
    assert result["metrics"].get("cell_area_library_units") is None
    assert "timing" not in backend["calls"] and measured_metrics(result)["eligible"] is False


def test_execution_uses_actual_observed_cycles_and_closed_timing(backend):
    from monolith.architecture_search import measured_metrics
    result = run(backend)
    assert result["status"] == "complete"
    assert result["compilation"]["expected_latency_cycles"] == 1
    assert result["metrics"]["latency_cycles"] == 11
    assert result["metrics"]["initiation_interval_cycles"] == 14
    assert result["metrics"]["estimated_execution_time_ns"] == 27.5
    assert result["metrics"]["estimated_matrices_per_second"] == pytest.approx(1e9/35)
    assert measured_metrics(result)["timing_closed"] is True


def test_wrapper_only_revision_rechecks_evidence_without_remapping(backend, monkeypatch):
    first = run(backend)
    monkeypatch.setattr(evaluation, "_code_identity", lambda: {
        "test-only-stable-code": "v1", "architecture_evaluation.py": "revised-evidence-gate"})
    second = run(backend)
    assert first["hardware_id"] == second["hardware_id"]
    assert first["evaluation_id"] != second["evaluation_id"]
    assert second["cost"]["new_synthesis_calls"] == 0
    assert second["cost"]["new_timing_calls"] == 0
    assert first["verification"]["artifacts"] == second["verification"]["artifacts"]


def test_timing_revision_reuses_rtl_verification_and_mapping(backend, monkeypatch):
    first = run(backend)
    monkeypatch.setattr(evaluation, "_code_identity", lambda: {
        "test-only-stable-code": "v1", "architecture_timing.py": "new-timing"})
    second = run(backend)
    assert first["hardware_id"] == second["hardware_id"]
    assert second["cost"]["new_synthesis_calls"] == 0
    assert second["cost"]["new_timing_calls"] == 2
    assert first["verification"]["artifacts"] == second["verification"]["artifacts"]


def test_verifier_revision_reverifies_without_remapping(backend, monkeypatch):
    first = run(backend)
    monkeypatch.setattr(evaluation, "_code_identity", lambda: {
        "test-only-stable-code": "v1", "architecture_verification.py": "new-verifier"})
    second = run(backend)
    assert first["hardware_id"] == second["hardware_id"]
    assert second["cost"]["new_synthesis_calls"] == second["cost"]["new_timing_calls"] == 0
    assert first["verification"]["artifacts"] != second["verification"]["artifacts"]


@pytest.mark.parametrize("timing_status", ["timing_violations", "design_rule_violations", "failed"])
def test_unclosed_timing_cannot_supply_execution_or_frequency(backend, timing_status):
    from monolith.architecture_search import measured_metrics
    backend["timing_status"] = timing_status
    result = run(backend)
    assert result["metrics"]["estimated_execution_time_ns"] is None
    assert result["metrics"]["estimated_matrices_per_second"] is None
    assert result["metrics"]["timing_usable"] is False
    measured = measured_metrics(result)
    assert measured["timing_closed"] is False and measured["execution_ns"] is None


def test_mapped_register_budget_failure_excludes_leaderboard(backend):
    from monolith.architecture_search import measured_metrics
    result = run(backend, constraints={"max_register_bits": 10})
    assert result["status"] == "resource_rejected" and result["mapped_resource_budget_passed"] is False
    assert "timing" not in backend["calls"] and measured_metrics(result)["eligible"] is False


def test_same_hardware_different_method_metadata_reuses_all_tools(backend):
    first = run(backend, seed=11)
    before = list(backend["calls"])
    backend["graph"].update(provenance={"method": "random", "seed": 999}, labels={"fake_score": 123},
                            transformations=[{"method": "different"}], decisions={"learned_log_probability": -3.})
    second = run(backend, seed=11)
    assert second["hardware_id"] == first["hardware_id"] and second["evaluation_id"] == first["evaluation_id"]
    assert second["reused"] is True and backend["calls"] == before
    assert second["cost"]["new_tool_invocations"] == 0
    assert second["cost"]["recorded_tool_invocations"] == first["cost"]["recorded_tool_invocations"]


def test_new_seed_reverifies_but_reuses_synthesis_and_timing(backend):
    first = run(backend, seed=11)
    second = run(backend, seed=23)
    assert second["hardware_id"] == first["hardware_id"] and second["evaluation_id"] != first["evaluation_id"]
    assert ("verify", 11) in backend["calls"] and ("verify", 23) in backend["calls"]
    assert second["cost"]["new_verification_calls"] == 2
    assert second["cost"]["new_synthesis_calls"] == second["cost"]["new_timing_calls"] == 0


def test_changed_artifact_is_rejected_without_tool_replay(backend):
    first = run(backend)
    rtl = Path(first["compilation"]["rtl_files"][0])
    rtl.write_text("modified after evaluation\n")
    before = list(backend["calls"])
    with pytest.raises(ValueError, match="artifact changed"):
        run(backend)
    assert backend["calls"] == before


def test_unknown_prior_tool_attempt_is_retained_and_never_silently_replayed(backend):
    backend["unknown_synthesis_attempt"] = True
    first = run(backend)
    assert first["status"] == "evaluation_error" and "ambiguous rerun" in first["error"]
    before = list(backend["calls"])
    second = run(backend)
    assert second["status"] == "evaluation_error" and second["reused"] is True
    assert second["cost"]["new_tool_invocations"] == 0 and backend["calls"] == before


def test_conflicting_campaign_and_candidate_limits_are_rejected(backend):
    backend["graph"]["constraints"] = {"max_register_bits": 200}
    with pytest.raises(ValueError, match="disagree"):
        run(backend, constraints={"max_register_bits": 300})
    assert backend["calls"] == []


@pytest.mark.parametrize("failure", ["invalid_measurements", "empty_latency", "empty_interval"])
def test_incomplete_verifier_measurement_cannot_start_synthesis(backend, failure):
    if failure == "invalid_measurements":
        backend["measured_performance_valid"] = False
    elif failure == "empty_latency":
        backend["latency_cycles"] = []
    else:
        backend["intervals"] = []
    result = run(backend)
    assert result["functional_passed"] is False
    assert "synthesize" not in backend["calls"] and "timing" not in backend["calls"]
    assert result["status"] in {"verification_failed", "evaluation_error"}


def test_missing_declared_verification_artifact_cannot_disappear_from_integrity_checks(backend):
    backend["missing_verification_artifact"] = True
    result = run(backend)
    assert result["status"] != "complete"
    assert result["functional_passed"] is False and result["synthesized"] is False


def test_compiler_trace_hash_is_checked_on_resume(backend):
    result = run(backend)
    trace = next(Path(path) for path in result["compilation"]["artifact_hashes"] if path.endswith("trace.json"))
    trace.write_text("altered trace\n")
    with pytest.raises(ValueError, match="artifact changed"):
        run(backend)


def test_native_compiled_accelerator_through_independent_shared_backend(tmp_path):
    from monolith.architecture_graph import build_architecture
    from monolith.real_eda import discover_toolchain
    from monolith.real_timing import default_liberty, discover_opensta
    library = default_liberty()
    if not discover_toolchain().get("available") or not discover_opensta().get("available") or library is None:
        pytest.skip("Native mapping/timing toolchain unavailable")
    graph = build_architecture(2, {"chunk_sizes": [[2]]*4,
            "unit_counts": {"mul": 0, "mac": 1, "add": 0},
            "bank_counts": {"A": 1, "B": 1, "C": 1, "temp": 1}, "read_ports": 2})
    result = evaluation.evaluate_architecture(graph, tmp_path, seed=23, samples=2, timeout=120, liberty=library)
    assert result["status"] == "complete", result.get("error", result)
    assert result["functional_passed"] is True and result["synthesized"] is True
    assert result["metrics"]["cell_area_library_units"] > 0
    assert result["metrics"]["latency_cycles"] == max(result["verification"]["metrics"]["latency_cycles"])
    if result["timing"]["measurement_status"] == "measured":
        assert result["metrics"]["estimated_execution_time_ns"] == pytest.approx(
            result["metrics"]["latency_cycles"]*result["timing"]["metrics"]["operating_period_ns"])
    else:
        assert result["metrics"]["estimated_execution_time_ns"] is None
    resumed = evaluation.evaluate_architecture(graph, tmp_path, seed=23, samples=2, timeout=120, liberty=library)
    assert resumed["reused"] is True and resumed["cost"]["new_tool_invocations"] == 0
