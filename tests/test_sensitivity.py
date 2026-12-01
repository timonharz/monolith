import copy
import json

import pytest

from monolith.evaluator import evaluate, wiring_demonstration
from monolith.graph import Architecture, Edge, Node, validate_graph
from monolith.sensitivity import (Assumptions, default_scenarios, evaluate_sensitivity,
                                  rescore_evaluation, run_sensitivity, _kendall, _ranks)
from monolith.workload import ResourceBudget, Workload


def small_graph(kind="vector", memory_bandwidth=256):
    return Architecture(
        [Node(0, "io_in", {"bandwidth": 256}),
         Node(1, "scratchpad", {"capacity": 4096, "bandwidth": memory_bandwidth}),
         Node(2, kind, {"lanes": 8, "bandwidth": 256}),
         Node(3, "io_out", {"bandwidth": 256})],
        [Edge(0, 1, 256), Edge(1, 2, 256), Edge(2, 3, 256)])


@pytest.mark.parametrize("kind", ["matmul", "elementwise", "reduction"])
def test_identity_scenario_exactly_matches_current_evaluator(kind):
    graph = small_graph()
    workload, budget = Workload(kind), ResourceBudget()
    before = graph.to_json()
    expected = evaluate(graph, workload, budget).to_dict()
    assert evaluate_sensitivity(graph, workload, budget) == expected
    assert graph.to_json() == before


def test_fixed_memory_penalty_changes_service_without_changing_candidate_or_mapping():
    graph = small_graph(memory_bandwidth=1)
    original = graph.to_json()
    baseline = evaluate(graph, Workload("elementwise"), ResourceBudget(offchip_bandwidth=256))
    snapshot = copy.deepcopy(baseline.to_dict())
    result = rescore_evaluation(graph, baseline, Assumptions(memory_access=1.25))
    assert result["latency"] > baseline.latency
    assert result["details"]["assignments"] == snapshot["details"]["assignments"]
    assert result["details"]["phases"]["input"]["edge_bytes"] == snapshot["details"]["phases"]["input"]["edge_bytes"]
    assert graph.to_json() == original
    assert baseline.to_dict() == snapshot


def test_shared_contention_affects_shared_resource_only():
    graph, _, workload, budget = wiring_demonstration()
    baseline = evaluate(graph, workload, budget)
    result = rescore_evaluation(graph, baseline, Assumptions(contention=1.25))
    before, after = baseline.details["phases"]["input"], result["details"]["phases"]["input"]
    assert after["resource_cycles"]["link:1->2"] == before["resource_cycles"]["link:1->2"] * 1.25
    assert after["resource_cycles"]["link:2->4"] == before["resource_cycles"]["link:2->4"]
    assert after["edge_bytes"] == before["edge_bytes"]
    assert after["edge_bytes"]["1->2"] == sum(a["input_bytes"] for a in baseline.details["assignments"])


@pytest.mark.parametrize("factor", [1., 1.05, 1.1, 1.25, 1.5])
def test_contention_never_grants_shared_link_capacity_above_nominal_bandwidth(factor):
    graph, _, workload, budget = wiring_demonstration()
    baseline = evaluate(graph, workload, budget)
    result = rescore_evaluation(graph, baseline, Assumptions(contention=factor))
    phase = result["details"]["phases"]["input"]
    nominal_bandwidth = next(e.bandwidth for e in graph.edges if (e.src, e.dst) == (1, 2))
    combined_bytes = phase["edge_bytes"]["1->2"]
    assert phase["resource_cycles"]["link:1->2"] >= combined_bytes / nominal_bandwidth
    assert combined_bytes / phase["service_cycles"] <= nominal_bandwidth


def test_contention_scenarios_are_one_sided_inefficiencies():
    scenarios = default_scenarios()
    assert [s.contention for s in scenarios if s.name.startswith("contention_")] == [1.05, 1.1, 1.25, 1.5]
    assert all(s.contention >= 1 for s in scenarios)
    assert all(s.contention == 1 for s in scenarios if s.name.startswith("combined_favorable_"))
    with pytest.raises(ValueError, match="at least 1"):
        Assumptions(contention=.9)


def test_bandwidth_and_compute_assumptions_change_distinct_terms():
    graph = small_graph()
    baseline = evaluate(graph, Workload("elementwise"), ResourceBudget())
    bandwidth = rescore_evaluation(graph, baseline, Assumptions(bandwidth=.9))
    compute = rescore_evaluation(graph, baseline, Assumptions(compute_throughput=.9))
    assert bandwidth["details"]["compute_cycles"] == baseline.details["compute_cycles"]
    assert compute["details"]["phases"] == baseline.details["phases"]
    assert compute["details"]["compute_cycles"] == pytest.approx(baseline.details["compute_cycles"] / .9)
    assert bandwidth["latency"] > baseline.latency
    assert compute["latency"] > baseline.latency


def test_energy_coefficients_do_not_change_latency():
    graph = small_graph()
    baseline = evaluate(graph, Workload("elementwise"), ResourceBudget())
    result = rescore_evaluation(graph, baseline, Assumptions(energy_memory=1.25))
    assert result["latency"] == baseline.latency
    expected = baseline.energy + baseline.details["energy_components"]["memory"] * .25
    assert result["energy"] == pytest.approx(expected)


def test_bad_paths_and_missing_workload_requirements_cannot_be_rescored_into_feasibility():
    unreachable = Architecture(
        [Node(0, "io_in"), Node(1, "router"), Node(2, "vector"), Node(3, "scratchpad"), Node(4, "io_out")],
        [Edge(0, 1), Edge(1, 2), Edge(2, 4), Edge(0, 3), Edge(3, 4)])
    assert not validate_graph(unreachable)
    wrong_compute = small_graph("reduction")
    no_memory = Architecture([Node(0, "io_in"), Node(1, "vector"), Node(2, "io_out")], [Edge(0, 1), Edge(1, 2)])
    for graph, workload in [(unreachable, Workload("elementwise")), (wrong_compute, Workload("matmul")),
                            (no_memory, Workload("elementwise"))]:
        baseline = evaluate(graph, workload)
        assert baseline.valid and not baseline.executable and not baseline.feasible
        changed = rescore_evaluation(graph, baseline, Assumptions(compute_throughput=1.25, bandwidth=1.25))
        assert changed == baseline.to_dict()


def test_duplicate_and_disconnected_resources_are_invalid_not_free_capacity():
    duplicate = small_graph()
    duplicate.edges.append(copy.deepcopy(duplicate.edges[0]))
    disconnected = small_graph()
    disconnected.nodes.append(Node(4, "matrix", {"lanes": 64}))
    for graph in (duplicate, disconnected):
        result = evaluate(graph, Workload("elementwise"))
        assert not result.valid and not result.executable
        assert result.latency is None


def test_useless_processing_has_cost_but_cannot_execute_unassigned_operations():
    graph = small_graph()
    baseline = evaluate(graph, Workload("elementwise"))
    other = copy.deepcopy(graph)
    other.nodes.append(Node(4, "matrix", {"lanes": 64, "precision": 8, "bandwidth": 256}))
    other.edges.extend([Edge(1, 4, 256), Edge(4, 3, 256)])
    result = evaluate(other, Workload("elementwise", precision=32))
    assert result.feasible and result.details["mapped_operations"] == 4096
    assert result.details["active_compute_nodes"] == baseline.details["active_compute_nodes"]
    assert 4 in result.details["unused_compute_nodes"]
    assert result.area > baseline.area and result.energy > baseline.energy
    assert result.latency == baseline.latency


def test_scenario_suite_and_rank_calculation():
    scenarios = default_scenarios()
    assert len(scenarios) == 35
    assert len({s.name for s in scenarios}) == 35
    assert scenarios[0].is_identity()
    assert _ranks({"a": 10, "b": 10, "c": 20}) == {"a": 1.5, "b": 1.5, "c": 3.0}
    assert _kendall({"a": 1, "b": 2, "c": 3}, {"a": 3, "b": 2, "c": 1}) == -1
    with pytest.raises(ValueError):
        Assumptions(bandwidth=0)


def test_sensitivity_resume_reuses_baseline_calls(tmp_path, monkeypatch):
    graph, _, workload, budget = wiring_demonstration()
    candidate = {"architecture": graph.to_dict(), "budget": budget.to_dict()}
    summaries = [{"method": method, "workload": workload.to_dict(), "best_candidate": candidate}
                 for method in ("random", "evolutionary", "monolith")]
    (tmp_path / "research_index.json").write_text(json.dumps({"runs": [
        {"seed": 11, "mode": "regenerated", "search_summaries": summaries}]}))
    scenarios = [Assumptions(), Assumptions(name="bandwidth_low", bandwidth=.9)]
    first = run_sensitivity(tmp_path, scenarios=scenarios)
    assert first["candidate_count"] == 3
    assert first["baseline_evaluator_calls"] == first["new_evaluator_calls_this_invocation"] == 1
    assert first["scenario_rescores"] == 6
    assert first["comparisons"][0]["complete_method_set"]
    assert first["latency_ranking_retention"] == 1
    def no_evaluations(*args, **kwargs):
        raise AssertionError("Resuming must not reevaluate a cached graph")
    monkeypatch.setattr("monolith.sensitivity.evaluate", no_evaluations)
    second = run_sensitivity(tmp_path, scenarios=scenarios)
    assert second["new_evaluator_calls_this_invocation"] == 0
    assert second["reused_baseline_evaluations_this_invocation"] == 3
    assert second["baseline_evaluator_calls"] == 1
    assert second["comparisons"] == first["comparisons"]
    assert (tmp_path / "sensitivity" / "evaluations.csv").exists()


def _diagnostic_index(tmp_path):
    graph, _, workload, budget = wiring_demonstration()
    candidate = {"architecture": graph.to_dict(), "budget": budget.to_dict()}
    (tmp_path / "research_index.json").write_text(json.dumps({"runs": [{
        "seed": 11, "mode": "regenerated", "search_summaries": [
            {"method": method, "workload": workload.to_dict(), "best_candidate": candidate}
            for method in ("random", "evolutionary", "monolith")]}]}))


def test_interrupted_diagnostic_is_charged_and_not_automatically_repeated(tmp_path, monkeypatch):
    import monolith.sensitivity as sensitivity
    _diagnostic_index(tmp_path)
    entered = []
    def interrupted(*args, **kwargs):
        entered.append(True)
        raise RuntimeError("Injected interruption after evaluator entry")
    monkeypatch.setattr(sensitivity, "evaluate", interrupted)
    with pytest.raises(RuntimeError, match="Injected interruption"):
        run_sensitivity(tmp_path, scenarios=[Assumptions()])
    ledger_path = tmp_path / "sensitivity" / "evaluation-ledger.json"
    ledger = json.loads(ledger_path.read_text())
    assert len(entered) == ledger["baseline_evaluator_calls"] == 1
    assert ledger["attempts"][0]["status"] == "reserved"
    result = run_sensitivity(tmp_path, scenarios=[Assumptions()])
    assert len(entered) == 1
    assert result["status"] == "partial"
    assert result["reserved_evaluation_slots"] == 1
    assert result["completed_baseline_evaluations"] == 0
    assert len(result["unknown_evaluation_reservations"]) == 1
    assert len(result["omitted_candidates"]) == 3
    assert result["new_evaluator_calls_this_invocation"] == 0
    # A forced repeat cannot silently erase an ambiguous prior diagnostic call.
    again = run_sensitivity(tmp_path, resume=False, scenarios=[Assumptions()])
    assert len(entered) == 1
    assert again["status"] == "partial" and again["additional_evaluator_calls"] == 1


def test_committed_cache_recovers_interruption_before_ledger_commit(tmp_path, monkeypatch):
    import monolith.sensitivity as sensitivity
    _diagnostic_index(tmp_path)
    real_write = sensitivity._write_json
    real_evaluate = sensitivity.evaluate
    entered = []
    def counted(*args, **kwargs):
        entered.append(True)
        return real_evaluate(*args, **kwargs)
    def interrupt_commit(path, value):
        if path.name == "evaluation-ledger.json" and value.get("attempts") and value["attempts"][-1]["status"] == "complete":
            raise RuntimeError("Injected failure after cache commit")
        return real_write(path, value)
    monkeypatch.setattr(sensitivity, "evaluate", counted)
    monkeypatch.setattr(sensitivity, "_write_json", interrupt_commit)
    with pytest.raises(RuntimeError, match="after cache commit"):
        run_sensitivity(tmp_path, scenarios=[Assumptions()])
    assert len(entered) == 1
    monkeypatch.setattr(sensitivity, "_write_json", real_write)
    result = run_sensitivity(tmp_path, scenarios=[Assumptions()])
    assert len(entered) == 1
    assert result["status"] == "complete"
    assert result["completed_baseline_evaluations"] == result["reserved_evaluation_slots"] == 1
    assert result["new_evaluator_calls_this_invocation"] == 0
    assert result["unknown_evaluation_reservations"] == []
    ledger = json.loads((tmp_path / "sensitivity" / "evaluation-ledger.json").read_text())
    assert ledger["attempts"][0]["recovered_from_committed_cache"]


def test_reservation_survives_failure_before_evaluator_entry(tmp_path, monkeypatch):
    import monolith.sensitivity as sensitivity
    _diagnostic_index(tmp_path)
    real_write = sensitivity._write_json
    def interrupted_reservation(path, value):
        real_write(path, value)
        if path.name == "evaluation-ledger.json" and value.get("attempts"):
            raise RuntimeError("Injected failure after reservation")
    def must_not_evaluate(*args, **kwargs):
        raise AssertionError("Unknown reserved slot cannot trigger another call")
    monkeypatch.setattr(sensitivity, "evaluate", must_not_evaluate)
    monkeypatch.setattr(sensitivity, "_write_json", interrupted_reservation)
    with pytest.raises(RuntimeError, match="after reservation"):
        run_sensitivity(tmp_path, scenarios=[Assumptions()])
    monkeypatch.setattr(sensitivity, "_write_json", real_write)
    result = run_sensitivity(tmp_path, scenarios=[Assumptions()])
    assert result["status"] == "partial"
    assert result["reserved_evaluation_slots"] == 1
    assert result["completed_baseline_evaluations"] == 0


def test_missing_committed_cache_does_not_silently_repeat_completed_call(tmp_path, monkeypatch):
    import monolith.sensitivity as sensitivity
    _diagnostic_index(tmp_path)
    first = run_sensitivity(tmp_path, scenarios=[Assumptions()])
    assert first["completed_baseline_evaluations"] == 1
    for path in (tmp_path / "sensitivity" / "cache").glob("*.json"):
        path.unlink()
    def must_not_evaluate(*args, **kwargs):
        raise AssertionError("Missing cache must not hide a repeated completed call")
    monkeypatch.setattr(sensitivity, "evaluate", must_not_evaluate)
    with pytest.raises(RuntimeError, match="refusing to repeat"):
        run_sensitivity(tmp_path, scenarios=[Assumptions()])
    ledger = json.loads((tmp_path / "sensitivity" / "evaluation-ledger.json").read_text())
    assert ledger["baseline_evaluator_calls"] == 1
