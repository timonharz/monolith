"""No EDA calls: explicit fixtures exercise accounting and durable orchestration."""
import copy
import json

import pytest

from monolith.architecture_search import (architecture_constraints, candidate_body, measured_metrics,
                                          pareto_architectures, run_architecture_benchmark,
                                          run_architecture_search)


def decisions(size=2, units=1):
    return {"chunk_sizes": [[size] for _ in range(size * size)],
            "unit_counts": {"mul": 0, "mac": units, "add": 0},
            "bank_counts": {"A": 1, "B": 1, "C": 1, "temp": 1},
            "read_ports": 2, "write_ports": 1, "hierarchy_groups": 1}


def propose(size, seed, method, checkpoint, constraints, device):
    return {"decisions": decisions(size), "decision_trace": [],
            "provenance": {"test_fixture_only": True, "authentic_source": False}}


def evaluation(area=10, cycles=8, period=2, closed=True, passed=True, synthesized=True, new=1):
    return {"status": "complete" if passed else "verification_failed", "functional_passed": passed,
            "synthesized": synthesized, "timing": {"measurement_status": "measured" if closed else "infeasible"},
            "metrics": {"cell_area_library_units": area, "latency_cycles": cycles,
                        "operating_period_ns": period, "estimated_execution_time_ns": cycles * period},
            "cost": {"synthesis_requests": 1, "new_synthesis_calls": new, "new_tool_invocations": new,
                     "recorded_tool_invocations": 1}}


def test_closed_measured_timing_and_observed_cycles_required_for_execution_rank():
    measured = measured_metrics(evaluation())
    assert measured["execution_ns"] == 16 and measured["timing_closed"]
    assert measured_metrics(evaluation(closed=False))["execution_ns"] is None
    inconsistent = evaluation()
    inconsistent["metrics"]["estimated_execution_time_ns"] = 1
    assert measured_metrics(inconsistent)["execution_ns"] is None
    assert measured_metrics(evaluation(passed=False))["area"] is None
    assert measured_metrics(evaluation(synthesized=False))["cycles"] is None
    assert measured_metrics(evaluation(cycles=0))["execution_ns"] is None
    assert measured_metrics(evaluation(cycles=0))["cycles"] is None
    resource_rejected = evaluation()
    resource_rejected.update(status="resource_rejected", mapped_resource_budget_passed=False)
    assert measured_metrics(resource_rejected)["area"] is None
    records = [{"measured": measured_metrics(evaluation(cycles=1, closed=False))},
               {"measured": measured}]
    assert pareto_architectures(records) == [records[1]]
    assert pareto_architectures(records, ("area", "cycles")) == [records[0]]


def test_exact_raw_budget_and_duplicate_accounting_without_hidden_retries(tmp_path):
    calls = []
    def backend(graph, *args, **kwargs):
        calls.append(graph)
        return evaluation()
    result = run_architecture_search(tmp_path, method="random", matrix_size=2, proposal_budget=5,
                                     synthesis_budget=2, proposer=propose, evaluate_fn=backend)
    assert result["counts"]["raw_proposals"] == 5
    assert result["counts"]["duplicate_proposals"] == 4
    assert result["counts"]["evaluation_requests"] == 1
    assert len(calls) == 1 and result["unused_evaluation_slots"] == 1
    assert result["unique_verified_active_graphs"] == 1


def test_invalid_proposals_are_charged_and_never_replaced(tmp_path):
    def invalid(*args):
        plan = decisions()
        plan["unit_counts"]["mac"] = 0
        return {"decisions": plan}
    result = run_architecture_search(tmp_path, method="random", matrix_size=2, proposal_budget=3,
        proposer=invalid, evaluate_fn=lambda *args, **kwargs: pytest.fail("invalid candidate reached backend"))
    assert result["counts"]["raw_proposals"] == result["counts"]["invalid_proposals"] == 3
    assert result["counts"]["evaluation_requests"] == 0
    assert result["best_objective"] is None


def test_request_cap_includes_cache_hits_and_continues_raw_proposals(tmp_path):
    counter = 0
    def distinct(*args):
        nonlocal counter
        counter += 1
        return {"decisions": decisions(units=counter)}
    result = run_architecture_search(tmp_path, method="random", matrix_size=2, proposal_budget=3,
        synthesis_budget=1, proposer=distinct, evaluate_fn=lambda *args, **kwargs: evaluation(new=0))
    assert result["counts"]["raw_proposals"] == 3
    assert result["counts"]["evaluation_requests"] == 1
    assert result["counts"]["budget_screened_proposals"] == 2
    assert result["cost"]["new_synthesis_calls"] == 0


def test_resume_completed_proposals_avoids_sampler_and_backend_calls(tmp_path):
    options = dict(method="random", matrix_size=2, proposal_budget=2, proposer=propose,
                   evaluate_fn=lambda *args, **kwargs: evaluation())
    first = run_architecture_search(tmp_path, **options)
    options["proposer"] = lambda *args: pytest.fail("completed proposal regenerated")
    options["evaluate_fn"] = lambda *args, **kwargs: pytest.fail("completed candidate re-evaluated")
    second = run_architecture_search(tmp_path, **options)
    assert second["counts"] == first["counts"]
    with pytest.raises(ValueError, match="configuration changed"):
        run_architecture_search(tmp_path, **{**options, "proposal_budget": 3})


def test_interrupted_evaluation_preserves_candidate_and_reserved_budget(tmp_path):
    called = []
    def interrupted(graph, *args, **kwargs):
        called.append(copy.deepcopy(candidate_body(graph)))
        raise RuntimeError("injected interruption; no physical tools invoked")
    options = dict(method="random", matrix_size=2, proposal_budget=1, proposer=propose)
    with pytest.raises(RuntimeError, match="injected interruption"):
        run_architecture_search(tmp_path, evaluate_fn=interrupted, **options)
    record_path = next(tmp_path.rglob("proposals/00000.json"))
    before = json.loads(record_path.read_text())
    assert before["phase"] == "requested" and before["evaluation_requested"]
    def resumed(graph, *args, **kwargs):
        assert candidate_body(graph) == called[0]
        assert kwargs["resume"] is True
        return evaluation(new=0)
    result = run_architecture_search(tmp_path, evaluate_fn=resumed,
        **{**options, "proposer": lambda *args: pytest.fail("reserved proposal regenerated")})
    assert result["counts"]["evaluation_requests"] == 1
    assert result["counts"]["resumed_reserved_requests"] == 1
    assert result["cost_accounting"]["new_calls_after_interruption_may_be_lower_bound"]
    events = [json.loads(line)["event"] for line in next(tmp_path.rglob("ledger.jsonl")).read_text().splitlines()]
    assert events.index("proposal_planned") < events.index("evaluation_requested") < events.index("evaluation_completed")


def test_paired_campaign_uses_same_resource_limits_and_stimuli_across_methods(tmp_path):
    seeds = []
    cache = set()
    def backend(graph, directory, **kwargs):
        seeds.append(kwargs["seed"])
        key = json.dumps(candidate_body(graph), sort_keys=True)
        new = int(key not in cache)
        cache.add(key)
        return evaluation(new=new)
    result = run_architecture_benchmark(tmp_path, matrix_sizes=(2,), seeds=(11, 23), methods=("random", "empirical"),
                                       proposal_budget=2, synthesis_budget=1, proposer=propose, evaluate_fn=backend)
    assert seeds == [11, 11, 23, 23]
    assert result["total_raw_proposals"] == 8 and result["total_evaluation_requests"] == 4
    assert result["total_cost"]["new_synthesis_calls"] == 1
    assert all(run["config"]["constraints"] == architecture_constraints(2) for run in result["runs"])
    assert all(not run["best_candidate"]["authentic_training_record"] for run in result["runs"])


def test_modified_proposal_graph_cannot_be_resumed(tmp_path):
    options = dict(method="random", matrix_size=2, proposal_budget=1, proposer=propose,
                   evaluate_fn=lambda *args, **kwargs: evaluation())
    run_architecture_search(tmp_path, **options)
    path = next(tmp_path.rglob("proposals/00000.json"))
    record = json.loads(path.read_text())
    record["architecture"]["program"][0]["cycle"] += 1
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="architecture changed"):
        run_architecture_search(tmp_path, **options)


def test_campaign_lock_prevents_concurrent_evaluator_requests(tmp_path):
    from monolith.architecture_search import _lock
    directory = tmp_path / "locked-search"
    with _lock(directory):
        with pytest.raises(RuntimeError, match="already holds"):
            run_architecture_search(tmp_path, method="random", matrix_size=2, proposal_budget=1,
                output_dir=directory, proposer=propose,
                evaluate_fn=lambda *args, **kwargs: pytest.fail("locked campaign evaluated"))


def test_duplicate_paired_seeds_cannot_inflate_benchmark_totals(tmp_path):
    with pytest.raises(ValueError, match="distinct nonnegative"):
        run_architecture_benchmark(tmp_path, matrix_sizes=(2,), seeds=(11, 11), methods=("random",),
            proposer=propose, evaluate_fn=lambda *args, **kwargs: pytest.fail("invalid campaign evaluated"))


def test_evolutionary_forced_noops_are_charged_without_retries(tmp_path):
    result = run_architecture_search(tmp_path, method="evolutionary", matrix_size=2,
        proposal_budget=8, proposer=propose, evaluate_fn=lambda *args, **kwargs: evaluation())
    assert result["counts"]["raw_proposals"] == 8
    assert result["counts"]["evaluation_requests"] == 1
    assert result["counts"]["duplicate_proposals"] == 7
    assert result["counts"]["noop_proposals"] > 0
