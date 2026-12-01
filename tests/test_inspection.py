import copy
import json
from pathlib import Path

import pytest

from monolith.evaluator import EVALUATOR_VERSION, evaluate, wiring_demonstration
from monolith.graph import Architecture, Edge, Node, canonical_order, isomorphic
from monolith.inspection import (DiagnosticCache, architecture_ablations,
                                 explain_dataflow, inspect_best, routed_active_graph)
from monolith.reporting import write_json
from monolith.workload import ResourceBudget, Workload


def _simple():
    return Architecture([Node(0, "io_in", {"bandwidth": 256}),
                         Node(1, "scratchpad", {"bandwidth": 256, "capacity": 4096}),
                         Node(2, "vector", {"bandwidth": 256, "lanes": 8}),
                         Node(3, "io_out", {"bandwidth": 256})],
                        [Edge(0, 1, 256), Edge(1, 2, 256), Edge(2, 3, 256)])


def test_ablations_are_real_interventions_without_repair():
    graph = _simple()
    original = graph.to_json()
    evaluation = evaluate(graph, Workload("elementwise"), ResourceBudget()).to_dict()
    variants = {r["name"]: r for r in architecture_ablations(graph, evaluation)}
    assert graph.to_json() == original
    assert len(variants["remove_critical_connection"]["architecture"].edges) == len(graph.edges) - 1
    broken = evaluate(variants["remove_critical_connection"]["architecture"], Workload("elementwise"))
    assert not broken.feasible
    assert not variants["remove_critical_connection"]["architecture"].metadata["repair"]
    smaller = variants["reduce_local_memory"]["architecture"]
    assert next(n.attrs["capacity"] for n in smaller.nodes if n.kind == "scratchpad") < 4096
    reduced = evaluate(variants["reduce_compute_lanes"]["architecture"], Workload("elementwise"))
    assert reduced.latency > evaluation["latency"]
    assert isomorphic(graph, smaller) and not isomorphic(graph, smaller, attributed=True)


def test_inventory_preserving_storage_move_and_branch_reorganization():
    shared, _, workload, budget = wiring_demonstration()
    result = evaluate(shared, workload, budget).to_dict()
    variants = {r["name"]: r for r in architecture_ablations(shared, result)}
    assert "relocate_memory" in variants
    moved = variants["relocate_memory"]["architecture"]
    assert sorted((n.kind, tuple(sorted(n.attrs.items()))) for n in moved.nodes) == sorted((n.kind, tuple(sorted(n.attrs.items()))) for n in shared.nodes)
    assert [(e.src, e.dst) for e in moved.edges] == [(e.src, e.dst) for e in shared.edges]
    assert not isomorphic(shared, moved)


def test_diagnostic_cache_deduplicates_renumbered_graph_and_tracks_calls(tmp_path, monkeypatch):
    graph = _simple()
    calls = []
    real_evaluate = evaluate
    import monolith.inspection as module
    monkeypatch.setattr(module, "evaluate", lambda *args: calls.append(1) or real_evaluate(*args))
    cache = DiagnosticCache(tmp_path)
    first = cache.evaluate(graph, Workload("elementwise"), ResourceBudget())
    ids = {0: 30, 1: 7, 2: -12, 3: 15}
    permuted = Architecture([Node(ids[n.id], n.kind, dict(n.attrs)) for n in reversed(graph.nodes)],
                            [Edge(ids[e.src], ids[e.dst], e.bandwidth, e.kind) for e in reversed(graph.edges)],
                            {"irrelevant_metadata": True})
    assert cache.evaluate(permuted, Workload("elementwise"), ResourceBudget()) == first
    assert len(calls) == 1 and cache.cost()["diagnostic_evaluator_calls"] == 1
    again = DiagnosticCache(tmp_path)
    again.evaluate(graph, Workload("elementwise"), ResourceBudget())
    assert again.new_calls == 0
    forced = DiagnosticCache(tmp_path, resume=False)
    forced.evaluate(graph, Workload("elementwise"), ResourceBudget())
    assert forced.cost()["diagnostic_evaluator_calls"] == 2


def test_diagnostic_reservation_blocks_unknown_result_replay(tmp_path, monkeypatch):
    import monolith.inspection as module
    real_atomic = module._atomic_json
    calls = []
    real_evaluate = evaluate
    monkeypatch.setattr(module, "evaluate", lambda *args: calls.append(1) or real_evaluate(*args))
    monkeypatch.setattr(module, "_atomic_json", lambda *args: (_ for _ in ()).throw(OSError("simulated crash before result commit")))
    cache = DiagnosticCache(tmp_path)
    with pytest.raises(OSError, match="simulated crash"):
        cache.evaluate(_simple(), Workload("elementwise"), ResourceBudget())
    assert len(calls) == 1
    costs = cache.cost()
    assert costs["diagnostic_evaluator_calls"] == 0
    assert costs["unconfirmed_or_lost_evaluator_slots"] == 1
    assert costs["diagnostic_cost_upper_bound_including_unconfirmed_slots"] == 1
    monkeypatch.setattr(module, "_atomic_json", real_atomic)
    with pytest.raises(RuntimeError, match="refusing automatic re-evaluation"):
        DiagnosticCache(tmp_path).evaluate(_simple(), Workload("elementwise"), ResourceBudget())
    assert len(calls) == 1


def test_completed_result_with_leftover_reservation_is_reused(tmp_path, monkeypatch):
    import monolith.inspection as module
    real_unlink = Path.unlink
    def interrupted_cleanup(path, *args, **kwargs):
        if path.parent.name == "reservations":
            raise OSError("simulated interruption after result commit")
        return real_unlink(path, *args, **kwargs)
    monkeypatch.setattr(Path, "unlink", interrupted_cleanup)
    cache = DiagnosticCache(tmp_path)
    with pytest.raises(OSError, match="after result commit"):
        cache.evaluate(_simple(), Workload("elementwise"), ResourceBudget())
    assert cache.cost()["diagnostic_evaluator_calls"] == 1
    assert cache.cost()["unconfirmed_or_lost_evaluator_slots"] == 0
    monkeypatch.setattr(Path, "unlink", real_unlink)
    monkeypatch.setattr(module, "evaluate", lambda *args: pytest.fail("replayed committed evaluation"))
    result = DiagnosticCache(tmp_path).evaluate(_simple(), Workload("elementwise"), ResourceBudget())
    assert result["feasible"]
    assert not list((tmp_path / "reservations").glob("*.json"))


def test_routed_active_novelty_ignores_unused_processing_branch():
    known = _simple()
    candidate = copy.deepcopy(known)
    candidate.nodes.append(Node(4, "reduction"))
    candidate.edges.extend([Edge(1, 4, 16), Edge(4, 3, 16)])
    workload = Workload("elementwise")
    original_result, candidate_result = evaluate(known, workload).to_dict(), evaluate(candidate, workload).to_dict()
    assert candidate_result["feasible"] and candidate_result["details"]["unused_compute_nodes"] == [4]
    assert not isomorphic(known, candidate)
    original_active = routed_active_graph(known, original_result)
    candidate_active = routed_active_graph(candidate, candidate_result)
    assert isomorphic(original_active, candidate_active)
    variants = {v["name"]: v for v in architecture_ablations(candidate, candidate_result)}
    assert "remove_unused_compute" in variants
    assert evaluate(variants["remove_unused_compute"]["architecture"], workload).feasible


def test_dataflow_explanation_uses_saved_paths_and_aggregated_loads():
    shared, _, workload, budget = wiring_demonstration()
    result = evaluate(shared, workload, budget).to_dict()
    narrative = explain_dataflow(shared, result)
    assert len(narrative["flows"]) == 2
    assert sum(f["input_bytes"] for f in narrative["flows"]) == 32768
    assert narrative["bottlenecks"][0]["edge_bytes"]["1->2"] == 32768
    assert "input/link:1->2" in narrative["summary"]


def _experiment(tmp_path):
    run = tmp_path / "seeds" / "seed_11"
    (run / "data").mkdir(parents=True)
    graph = canonical_order(_simple())
    weaker = copy.deepcopy(graph)
    next(n for n in weaker.nodes if n.kind == "vector").attrs["lanes"] = 4
    w, b = Workload("elementwise", size=6144), ResourceBudget()
    training = [{"split": "train", "architecture": weaker.to_dict(), "workload": w.to_dict(),
                 "evaluation": evaluate(weaker, w, b).to_dict()}]
    (run / "data" / "dataset.jsonl").write_text("\n".join(map(json.dumps, training)) + "\n")
    summaries = []
    for method, candidate in [("random", weaker), ("evolutionary", weaker), ("monolith", graph)]:
        evaluation = evaluate(candidate, w, b).to_dict()
        record = {"architecture": candidate.to_dict(), "evaluation": evaluation, "budget": b.to_dict(),
                  "workload": w.to_dict(), "novelty": {"new_topology": False, "new_parameter_configuration": method == "monolith"},
                  "evaluator_call": 1, "evaluator_version": EVALUATOR_VERSION}
        path = run / "search" / method / "candidates.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(record) + "\n")
        summaries.append({"method": method, "workload": w.to_dict(), "resource_budget": b.to_dict(),
                          "best_candidate": record, "artifacts": {"evaluated_candidates": str(path)}})
    index = {"runs": [{"seed": 11, "mode": "regenerated", "run_dir": str(run), "search_summaries": summaries}]}
    write_json(tmp_path / "research_index.json", index)


def test_inspection_end_to_end_reuses_all_diagnostic_evaluations(tmp_path):
    _experiment(tmp_path)
    first = inspect_best(tmp_path)
    assert first["case_count"] == 1 and first["scatter_records"] == 1
    case = first["cases"][0]
    assert case["baseline"]["scope"].endswith("SAME seed and workload")
    assert case["nearest_training"][0]["comparison"]["structural_edit_distance"] == 0
    assert case["nearest_training"][0]["comparison"]["attribute_edit_distance"] > 0
    assert case["nearest_training"][0]["evaluation"]["feasible"]
    assert case["routed_active_novelty"]["reference_records"] == 1
    assert case["routed_active_novelty"]["routed_active_new_topology"] is False
    assert case["nearest_training"][0]["routed_active_comparison"]["exact_topology_match"]
    assert case["promising_discovery"]["established_promising_discovery"] is None
    assert Path(first["artifacts"]["novelty_plot"]).exists()
    assert any(not r["evaluation"]["feasible"] for r in case["ablations"])
    assert first["cost"]["new_evaluator_calls_this_invocation"] > 0
    again = inspect_best(tmp_path)
    assert again["cost"]["new_evaluator_calls_this_invocation"] == 0
    assert again["cost"]["diagnostic_evaluator_calls"] == first["cost"]["diagnostic_evaluator_calls"]
    assert again["cases"][0]["evaluation"] == case["evaluation"]


def test_global_conventional_comparison_retains_paired_baseline_without_new_calls(tmp_path, monkeypatch):
    _experiment(tmp_path)
    before = inspect_best(tmp_path)
    path = tmp_path / "research_index.json"
    index = json.loads(path.read_text())
    faster = _simple()
    next(n for n in faster.nodes if n.kind == "vector").attrs["lanes"] = 32
    w, b = Workload("elementwise", size=6144), ResourceBudget()
    record = {"architecture": faster.to_dict(), "evaluation": evaluate(faster, w, b).to_dict(),
              "workload": w.to_dict(), "budget": b.to_dict(), "evaluator_version": EVALUATOR_VERSION}
    summary = {"method": "random", "workload": w.to_dict(), "resource_budget": b.to_dict(), "best_candidate": record}
    index["runs"].append({"seed": 23, "mode": "regenerated", "run_dir": index["runs"][0]["run_dir"], "search_summaries": [summary]})
    write_json(path, index)
    import monolith.inspection as module
    monkeypatch.setattr(module, "evaluate", lambda *args: pytest.fail("global comparison should reuse saved evaluation"))
    result = inspect_best(tmp_path)
    case = result["cases"][0]
    assert case["global_baseline"]["seed"] == 23
    assert case["baseline"]["evaluation"] == before["cases"][0]["baseline"]["evaluation"]
    assert case["global_baseline"]["evaluation_reused"]
    assert case["promising_discovery"]["beats_or_matches_paired_conventional"]
    assert not case["promising_discovery"]["beats_or_matches_global_conventional"]
    assert result["cost"]["new_evaluator_calls_this_invocation"] == 0
    assert Path(case["artifacts"]["global_baseline"]["architecture_json"]).exists()


def test_inspection_refuses_winner_selected_by_stale_evaluator(tmp_path):
    _experiment(tmp_path)
    path = tmp_path / "research_index.json"
    index = json.loads(path.read_text())
    index["runs"][0]["search_summaries"][-1]["best_candidate"]["evaluator_version"] = "obsolete-evaluator"
    write_json(path, index)
    with pytest.raises(ValueError, match="Re-run the affected comparisons"):
        inspect_best(tmp_path)
