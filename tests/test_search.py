import json
import sys
from types import SimpleNamespace

import pytest

from monolith.graph import Architecture, Edge, Node
from monolith.reporting import hypervolume, pareto_frontier, quality_curve
from monolith.search import run_benchmark, run_search, verify_training_reference
from monolith.workload import ResourceBudget, Workload


def record(latency, energy, area, feasible=True):
    return {"evaluation": {"feasible": feasible, "latency": latency, "energy": energy, "area": area}}


def tiny_graph():
    return Architecture([Node(0, "io_in"), Node(1, "scratchpad"), Node(2, "vector"), Node(3, "io_out")],
                        [Edge(0, 1), Edge(1, 2), Edge(2, 3)])


def test_pareto_filters_infeasible_and_dominated_points():
    a, b, c = record(2, 3, 4), record(3, 2, 4), record(3, 4, 5)
    assert pareto_frontier([a, b, c, a, record(1, 1, 1, False)]) == [a, b]


def test_exact_hypervolume_and_monotone_quality_curve():
    # Each box volume12, overlap8: union16.
    points = [(1, 2, 2), (2, 1, 2)]
    assert hypervolume(points, (4, 4, 4)) == 16
    assert hypervolume([(1, 1, 1), (2, 2, 2)], (3, 3, 3)) == 8
    curve = quality_curve([record(*p) for p in points] + [record(3, 3, 3)], (4, 4, 4), "latency")
    assert [c["normalized_hypervolume"] for c in curve] == sorted(c["normalized_hypervolume"] for c in curve)
    assert curve[-1]["best_feasible_objective"] == 1


def test_duplicate_proposals_do_not_consume_evaluator_budget_and_shortfall_is_reported(tmp_path, monkeypatch):
    import monolith.search as search
    monkeypatch.setattr(search, "random_architecture", lambda *args, **kwargs: tiny_graph())
    monkeypatch.setattr(search, "plot_search", lambda *args, **kwargs: None)
    monkeypatch.setattr(search, "save_architecture_artifacts", lambda *args, **kwargs: {})
    summary = run_search("random", Workload(kind="elementwise", size=64), ResourceBudget(), 3,
                         tmp_path, max_proposals=5)
    assert summary["counts"]["raw_proposals"] == 5
    assert summary["counts"]["evaluator_calls"] == 1
    assert summary["counts"]["duplicate_proposals"] == 4
    assert summary["evaluator_call_shortfall"] == 2
    assert summary["unique_feasible_topologies"] == 1
    records = [json.loads(line) for line in (tmp_path / "search/random_elementwise/candidates.jsonl").read_text().splitlines()]
    assert len(records) == 1


def test_rejected_resource_budget_still_consumes_call(tmp_path, monkeypatch):
    import monolith.search as search
    monkeypatch.setattr(search, "random_architecture", lambda *args, **kwargs: tiny_graph())
    monkeypatch.setattr(search, "plot_search", lambda *args, **kwargs: None)
    summary = run_search("random", Workload(kind="elementwise", size=64), ResourceBudget(max_area=.001),
                         1, tmp_path, max_proposals=3)
    assert summary["counts"]["evaluator_calls"] == 1
    assert summary["counts"]["feasible_designs"] == 0
    assert summary["best_feasible_objective"] is None
    assert summary["budget_exhausted"]


def test_model_failure_never_falls_back_to_random(tmp_path):
    with pytest.raises(FileNotFoundError, match="no random fallback"):
        run_search("monolith", Workload(), ResourceBudget(), 1, tmp_path)


def test_model_shortlist_uses_predictions_but_final_rank_uses_evaluator(tmp_path, monkeypatch):
    import monolith.search as search
    checkpoint = tmp_path / "checkpoints/latest.pt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"test placeholder, sampler is explicitly mocked")

    def sample(*args, **kwargs):
        proposals = []
        for index in range(args[3]):
            graph = tiny_graph()
            graph.nodes[2].attrs["lanes"] = (1, 2, 4, 8, 16, 32, 64)[index % 7]
            graph.edges[0].bandwidth = (1, 2, 4)[index // 7]
            proposals.append({"architecture": graph, "prediction": {"latency": index + 1, "energy": 1, "area": 1}})
        return proposals

    def fake_evaluate(graph, *args):
        value = {"valid": True, "executable": True, "feasible": True,
                 "latency": 100 - graph.nodes[2].attrs["lanes"], "energy": 1, "area": 1}
        return SimpleNamespace(to_dict=lambda: value)

    monkeypatch.setitem(sys.modules, "monolith.learning", SimpleNamespace(sample_candidates=sample, resolve_device=lambda device: "cpu"))
    monkeypatch.setattr(search, "verify_training_reference", lambda *args: {"verified": True})
    monkeypatch.setattr(search, "evaluate", fake_evaluate)
    monkeypatch.setattr(search, "plot_search", lambda *args, **kwargs: None)
    monkeypatch.setattr(search, "save_architecture_artifacts", lambda *args, **kwargs: {})
    summary = run_search("monolith", Workload(), ResourceBudget(), 2, tmp_path)
    assert summary["counts"]["raw_proposals"] == 16
    assert summary["counts"]["evaluator_calls"] == 2
    assert summary["counts"]["predictor_screened_out"] == 14
    assert summary["best_candidate"]["prediction"]["latency"] == 2
    assert summary["best_feasible_objective"] == 98


def test_benchmark_rejects_semantically_seen_workload_even_if_irrelevant_dims_differ(tmp_path):
    directory = tmp_path / "data"
    directory.mkdir()
    workload = Workload(kind="matmul", m=96, n=96, k=96, size=1)
    (directory / "dataset.jsonl").write_text(json.dumps({"architecture": tiny_graph().to_dict(),
                                                       "workload": workload.to_dict(), "split": "train"}) + "\n")
    with pytest.raises(ValueError, match="overlap training"):
        run_benchmark(tmp_path, budget=1)


def test_benchmark_rejects_larger_space_than_decoder_capacity(tmp_path, monkeypatch):
    import monolith.search as search
    checkpoint = tmp_path / "checkpoints/latest.pt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"placeholder; load_model explicitly mocked")
    monkeypatch.setitem(sys.modules, "monolith.learning", SimpleNamespace(
        load_model=lambda *args, **kwargs: (SimpleNamespace(config=SimpleNamespace(max_nodes=8)), {})))
    monkeypatch.setattr(search, "verify_training_reference", lambda *args: {"verified": True})
    with pytest.raises(ValueError, match="trained decoder"):
        run_benchmark(tmp_path, budget=1, resource_budget=ResourceBudget(max_nodes=24))


def test_benchmark_resume_reuses_calls_and_rejects_changed_request(tmp_path, monkeypatch):
    import monolith.search as search
    checkpoint = tmp_path / "checkpoints/latest.pt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"placeholder; model explicitly mocked")
    monkeypatch.setitem(sys.modules, "monolith.learning", SimpleNamespace(
        load_model=lambda *args, **kwargs: (SimpleNamespace(config=SimpleNamespace(max_nodes=24)), {})))
    monkeypatch.setattr(search, "plot_benchmark", lambda *args: None)
    monkeypatch.setattr(search, "verify_training_reference", lambda *args: {"verified": True})
    invoked = []

    def fake_search(method, workload, resource_budget, budget, run_dir, **kwargs):
        invoked.append(method)
        output = kwargs["output_dir"]
        output.mkdir(parents=True)
        candidate = {"architecture": tiny_graph().to_dict(), **record(10, 20, 30)}
        (output / "candidates.jsonl").write_text(json.dumps(candidate) + "\n")
        return {"method": method, "workload": workload.to_dict(), "resource_budget": resource_budget.to_dict(),
                "seed": kwargs["seed"], "objective": kwargs["objective"], "online_evaluator_budget": budget,
                "evaluator_version": search.EVALUATOR_VERSION, "max_proposals": 100,
                "counts": {"evaluator_calls": 1}, "best_feasible_objective": 10,
                "checkpoint_digest": search._checkpoint_digest(checkpoint),
                "training_reference_digest": search._training_digest([]),
                "artifacts": {"evaluated_candidates": str(output / "candidates.jsonl")}}

    monkeypatch.setattr(search, "run_search", fake_search)
    first = run_benchmark(tmp_path, budget=1, workloads=[Workload(m=96)])
    assert len(invoked) == 3 and first["new_evaluator_calls_this_invocation"] == 3
    second = run_benchmark(tmp_path, budget=1, workloads=[Workload(m=96)], resume=True)
    assert len(invoked) == 3
    assert second["reused_completed_evaluator_calls"] == 3
    assert second["new_evaluator_calls_this_invocation"] == 0
    with pytest.raises(ValueError, match="incompatible benchmark"):
        run_benchmark(tmp_path, budget=2, workloads=[Workload(m=96)], resume=True)


def test_training_reference_guard_matches_saved_digest_and_rejects_changed_corpus(tmp_path):
    import torch
    from monolith.learning import _record_digest
    records = [{"architecture": tiny_graph().to_dict(), "split": "train", "seed": 1}]
    checkpoint = tmp_path / "metadata.pt"
    torch.save({"training_digest": _record_digest(records)}, checkpoint)
    assert verify_training_reference(checkpoint, records)["verified"]
    assert verify_training_reference({"training_digest": _record_digest(records)}, records)["verified"]
    with pytest.raises(ValueError, match="training corpus"):
        verify_training_reference(checkpoint, [{**records[0], "seed": 2}])
    with pytest.raises(ValueError, match="training corpus"):
        verify_training_reference({}, records)


def test_mismatched_checkpoint_stops_search_before_evaluator(tmp_path, monkeypatch):
    import torch
    import monolith.search as search
    checkpoint = tmp_path / "checkpoints/latest.pt"
    checkpoint.parent.mkdir()
    torch.save({"training_digest": "different-corpus"}, checkpoint)
    monkeypatch.setattr(search, "evaluate", lambda *args: pytest.fail("Evaluator called before provenance validation"))
    with pytest.raises(ValueError, match="training corpus"):
        run_search("monolith", Workload(), ResourceBudget(), 1, tmp_path, device="cpu")


def test_closest_graph_does_not_overwrite_comparison_report(tmp_path, monkeypatch):
    import monolith.search as search
    monkeypatch.setattr(search, "random_architecture", lambda *args, **kwargs: tiny_graph())
    monkeypatch.setattr(search, "plot_search", lambda *args, **kwargs: None)

    def save(graph, directory, name):
        path = directory / f"{name}.json"
        search.write_json(path, graph.to_dict())
        return {"architecture_json": str(path)}

    monkeypatch.setattr(search, "save_architecture_artifacts", save)
    summary = run_search("random", Workload(kind="elementwise", size=64), ResourceBudget(), 1, tmp_path,
                         training_records=[{"architecture": tiny_graph().to_dict(), "split": "train"}])
    from pathlib import Path
    comparison = Path(summary["artifacts"]["top_candidates"][0]["closest_training_comparison"])
    assert "typed_edge_count_changes" in json.loads(comparison.read_text())
    graph_json = comparison.with_name("rank_1_closest_training.json")
    assert "nodes" in json.loads(graph_json.read_text())
