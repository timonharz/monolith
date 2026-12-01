import json
import random
from pathlib import Path

import pytest

from monolith.graph import Architecture, Edge, Node
from monolith.research_search import run_control_search
from monolith.workload import ResourceBudget, Workload


def tiny_graph(index=0):
    lanes = (1, 2, 4, 8, 16, 32, 64)[index % 7]
    bandwidth = (1, 2, 4, 8, 16, 32, 64, 128, 256)[(index // 7) % 9]
    return Architecture([Node(0, "io_in"), Node(1, "scratchpad"),
                         Node(2, "vector", {"lanes": lanes}), Node(3, "io_out")],
                        [Edge(0, 1, bandwidth), Edge(1, 2, bandwidth), Edge(2, 3, bandwidth)])


def candidates(summary):
    return [json.loads(line) for line in Path(summary["artifacts"]["evaluated_candidates"]).read_text().splitlines()]


def test_completed_search_resume_reuses_all_evaluations(tmp_path, monkeypatch):
    import monolith.research_search as search
    original = search.evaluate
    calls = []
    monkeypatch.setattr(search, "evaluate", lambda *args: (calls.append(1), original(*args))[1])
    first = run_control_search("random", Workload(kind="elementwise", size=64), ResourceBudget(),
                               6, tmp_path, seed=7, artifacts=False)
    assert len(calls) == 6
    second = run_control_search("random", Workload(kind="elementwise", size=64), ResourceBudget(),
                                6, tmp_path, seed=7, artifacts=False)
    assert len(calls) == 6
    assert first["counts"] == second["counts"]
    assert second["reused_evaluator_calls"] == 6
    assert second["new_evaluator_calls_this_invocation"] == 0
    with pytest.raises(ValueError, match="Incompatible search resume"):
        run_control_search("random", Workload(kind="elementwise", size=64), ResourceBudget(),
                           7, tmp_path, seed=7, artifacts=False)


def test_live_search_cannot_be_resumed_by_second_process(tmp_path):
    import fcntl
    directory = tmp_path / "search" / "random_elementwise"
    directory.mkdir(parents=True)
    with (directory / "search.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="already running"):
            run_control_search("random", Workload(kind="elementwise", size=64), ResourceBudget(),
                               1, tmp_path, artifacts=False)


def test_duplicate_invalid_and_rejected_budget_accounting(tmp_path, monkeypatch):
    import monolith.research_search as search
    counter = iter([0, 1, 1, 2, 2])

    def proposal(*args, **kwargs):
        index = next(counter)
        graph = tiny_graph(index)
        if index == 0:
            graph.edges = []
        return graph

    monkeypatch.setattr(search, "random_architecture", proposal)
    result = run_control_search("random", Workload(kind="elementwise", size=64),
                                ResourceBudget(max_area=.001), 3, tmp_path,
                                max_proposals=5, artifacts=False)
    counts = result["counts"]
    assert counts["raw_proposals"] == 5 and counts["invalid_proposals"] == 1
    assert counts["duplicate_proposals"] == 2 and counts["evaluator_calls"] == 2
    assert counts["feasible_designs"] == 0 and counts["repaired_proposals"] == 0
    assert result["evaluator_call_shortfall"] == 1


def test_interrupted_evolution_reconstructs_rng_population_and_exact_results(tmp_path, monkeypatch):
    import monolith.research_search as search
    original_random, original_mutate = search.random_architecture, search.mutate
    uninterrupted = run_control_search("evolutionary", Workload(kind="elementwise", size=64),
                                        ResourceBudget(), 12, tmp_path / "whole", seed=8, artifacts=False)
    calls = 0

    def interrupted(function):
        def invoke(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 7:
                raise KeyboardInterrupt("stop between durable evaluations")
            return function(*args, **kwargs)
        return invoke

    monkeypatch.setattr(search, "random_architecture", interrupted(original_random))
    monkeypatch.setattr(search, "mutate", interrupted(original_mutate))
    with pytest.raises(KeyboardInterrupt):
        run_control_search("evolutionary", Workload(kind="elementwise", size=64),
                           ResourceBudget(), 12, tmp_path / "resumed", seed=8, artifacts=False)
    monkeypatch.setattr(search, "random_architecture", original_random)
    monkeypatch.setattr(search, "mutate", original_mutate)
    resumed = run_control_search("evolutionary", Workload(kind="elementwise", size=64),
                                 ResourceBudget(), 12, tmp_path / "resumed", seed=8, artifacts=False)
    assert resumed["reused_evaluator_calls"] > 0
    assert resumed["counts"] == uninterrupted["counts"]
    assert candidates(resumed) == candidates(uninterrupted)


@pytest.fixture
def tiny_checkpoint(tmp_path):
    from monolith.data import generate_dataset
    from monolith.learning import train_model
    run = tmp_path / "training"
    generate_dataset(12, 22, run, max_nodes=6, smoke=True)
    train_model(run, epochs=1, device="cpu", seed=22, max_nodes=6, hidden=8, latent=4)
    return run, run / "checkpoints/latest.pt"


def test_real_trained_and_untrained_controls_disable_predictor(tiny_checkpoint, monkeypatch):
    import monolith.learning as learning
    from monolith.research_search import create_untrained_checkpoint
    run, trained = tiny_checkpoint
    untrained = run / "checkpoints/untrained.pt"
    create_untrained_checkpoint(trained, untrained, seed=19)
    original = learning.GraphVAE.predict
    monkeypatch.setattr(learning.GraphVAE, "predict", lambda *a, **k: pytest.fail("Unguided control called predictor"))
    for method, checkpoint in [("untrained", untrained), ("monolith_unguided", trained)]:
        result = run_control_search(method, Workload(kind="elementwise", size=128),
                                    ResourceBudget(max_nodes=6), 4, run, checkpoint=checkpoint,
                                    device="cpu", seed=3, artifacts=False)
        assert result["counts"]["evaluator_calls"] == 4
        assert result["counts"]["predictor_screened_out"] == 0
        assert all(record["prediction"] is None for record in candidates(result))
    monkeypatch.setattr(learning.GraphVAE, "predict", original)
    result = run_control_search("monolith", Workload(kind="elementwise", size=128),
                                ResourceBudget(max_nodes=6), 4, run, checkpoint=trained,
                                device="cpu", seed=3, artifacts=False)
    assert result["counts"]["evaluator_calls"] == 4
    assert result["counts"]["raw_proposals"] >= 16
    assert result["counts"]["predictor_screened_out"] > 0


def test_pending_model_pool_survives_interruption_without_resampling(tiny_checkpoint, monkeypatch):
    import monolith.research_search as search
    import monolith.learning as learning
    run, checkpoint = tiny_checkpoint
    original_eval = search.evaluate
    calls = 0
    sampler_calls = []

    def sample(*args, **kwargs):
        sampler_calls.append(1)
        return [{"architecture": tiny_graph(i), "prediction": {"latency": i, "energy": i, "area": 1}}
                for i in range(args[3])]

    def interrupted(*args):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt("inflight result unavailable")
        return original_eval(*args)

    monkeypatch.setattr(learning, "sample_candidates", sample)
    monkeypatch.setattr(search, "evaluate", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_control_search("monolith", Workload(kind="elementwise", size=128),
                           ResourceBudget(max_nodes=6), 4, run, checkpoint=checkpoint,
                           device="cpu", seed=3, artifacts=False)
    assert len(sampler_calls) == 1
    monkeypatch.setattr(search, "evaluate", original_eval)
    result = run_control_search("monolith", Workload(kind="elementwise", size=128),
                                ResourceBudget(max_nodes=6), 4, run, checkpoint=checkpoint,
                                device="cpu", seed=3, artifacts=False)
    assert len(sampler_calls) == 1
    assert result["counts"]["evaluator_calls"] == 4
    assert result["counts"]["unavailable_evaluator_results"] == 1
    assert result["new_evaluator_calls_this_invocation"] == 2
    rows = candidates(result)
    assert len(rows) == 4 and rows[1]["evaluation_status"] == "unavailable"
    assert [row["proposal"] for row in rows] == [1, 2, 3, 4]


def test_wrong_checkpoint_control_version_or_corpus_fails_before_evaluation(tiny_checkpoint, monkeypatch):
    import torch
    import monolith.research_search as search
    run, checkpoint = tiny_checkpoint
    monkeypatch.setattr(search, "evaluate", lambda *args: pytest.fail("Invalid control reached evaluator"))
    with pytest.raises(ValueError, match="explicitly initialized untrained"):
        run_control_search("untrained", Workload(), ResourceBudget(max_nodes=6), 1, run,
                           checkpoint=checkpoint, device="cpu", artifacts=False)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    saved["evaluator_version"] = "wrong-version"
    changed = run / "wrong.pt"
    torch.save(saved, changed)
    with pytest.raises(ValueError, match="evaluator version"):
        run_control_search("monolith", Workload(), ResourceBudget(max_nodes=6), 1, run,
                           checkpoint=changed, device="cpu", artifacts=False)
