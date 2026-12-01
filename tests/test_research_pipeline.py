import json

import pytest

from monolith.research import DEFAULT_SEEDS, derive_seed, seed_map, validate_v0


def test_named_seed_streams_are_stable_and_distinct():
    streams = []
    for master in DEFAULT_SEEDS:
        mapping = seed_map(master)
        assert mapping == seed_map(master)
        streams.extend(mapping.values())
        for workload in range(6):
            for method in ("random", "evolutionary", "untrained", "monolith_unguided", "monolith"):
                streams.append(derive_seed(master, f"regenerated/search/core/{workload}/{method}"))
    assert len(streams) == len(set(streams))


def test_complete_pipeline_resume_never_retrains_or_reevaluates(tmp_path, monkeypatch):
    import monolith.research as research
    import monolith.research_search as search
    kwargs = dict(run_dir=tmp_path, seeds=[11], epochs=1, count=16, budget=2,
                  device="cpu", extended=False, family=None, total_cost=False, diagnostics=False)
    first = validate_v0(**kwargs)
    before = json.loads((tmp_path / "research_index.json").read_text())
    assert first["status"] == "complete"
    assert len(before["runs"][0]["search_summaries"]) == 15
    def forbidden(*args, **kwargs):
        raise AssertionError("completed expensive stage repeated")
    monkeypatch.setattr(research, "generate_dataset", forbidden)
    monkeypatch.setattr(research, "train_model", forbidden)
    monkeypatch.setattr(search, "evaluate", forbidden)
    second = validate_v0(**kwargs)
    assert second["status"] == "complete"
    after = json.loads((tmp_path / "research_index.json").read_text())
    assert len(after["runs"]) == 1
    assert len(after["runs"][0]["search_summaries"]) == 15
    assert (tmp_path / "report.html").exists()
    with pytest.raises(ValueError, match="configuration changed"):
        validate_v0(**(kwargs | {"budget": 3}))


def test_v0_directory_is_protected():
    with pytest.raises(ValueError, match="separate directory"):
        validate_v0(run_dir="runs/monolith-v0", seeds=[11], epochs=1, count=10, budget=1)


def test_root_lock_blocks_concurrent_training(tmp_path):
    import fcntl
    with (tmp_path / ".validation.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="Another validation process"):
            validate_v0(tmp_path, seeds=[11], epochs=1, count=10, budget=1)


def test_interrupted_dataset_is_not_silently_repeated(tmp_path, monkeypatch):
    import monolith.research as research
    from monolith.workload import ResourceBudget
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt()
    monkeypatch.setattr(research, "generate_dataset", interrupted)
    with pytest.raises(KeyboardInterrupt):
        research._dataset_stage(tmp_path, 10, seed_map(11), ResourceBudget())
    reservation = json.loads((tmp_path / "data-generation-reservation.json").read_text())
    assert reservation["evaluator_calls"] is None
    with pytest.raises(RuntimeError, match="cost is unknown"):
        research._dataset_stage(tmp_path, 10, seed_map(11), ResourceBudget())


def test_fixed_corpus_copy_has_no_extra_evaluations(tmp_path, monkeypatch):
    import monolith.research as research
    from monolith.workload import ResourceBudget
    source, target = tmp_path / "source", tmp_path / "target"
    a = research._dataset_stage(source, 12, seed_map(11), ResourceBudget())
    def forbidden(*args, **kwargs):
        raise AssertionError("fixed corpus copy called generator")
    monkeypatch.setattr(research, "generate_dataset", forbidden)
    b = research._dataset_stage(target, 12, seed_map(11), ResourceBudget(), fixed_source=source)
    assert b["new_evaluator_calls"] == 0
    assert b["evaluator_calls"] == a["evaluator_calls"]
    assert (source / "data/dataset.jsonl").read_bytes() == (target / "data/dataset.jsonl").read_bytes()


def test_training_resume_reports_cumulative_updates(tmp_path):
    import math
    import monolith.research as research
    from monolith.workload import ResourceBudget
    streams = seed_map(11)
    research._dataset_stage(tmp_path, 12, streams, ResourceBudget())
    first = research._training_stage(tmp_path, 1, streams, "cpu")
    resumed = research._training_stage(tmp_path, 2, streams, "cpu")
    steps = math.ceil(first["split_counts"]["train"] / 32)
    assert first["total_gradient_updates"] == steps
    assert resumed["gradient_updates"] == steps
    assert resumed["total_gradient_updates"] == 2 * steps
    assert resumed["training_total_seconds"] > first["training_total_seconds"]
