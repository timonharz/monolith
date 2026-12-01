"""Behavioral controls: fresh neural weights, disabled guidance and independent seeds."""
import copy
import json
from pathlib import Path
import random

import numpy as np
import pytest
import torch

from monolith.graph import ATTR_VALUES, NODE_TYPES, SCHEMA_VERSION, Architecture, Edge, Node, validate_graph
from monolith.evaluator import EVALUATOR_VERSION
from monolith.learning import CHECKPOINT_VERSION, load_model, parameter_count, sample_candidates, train_model
from monolith.model import GraphVAE, ModelConfig
from monolith.research_controls import create_untrained_checkpoint
from monolith.tensors import Normalizer, condition_features
from monolith.workload import ResourceBudget, Workload


def source_checkpoint(path):
    """A small valid neural checkpoint after one real synthetic optimizer step."""
    torch.manual_seed(17)
    model = GraphVAE(ModelConfig(max_nodes=8, hidden=16, latent=8), NODE_TYPES, ATTR_VALUES)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
    sum(parameter.square().mean() for parameter in model.parameters()).backward()
    optimizer.step()
    condition = Normalizer.fit(np.array([condition_features(Workload(), ResourceBudget(max_nodes=8), "latency")]))
    target = Normalizer.fit(np.array([[100., 200., 30.]]), log=True)
    saved = {"checkpoint_version": CHECKPOINT_VERSION, "model_identifier": "monolith-v0",
             "model_config": model.config.to_dict(), "state_dict": model.state_dict(),
             "vocabularies": {"node_types": list(NODE_TYPES), "attributes": {k: list(v) for k, v in ATTR_VALUES.items()}},
             "schema": {"version": SCHEMA_VERSION}, "epoch": 1,
             "normalizers": {"condition": condition.to_dict(), "target": target.to_dict()},
             "parameter_count": parameter_count(model), "training_digest": "fixture-training-corpus",
             "optimizer_state": optimizer.state_dict(), "history": [{"epoch": 1}]}
    torch.save(saved, path)
    return saved


def test_untrained_control_has_fresh_weights_same_architecture_and_preserves_rng(tmp_path):
    source = tmp_path / "trained.pt"
    original = source_checkpoint(source)
    source_bytes = source.read_bytes()
    random.seed(31); np.random.seed(31); torch.manual_seed(31)
    states = random.getstate(), np.random.get_state(), torch.get_rng_state()
    expected = random.random(), np.random.random(), torch.rand(3)
    random.setstate(states[0]); np.random.set_state(states[1]); torch.set_rng_state(states[2])
    result = create_untrained_checkpoint(source, tmp_path / "control.pt", seed=99)
    actual = random.random(), np.random.random(), torch.rand(3)
    assert actual[:2] == expected[:2] and torch.equal(actual[2], expected[2])
    model, saved = load_model(result["checkpoint"], "cpu")
    assert source.read_bytes() == source_bytes
    assert saved["model_config"] == original["model_config"]
    assert saved["normalizers"] == original["normalizers"]
    assert saved["training_digest"] == original["training_digest"]
    assert saved["epoch"] == saved["gradient_updates"] == 0
    assert saved["elapsed_training_seconds"] == 0
    assert saved["optimizer_state"] is None and saved["history"] == []
    assert parameter_count(model) == original["parameter_count"]
    assert any(not torch.equal(saved["state_dict"][k], original["state_dict"][k]) for k in saved["state_dict"])
    second = create_untrained_checkpoint(source, tmp_path / "same_seed.pt", seed=99)
    _, other = load_model(second["checkpoint"], "cpu")
    assert all(torch.equal(value, other["state_dict"][key]) for key, value in saved["state_dict"].items())


def test_untrained_control_reconstructs_exact_paired_initial_weights(tmp_path):
    source = tmp_path / "trained.pt"
    source_checkpoint(source)
    torch.manual_seed(99)
    initial = GraphVAE(ModelConfig(max_nodes=8, hidden=16, latent=8), NODE_TYPES, ATTR_VALUES)
    expected = {key: value.clone() for key, value in initial.state_dict().items()}
    result = create_untrained_checkpoint(source, tmp_path / "control.pt", seed=99)
    _, saved = load_model(result["checkpoint"], "cpu")
    assert all(torch.equal(value, saved["state_dict"][key]) for key, value in expected.items())


def test_untrained_resume_reuses_artifact_and_rejects_changed_request(tmp_path):
    source = tmp_path / "trained.pt"
    source_checkpoint(source)
    path = tmp_path / "control.pt"
    create_untrained_checkpoint(source, path, seed=7)
    before = path.read_bytes()
    assert create_untrained_checkpoint(source, path, seed=7)["reused"]
    assert path.read_bytes() == before
    with pytest.raises(ValueError, match="does not match"):
        create_untrained_checkpoint(source, path, seed=8)
    with pytest.raises(ValueError, match="differ"):
        create_untrained_checkpoint(source, source, seed=7)
    source_saved = torch.load(source, weights_only=False)
    source_saved["epoch"] = 2
    torch.save(source_saved, source)
    with pytest.raises(ValueError, match="does not match"):
        create_untrained_checkpoint(source, path, seed=7)


def test_unguided_sampling_never_calls_predictor_or_graph_tensorizer(tmp_path, monkeypatch):
    import monolith.learning as learning
    source = tmp_path / "trained.pt"
    source_checkpoint(source)
    guided = sample_candidates(source, Workload(), ResourceBudget(max_nodes=8), 7, device="cpu", seed=15)
    monkeypatch.setattr(GraphVAE, "predict", lambda *a, **kw: pytest.fail("predictor used by unguided control"))
    monkeypatch.setattr(learning, "tensorize_graphs", lambda *a, **kw: pytest.fail("candidate encoded for disabled guidance"))
    unguided = sample_candidates(source, Workload(), ResourceBudget(max_nodes=8), 7,
                                device="cpu", seed=15, predict=False)
    assert all(row["prediction"] is None for row in unguided)
    assert [row["architecture"].to_dict() for row in guided] == [row["architecture"].to_dict() for row in unguided]
    assert all(not validate_graph(row["architecture"], max_nodes=8) for row in unguided)


def _training_records(path):
    records = []
    for index in range(8):
        split = "train" if index < 6 else "validation" if index == 6 else "test"
        kind = "matrix" if split == "train" else "vector" if split == "validation" else "scalar"
        graph = Architecture([Node(0, "io_in"), Node(1, "scratchpad"),
                              Node(2, kind, {"lanes": (1, 2, 4)[index % 3]}), Node(3, "io_out")],
                             [Edge(0, 1), Edge(1, 2), Edge(2, 3)])
        records.append({"architecture": graph.to_dict(), "workload": Workload(m=16, n=16, k=16).to_dict(),
                        "budget": ResourceBudget(max_nodes=8).to_dict(), "condition": {"objective": "latency"},
                        "evaluation": {"valid": True, "executable": True, "feasible": True,
                                       "latency": 100 + 10 * index, "energy": 30 + index, "area": 10 + index}, "split": split})
    (path / "data").mkdir(parents=True)
    (path / "data/dataset.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))


def test_independent_seed_streams_and_exact_resume(tmp_path, monkeypatch):
    import monolith.learning as learning
    monkeypatch.setattr(learning, "_plot_history", lambda *args: None)
    captured = []
    original = learning.GraphVAE

    class CapturedModel(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            captured.append({k: v.clone() for k, v in self.state_dict().items()})

    monkeypatch.setattr(learning, "GraphVAE", CapturedModel)
    common = dict(device="cpu", seed=3, batch_size=2, max_nodes=8, hidden=16, latent=8,
                  initialization_seed=101, shuffle_seed=103, sampling_seed=107)
    for name in ["full", "resume", "different_sampling"]:
        _training_records(tmp_path / name)
    full = train_model(tmp_path / "full", epochs=2, **common)
    full_initial = captured[0]
    full_saved = torch.load(full["checkpoint"], weights_only=False)
    first = train_model(tmp_path / "resume", epochs=1, **common)
    first_saved = torch.load(first["checkpoint"], weights_only=False)
    assert first_saved["elapsed_training_seconds"] > 0
    assert first["training_total_seconds"] == first["elapsed_seconds"]
    resumed = train_model(tmp_path / "resume", epochs=2, resume=True, device="cpu", batch_size=2)
    resumed_saved = torch.load(resumed["checkpoint"], weights_only=False)
    assert resumed["training_total_seconds"] == pytest.approx(
        first_saved["elapsed_training_seconds"] + resumed["elapsed_seconds"])
    assert resumed["training_total_seconds"] > resumed["elapsed_seconds"]
    assert resumed_saved["elapsed_training_seconds"] > first_saved["elapsed_training_seconds"]
    assert resumed["training_total_seconds"] >= resumed_saved["elapsed_training_seconds"]
    assert full_saved["history"] == resumed_saved["history"]
    assert all(torch.equal(value, resumed_saved["state_dict"][key]) for key, value in full_saved["state_dict"].items())
    assert resumed["seed_map"] == full["seed_map"]
    captured.clear()
    changed = train_model(tmp_path / "different_sampling", epochs=2, **{**common, "sampling_seed": 109})
    changed_saved = torch.load(changed["checkpoint"], weights_only=False)
    assert all(torch.equal(value, captured[0][key]) for key, value in full_initial.items())
    assert any(not torch.equal(value, changed_saved["state_dict"][key]) for key, value in full_saved["state_dict"].items())
    with pytest.raises(ValueError, match="seed request differs"):
        train_model(tmp_path / "resume", epochs=3, resume=True, device="cpu", sampling_seed=999)


def test_training_refuses_stale_or_mixed_evaluator_labels(tmp_path, monkeypatch):
    import monolith.learning as learning
    _training_records(tmp_path)
    path = tmp_path / "data/dataset.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    monkeypatch.setattr(learning, "GraphVAE", lambda *args, **kwargs: pytest.fail("Model initialized before label-version validation"))
    for record in records:
        record["evaluator_version"] = "retired-analytical-version"
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    with pytest.raises(ValueError, match="Dataset evaluator version"):
        train_model(tmp_path, epochs=1, device="cpu")
    for record in records:
        record["evaluator_version"] = EVALUATOR_VERSION
    del records[-1]["evaluator_version"]
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    with pytest.raises(ValueError, match="mixes versioned and unversioned"):
        train_model(tmp_path, epochs=1, device="cpu")


def test_unknown_legacy_label_version_is_not_claimed_current(tmp_path, monkeypatch):
    import monolith.learning as learning
    monkeypatch.setattr(learning, "_plot_history", lambda *args: None)
    _training_records(tmp_path)
    summary = train_model(tmp_path, epochs=1, device="cpu", max_nodes=8, hidden=16, latent=8)
    saved = torch.load(summary["checkpoint"], weights_only=False)
    assert saved["evaluator_version"] is None
    assert saved["dataset_evaluator_version"] is None
    assert saved["evaluator_implementation_version"] == EVALUATOR_VERSION
    assert summary["evaluator_version"] is None


def test_resume_rejects_old_target_version_even_with_unchanged_corpus(tmp_path, monkeypatch):
    import monolith.learning as learning
    monkeypatch.setattr(learning, "_plot_history", lambda *args: None)
    _training_records(tmp_path)
    path = tmp_path / "data/dataset.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    for record in records:
        record["evaluator_version"] = EVALUATOR_VERSION
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    summary = train_model(tmp_path, epochs=1, device="cpu", max_nodes=8, hidden=16, latent=8)
    saved = torch.load(summary["checkpoint"], weights_only=False)
    assert saved["evaluator_version"] == EVALUATOR_VERSION
    saved["evaluator_version"] = saved["dataset_evaluator_version"] = "retired-analytical-version"
    torch.save(saved, summary["checkpoint"])
    with pytest.raises(ValueError, match="Checkpoint evaluator target version differs"):
        train_model(tmp_path, epochs=2, device="cpu", resume=True)
