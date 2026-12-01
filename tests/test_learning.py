"""Behavioral coverage for real training, leakage and constrained decoding."""
import json

import numpy as np
import pytest
import torch

from monolith.graph import Architecture, Edge, Node, ATTR_VALUES, NODE_TYPES, validate_graph
from monolith.learning import (load_model, parameter_count, reconstruction_losses,
                               resolve_device, sample_candidates, seed_everything, train_model)
from monolith.model import GraphVAE, ModelConfig
from monolith.tensors import Normalizer, condition_features, tensorize_graphs
from monolith.workload import ResourceBudget, Workload


def graph_fixture(kind="matrix", lanes=4):
    return Architecture([Node(0, "io_in"), Node(1, "scratchpad"),
                         Node(2, kind, {"lanes": lanes}), Node(3, "io_out")],
                        [Edge(0, 1), Edge(1, 2), Edge(2, 3)])


def write_dataset(path):
    records = []
    for index in range(12):
        split = "train" if index < 8 else "val" if index < 10 else "test"
        workload = Workload(m=16 if split == "train" else 96, n=16, k=16)
        kind = ("matrix" if index % 2 else "mac") if split == "train" else "vector" if split == "val" else "scalar"
        graph = graph_fixture(kind, (1, 2, 4, 8)[index % 4])
        records.append({"architecture": graph.to_dict(), "workload": workload.to_dict(),
                        "budget": ResourceBudget().to_dict(), "condition": {"objective": "latency"},
                        "evaluation": {"valid": True, "executable": True, "feasible": True,
                                       "latency": 100 + index * 10, "energy": 50 + index, "area": 20 + index},
                        "split": split})
    (path / "data").mkdir()
    (path / "data" / "dataset.jsonl").write_text("".join(json.dumps(record) + "\n" for record in records))
    return records


def test_device_explicit_request_does_not_silently_fallback(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert str(resolve_device("auto")) == "cpu"
    assert str(resolve_device("cpu")) == "cpu"
    with pytest.raises(RuntimeError, match="explicitly requested"):
        resolve_device("mps")
    with pytest.raises(ValueError):
        resolve_device("cuda")


def test_constant_condition_features_have_safe_unseen_scale():
    condition = condition_features(Workload(), ResourceBudget(), "latency")
    normalizer = Normalizer.fit(np.array([condition] * 8))
    changed = condition_features(Workload(m=96), ResourceBudget(max_area=5000, offchip_bandwidth=16), "energy")
    value = normalizer.transform(np.array([changed]))
    assert np.isfinite(value).all()
    assert np.max(np.abs(value)) < 2
    assert normalizer.fit_split == "train" and normalizer.fit_count == 8


def test_edge_kind_survives_tensor_encoding():
    graph = graph_fixture()
    graph.edges.append(Edge(1, 3, kind="data"))
    control = Architecture(graph.nodes, graph.edges[:-1] + [Edge(1, 3, kind="control")])
    batch = tensorize_graphs([graph, control])
    assert batch["edge_kind"][0].sum() == 0
    assert batch["edge_kind"][1].sum() == 1


def test_padding_is_ignored_by_reconstruction():
    seed_everything(3)
    model = GraphVAE(ModelConfig(max_nodes=8, hidden=32, latent=16), NODE_TYPES, ATTR_VALUES)
    batch = tensorize_graphs([graph_fixture()], 8)
    batch["target"] = torch.zeros(1, 3)
    model.eval()
    output = model(batch, torch.zeros(1, 13))
    before = reconstruction_losses(output, batch)["loss"].item()
    output["type_logits"][0, 4:] = 10000
    for values in output["attr_logits"].values():
        values[0, 4:] = 10000
    output["edge_logits"][0, 4:, :] = 10000
    output["edge_logits"][0, :, 4:] = 10000
    after = reconstruction_losses(output, batch)["loss"].item()
    assert before == after


def test_real_updates_checkpoint_roundtrip_resume_and_sampling(tmp_path):
    records = write_dataset(tmp_path)
    summary = train_model(tmp_path, epochs=1, device="cpu", batch_size=4, max_nodes=8, hidden=32, latent=16)
    assert summary["weights_changed"] and summary["weight_delta_l2"] > 0
    assert summary["gradient_updates"] == 2
    model, saved = load_model(summary["checkpoint"], "cpu")
    assert parameter_count(model) == summary["parameter_count"]
    assert saved["normalizers"]["condition"]["fit_count"] == 8
    expected = np.mean([condition_features(Workload.from_dict(r["workload"]), ResourceBudget(), "latency")
                        for r in records[:8]], axis=0)
    assert np.allclose(saved["normalizers"]["condition"]["mean"], expected)
    for name, value in model.state_dict().items():
        assert torch.equal(value.cpu(), saved["state_dict"][name])
    first = sample_candidates(summary["checkpoint"], Workload(), ResourceBudget(max_nodes=8), 20, device="cpu", seed=19)
    second = sample_candidates(summary["checkpoint"], Workload(), ResourceBudget(max_nodes=8), 20, device="cpu", seed=19)
    assert [p["architecture"].to_dict() for p in first] == [p["architecture"].to_dict() for p in second]
    assert all(not validate_graph(p["architecture"], max_nodes=8) for p in first)
    assert all(set(p["prediction"]) == {"latency", "energy", "area"} for p in first)
    assert len({len(p["architecture"].nodes) for p in first}) > 1
    resumed = train_model(tmp_path, epochs=2, device="cpu", batch_size=4, resume=True)
    assert resumed["start_epoch"] == 1 and resumed["weights_changed"]
    assert resumed["normalizers"]["preserved_on_resume"]
    _, resumed_saved = load_model(summary["checkpoint"], "cpu")
    assert resumed_saved["normalizers"] == saved["normalizers"]
    full_dir = tmp_path / "uninterrupted"
    full_dir.mkdir()
    write_dataset(full_dir)
    full = train_model(full_dir, epochs=2, device="cpu", batch_size=4, max_nodes=8, hidden=32, latent=16)
    _, full_saved = load_model(full["checkpoint"], "cpu")
    assert all(torch.equal(value, full_saved["state_dict"][name]) for name, value in resumed_saved["state_dict"].items())
    # Resume may add train data, but may never silently alter held-out examples.
    records[-1]["evaluation"]["latency"] += 1
    (tmp_path / "data" / "dataset.jsonl").write_text("".join(json.dumps(record) + "\n" for record in records))
    with pytest.raises(ValueError, match="Held-out"):
        train_model(tmp_path, epochs=3, device="cpu", resume=True)


def test_missing_checkpoint_never_substitutes_generator(tmp_path):
    with pytest.raises(FileNotFoundError, match="checkpoint missing"):
        sample_candidates(tmp_path / "missing.pt", Workload(), ResourceBudget(), 1, device="cpu")


def test_training_rejects_cross_split_topology_variants(tmp_path):
    records = write_dataset(tmp_path)
    records[-1]["architecture"] = records[0]["architecture"]
    (tmp_path / "data" / "dataset.jsonl").write_text("".join(json.dumps(record) + "\n" for record in records))
    with pytest.raises(ValueError, match="topology leaks"):
        train_model(tmp_path, epochs=1, device="cpu", hidden=32, latent=16)
