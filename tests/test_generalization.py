import copy
import json

import numpy as np
import pytest

from monolith.data import generate_dataset, load_records
from monolith.generalization import (
    assert_family_holdout, assert_train_only_normalization, assert_workload_holdout,
    default_workloads, evaluate_family_generalization,
)
from monolith.graph import Architecture, Edge, Node
from monolith.learning import _record_digest, train_model
from monolith.tensors import Normalizer, record_arrays
from monolith.workload import Workload


def _row(workload, split="train"):
    return {"workload": workload.to_dict(), "split": split}


def test_workload_domain_holdout_is_stricter_than_exact_tuple():
    rows = [_row(Workload(m=16, n=32, k=64)),
            _row(Workload(kind="elementwise", size=4096)),
            _row(Workload(kind="reduction", size=2048))]
    result = assert_workload_holdout(rows, default_workloads(extended=True))
    assert result["passed"] and len(result["checks"]) == 6
    assert result["training_dimension_domains"]["matmul"] == [16, 32, 64]
    with pytest.raises(ValueError, match="size-domain"):
        assert_workload_holdout(rows, [Workload(m=96, n=64, k=96)])
    # Changing precision does not make an already seen dimension unseen.
    with pytest.raises(ValueError, match="size-domain"):
        assert_workload_holdout(rows, [Workload(kind="elementwise", size=4096, precision=16)])


def test_exact_holdout_identity_ignores_irrelevant_dimensions_and_checks_bad_rows():
    known = Workload(kind="elementwise", size=77)
    rows = [_row(known)]
    with pytest.raises(ValueError, match="Exact workload"):
        assert_workload_holdout(rows, [Workload(kind="elementwise", size=77, m=96, n=8, k=2)])
    # Even a row with unusable targets is a training-domain observation.
    rows.append(_row(Workload(m=96, n=96, k=96)) | {"evaluation": {"valid": False}})
    with pytest.raises(ValueError, match="Exact workload"):
        assert_workload_holdout(rows, [Workload(m=96, n=96, k=96)])
    assert assert_workload_holdout([_row(known), _row(Workload(size=96), "test")],
                                  [Workload(m=96, n=96, k=96)])["passed"]


def test_family_lineage_and_isomorphic_variants_cannot_leak(tmp_path):
    generate_dataset(48, 8, tmp_path, holdout_family="systolic")
    rows = load_records(tmp_path)
    result = assert_family_holdout(rows, "systolic")
    assert result["family_records"] > 0
    family = next(row for row in rows if "systolic" in row["architecture"]["metadata"]["families"])
    poisoned = copy.deepcopy(rows)
    poisoned[rows.index(family)]["split"] = "validation"
    with pytest.raises(ValueError, match="lineage"):
        assert_family_holdout(poisoned, "systolic")
    graph = Architecture.from_dict(family["architecture"])
    mapping = {node.id: 1000 - node.id for node in graph.nodes}
    permuted = Architecture([Node(mapping[n.id], n.kind, n.attrs) for n in graph.nodes],
                            [Edge(mapping[e.src], mapping[e.dst], e.bandwidth, e.kind) for e in graph.edges])
    for node in permuted.nodes:
        if node.kind == "scratchpad":
            node.attrs["capacity"] = 1048576
    variant = copy.deepcopy(family)
    variant.update(architecture=permuted.to_dict(), lineage=[], split="train")
    with pytest.raises(ValueError, match="Typed topology"):
        assert_family_holdout(rows + [variant], "systolic")


def test_normalizers_verified_numerically_against_training_only(tmp_path):
    generate_dataset(24, 17, tmp_path)
    training = load_records(tmp_path, "train")
    conditions, targets = record_arrays(training)
    saved = {"training_digest": _record_digest(training),
             "normalizers": {"condition": Normalizer.fit(conditions).to_dict(),
                             "target": Normalizer.fit(targets, log=True).to_dict()}}
    assert assert_train_only_normalization(saved, training)["statistics_recomputed"]
    corrupted = copy.deepcopy(saved)
    corrupted["normalizers"]["condition"]["mean"][0] += .05
    with pytest.raises(ValueError, match="statistics fitted only"):
        assert_train_only_normalization(corrupted, training)
    corrupted = copy.deepcopy(saved)
    corrupted["normalizers"]["target"]["fit_split"] = "all"
    with pytest.raises(ValueError, match="normalization"):
        assert_train_only_normalization(corrupted, training)


def test_family_diagnostics_real_model_and_completed_resume(tmp_path, monkeypatch):
    generate_dataset(32, 8, tmp_path, holdout_family="systolic", max_nodes=12)
    train_model(tmp_path, epochs=1, device="cpu", seed=31, max_nodes=12)
    result = evaluate_family_generalization(tmp_path, "systolic", device="cpu", seed=19, sample_count=9)
    assert result["status"] == "complete"
    assert result["counts"]["raw_proposals"] == 9
    assert result["counts"]["evaluator_calls"] == 9
    assert result["prediction_metrics"]["heldout_family"]["count"] > 0
    assert result["normalization_audit"]["heldout_rows_used"] == 0
    assert len(result["generated_performance"]) > 0
    monkeypatch.setattr("monolith.generalization.evaluate", lambda *a, **k: pytest.fail("Repeated evaluator call"))
    restored = evaluate_family_generalization(tmp_path, "systolic", device="cpu", seed=19, sample_count=9)
    assert restored["new_evaluator_calls_this_invocation"] == 0
    assert restored["resumed_complete"]
    with pytest.raises(ValueError, match="request changed"):
        evaluate_family_generalization(tmp_path, "systolic", device="cpu", seed=20, sample_count=9)


def test_family_diagnostics_partial_resume_reuses_saved_evaluations(tmp_path, monkeypatch):
    from monolith.generalization import _atomic_json as real_write
    generate_dataset(32, 8, tmp_path, holdout_family="systolic", max_nodes=8)
    train_model(tmp_path, epochs=1, device="cpu", seed=32, max_nodes=8)
    def interrupted(path, value):
        real_write(path, value)
        if path.parent.name == "evaluations" and path.stem == "00001":
            raise RuntimeError("Deliberate interruption after result commit")
    monkeypatch.setattr("monolith.generalization._atomic_json", interrupted)
    with pytest.raises(RuntimeError, match="Deliberate"):
        evaluate_family_generalization(tmp_path, "systolic", device="cpu", seed=20, sample_count=6)
    assert len(list((tmp_path / "generalization/evaluations").glob("*.json"))) == 2
    interrupted_report = json.loads((tmp_path / "generalization/interruption.json").read_text())
    assert interrupted_report["unknown_evaluator_slots"] == 0
    assert interrupted_report["charged_diagnostic_evaluator_calls"] == 2
    monkeypatch.setattr("monolith.generalization._atomic_json", real_write)
    result = evaluate_family_generalization(tmp_path, "systolic", device="cpu", seed=20, sample_count=6)
    assert result["diagnostic_evaluator_calls"] == 6
    assert result["new_evaluator_calls_this_invocation"] == 4


def test_family_diagnostics_reserved_uncommitted_slot_is_charged_and_not_replayed(tmp_path, monkeypatch):
    from monolith.generalization import _reserve_evaluation as real_reserve
    generate_dataset(24, 8, tmp_path, holdout_family="systolic", max_nodes=8)
    train_model(tmp_path, epochs=1, device="cpu", seed=32, max_nodes=8)
    def interrupted(*args):
        real_reserve(*args)
        raise RuntimeError("Deliberate interruption after reservation")
    monkeypatch.setattr("monolith.generalization._reserve_evaluation", interrupted)
    monkeypatch.setattr("monolith.generalization.evaluate", lambda *a, **k: pytest.fail("No call should start"))
    with pytest.raises(RuntimeError, match="after reservation"):
        evaluate_family_generalization(tmp_path, "systolic", device="cpu", seed=20, sample_count=6)
    report = json.loads((tmp_path / "generalization/interruption.json").read_text())
    assert report["diagnostic_evaluator_calls"] == 0
    assert report["unknown_evaluator_slots"] == 1
    assert report["charged_diagnostic_evaluator_calls"] == 1
    monkeypatch.setattr("monolith.generalization._reserve_evaluation", real_reserve)
    with pytest.raises(RuntimeError, match="uncertain evaluator slot"):
        evaluate_family_generalization(tmp_path, "systolic", device="cpu", seed=20, sample_count=6)
    assert len(list((tmp_path / "generalization/reservations").glob("*.json"))) == 1
