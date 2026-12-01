"""Learner controls use tiny, explicitly artificial fixtures, never corpus data."""
from __future__ import annotations

import copy
import hashlib
import math
from pathlib import Path

import pytest
import torch


def fixture_view(family: str, split: str, number: int, width: int = 8,
                 first_type: str = "$and") -> dict:
    """A pin-connected three-cell graph; no authenticity claim is made."""
    buses = [list(range(i * width, (i + 1) * width)) for i in range(3)]
    external_a = list(range(1000, 1000 + width))
    external_b = list(range(2000, 2000 + width))

    def port(direction, bits):
        return {"direction": direction, "width": len(bits), "bits": bits,
                "role": "data"}

    nodes = [
        {"id": 0, "source_cell": "first", "cell_type": first_type,
         "semantic_class": "logic", "sequential": False,
         "ports": {"A": port("input", external_a), "B": port("input", external_b),
                   "Y": port("output", buses[0])},
         "parameters": {"A_WIDTH": width, "B_WIDTH": width, "Y_WIDTH": width},
         "input_width": 2 * width, "output_width": width},
        {"id": 1, "source_cell": "invert", "cell_type": "$not",
         "semantic_class": "logic", "sequential": False,
         "ports": {"A": port("input", buses[0]), "Y": port("output", buses[1])},
         "parameters": {"A_WIDTH": width, "Y_WIDTH": width},
         "input_width": width, "output_width": width},
        {"id": 2, "source_cell": "last", "cell_type": "$or",
         "semantic_class": "logic", "sequential": False,
         "ports": {"A": port("input", buses[1]), "B": port("input", buses[0]),
                   "Y": port("output", buses[2])},
         "parameters": {"A_WIDTH": width, "B_WIDTH": width, "Y_WIDTH": width},
         "input_width": 2 * width, "output_width": width},
    ]
    edges = [
        {"src": src, "dst": dst, "src_port": "Y", "dst_port": pin,
         "width": width, "kind": "data",
         "bit_pairs": [[bit, bit] for bit in range(width)]}
        for src, dst, pin in [(0, 1, "A"), (1, 2, "A"), (0, 2, "B")]
    ]
    return {"schema_version": "monolith-rtl-view-v1", "view_id": f"{family}-{number}",
            "provenance": {"family": family, "design_id": family,
                           "source_id": family, "commit": "fixture-only",
                           "fixture": True},
            "source_module": f"fixture_module_{number}", "source_cells": ["first", "invert", "last"],
            "nodes": nodes, "edges": edges,
            "boundary": {"inputs": [], "outputs": [], "constants": [], "unknown": []},
            "labels": {}, "split": split, "sample_kind": "authentic_rtl_view",
            "independent_architecture": False, "trainable": True}


@pytest.fixture(scope="module")
def corpus():
    return [fixture_view("train_a", "train", 0, 4),
            fixture_view("train_a", "train", 1, 8),
            fixture_view("train_b", "train", 2, 16),
            fixture_view("train_b", "train", 3, 4),
            fixture_view("val_c", "validation", 4, 32),
            fixture_view("test_d", "test", 5, 64, "$mul")]


@pytest.fixture(scope="module")
def trained(tmp_path_factory, corpus):
    from monolith.real_learning import train_real_model
    directory = tmp_path_factory.mktemp("real-learner-fixture")
    summary = train_real_model(corpus, directory, epochs=1, device="cpu", seed=11,
                               hidden=32, batch_size=2, resume=True)
    return directory, summary


def test_learning_uses_train_only_vocabulary_and_feature_fit(trained, corpus):
    from monolith.real_learning import load_real_model
    _, summary = trained
    _, metadata = load_real_model(summary["checkpoint"], "cpu")
    assert "$mul" not in metadata["vocabularies"]["cell_types"]
    assert set(metadata["vocabularies"]["cell_types"]) >= {"$and", "$or", "$not"}
    assert metadata["feature_normalizer"]["fit_split"] == "train"
    assert metadata["feature_normalizer"]["fit_count"] == 12
    assert summary["training_node_count"] == 12


def test_heldout_distributions_cannot_change_training_statistics(tmp_path, trained, corpus):
    from monolith.real_learning import load_real_model, train_real_model
    _, summary = trained
    _, original = load_real_model(summary["checkpoint"], "cpu")
    changed = copy.deepcopy(corpus)
    changed[4] = fixture_view("val_c", "validation", 4, 128)
    changed[5] = fixture_view("test_d", "test", 5, 256, "$heldout_only_operator")
    alternate = train_real_model(changed, tmp_path, epochs=1, device="cpu", seed=11,
                                 hidden=32, batch_size=2, resume=True)
    _, metadata = load_real_model(alternate["checkpoint"], "cpu")
    assert metadata["vocabularies"] == original["vocabularies"]
    assert metadata["feature_normalizer"] == original["feature_normalizer"]


def test_actual_updates_and_exact_initial_control(trained):
    from monolith.real_learning import load_real_model
    _, summary = trained
    trained_model, metadata = load_real_model(summary["checkpoint"], "cpu")
    initial_model, initial = load_real_model(summary["initial_checkpoint"], "cpu")
    assert summary["gradient_updates"] > 0
    assert summary["new_gradient_updates"] == summary["gradient_updates"]
    assert metadata["vocabularies"] == initial["vocabularies"]
    assert metadata["feature_normalizer"] == initial["feature_normalizer"]
    trained_state, initial_state = trained_model.state_dict(), initial_model.state_dict()
    assert trained_state.keys() == initial_state.keys()
    assert any(not torch.equal(trained_state[key], initial_state[key]) for key in trained_state)
    reloaded, _ = load_real_model(summary["checkpoint"], "cpu")
    assert all(torch.equal(value, reloaded.state_dict()[key]) for key, value in trained_state.items())


def test_masked_type_scores_do_not_read_hidden_type_or_attributes(trained, corpus):
    from monolith.real_learning import edit_scores
    _, summary = trained
    original = copy.deepcopy(corpus[0])
    changed = copy.deepcopy(original)
    node = changed["nodes"][0]
    node.update(cell_type="$never_seen_secret_type", semantic_class="secret",
                sequential=True, input_width=99999, output_width=88888,
                source_cell="target_information_must_not_be_a_feature")
    for port in node["ports"].values():
        port["width"] *= 100
    node["parameters"] = {"secret": 123456}
    before = edit_scores(summary["checkpoint"], original, 0, mask_kind="type", device="cpu")
    after = edit_scores(summary["checkpoint"], changed, 0, mask_kind="type", device="cpu")
    assert before["cell_types"]
    assert before["cell_types"] == pytest.approx(after["cell_types"], abs=1e-7)


def test_masked_port_scores_do_not_read_hidden_driver(trained, corpus):
    from monolith.real_learning import edit_scores
    _, summary = trained
    original = copy.deepcopy(corpus[0])
    changed = copy.deepcopy(original)
    hidden = next(edge for edge in changed["edges"] if edge["dst"] == 1 and edge["dst_port"] == "A")
    hidden["src"] = 2
    hidden["bit_pairs"] = [[bit + 42, bit] for bit in range(hidden["width"])]
    changed["nodes"][1]["ports"]["A"]["bits"] = changed["nodes"][2]["ports"]["Y"]["bits"]
    before = edit_scores(summary["checkpoint"], original, 1, mask_kind="edge", dst_port="A", device="cpu")
    after = edit_scores(summary["checkpoint"], changed, 1, mask_kind="edge", dst_port="A", device="cpu")
    assert before["sources"]
    assert before["sources"] == pytest.approx(after["sources"], abs=1e-7)


def test_masking_one_port_preserves_another_port_from_the_same_driver(trained, corpus):
    from monolith.real_learning import edit_scores
    _, summary = trained
    original = copy.deepcopy(corpus[0])
    changed = copy.deepcopy(original)
    # Before masking A, the changed circuit has the same source driving both
    # A and B. Removing A must keep B's real connection in both inputs.
    hidden = next(edge for edge in changed["edges"] if edge["dst"] == 2 and edge["dst_port"] == "A")
    hidden["src"] = 0
    changed["nodes"][2]["ports"]["A"]["bits"] = changed["nodes"][0]["ports"]["Y"]["bits"]
    before = edit_scores(summary["checkpoint"], original, 2, mask_kind="edge", dst_port="A", device="cpu")
    after = edit_scores(summary["checkpoint"], changed, 2, mask_kind="edge", dst_port="A", device="cpu")
    assert before["sources"] == pytest.approx(after["sources"], abs=1e-7)


def test_sequential_feedback_is_not_forced_into_the_old_dag_schema(trained, corpus):
    from monolith.real_learning import edit_scores
    _, summary = trained
    view = copy.deepcopy(corpus[0])
    register = view["nodes"][1]
    register.update(cell_type="$dff", sequential=True, semantic_class="sequential")
    register["ports"]["D"] = register["ports"].pop("A")
    register["ports"]["Q"] = register["ports"].pop("Y")
    register["ports"]["CLK"] = {"direction": "input", "width": 1,
                                  "bits": [9000], "role": "clock"}
    register["parameters"] = {"WIDTH": register["output_width"], "CLK_POLARITY": 1}
    register["input_width"] = register["output_width"] + 1
    register["ports"]["D"]["bits"] = view["nodes"][2]["ports"]["Y"]["bits"]
    for edge in view["edges"]:
        if edge["dst"] == 1:
            edge.update(src=2, dst_port="D")
        if edge["src"] == 1:
            edge["src_port"] = "Q"
    scores = edit_scores(summary["checkpoint"], view, 0, mask_kind="type", device="cpu")
    assert scores["cell_types"]
    assert all(math.isfinite(value) for value in scores["cell_types"].values())


def test_absent_engineering_labels_are_not_zero_targets(trained):
    _, summary = trained
    supervision = summary["eda_supervision"]
    assert supervision["training_observations"] == 0
    assert supervision["eligible_labels"] == []
    assert supervision["reason"]


def test_unknown_heldout_types_are_counted_as_misses_not_easy_targets(trained, corpus):
    from monolith.real_learning import evaluate_real_model
    _, summary = trained
    heldout = copy.deepcopy(corpus[-1])
    for node in heldout["nodes"]:
        node["cell_type"] = "$heldout_unseen_cell"
    result = evaluate_real_model(summary["checkpoint"], [heldout], device="cpu")
    scores = result["by_split"]["test"]["node"]
    assert scores["masked_targets"] > 0
    assert scores["unknown_targets"] == scores["masked_targets"]
    assert scores["known_targets"] == 0
    assert scores["known_cross_entropy"] is None
    assert scores["overall_accuracy"] == 0


def test_trained_untrained_and_frequency_controls_share_masked_targets(trained):
    _, summary = trained
    controls = summary["controls"]
    assert set(controls) == {"trained", "untrained", "frequency"}
    assert len({control["masked_test_fingerprint"] for control in controls.values()}) == 1
    for control in controls.values():
        assert set(control["by_split"]) == {"train", "validation", "test"}
        assert set(control["by_family"]) == {"train_a", "train_b", "val_c", "test_d"}


def test_finished_resume_keeps_checkpoint_and_performs_no_updates(trained, corpus, monkeypatch):
    from monolith.real_learning import train_real_model
    directory, summary = trained
    checkpoint = Path(summary["checkpoint"])
    before = hashlib.sha256(checkpoint.read_bytes()).hexdigest()

    def forbidden(*args, **kwargs):
        raise AssertionError("completed learner attempted another optimizer step")

    monkeypatch.setattr(torch.optim.AdamW, "step", forbidden)
    again = train_real_model(corpus, directory, epochs=1, device="cpu", seed=11,
                            hidden=32, batch_size=2, resume=True)
    assert again["new_gradient_updates"] == 0
    assert again["weights_changed_this_invocation"] is False
    assert again["weight_delta_l2_this_invocation"] == 0.0
    assert again["evaluation_seconds_this_invocation"] == 0.0
    assert again["gradient_updates"] == summary["gradient_updates"]
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == before


def test_completed_resume_rejects_a_missing_paired_control(trained, corpus):
    from monolith.real_learning import train_real_model
    directory, summary = trained
    original = Path(summary["initial_checkpoint"])
    parked = original.with_name("initial.temporarily-hidden.pt")
    original.rename(parked)
    try:
        with pytest.raises(ValueError, match="(?i)(initial|paired|control)"):
            train_real_model(corpus, directory, epochs=1, device="cpu", seed=11,
                             hidden=32, batch_size=2, resume=True)
    finally:
        parked.rename(original)


def test_uniform_source_baseline_uses_average_tie_rank(tmp_path):
    from monolith.real_learning import train_real_model
    records = [fixture_view("uniform_train", "train", 0, 4),
               fixture_view("uniform_validation", "validation", 1, 4)]
    for record in records:
        for node in record["nodes"]:
            node["cell_type"] = "$and"
        node = record["nodes"][1]
        node["ports"]["B"] = {"direction": "input", "width": 4,
                                "bits": [3000, 3001, 3002, 3003], "role": "data"}
        node["parameters"]["B_WIDTH"] = 4
        node["input_width"] = 8
    summary = train_real_model(records, tmp_path, epochs=1, device="cpu", hidden=16, batch_size=2)
    edge = summary["controls"]["frequency"]["by_split"]["validation"]["edge"]
    assert edge["targets"] == 1
    assert edge["mean_reciprocal_rank"] == pytest.approx(0.5)
    assert edge["binary_auc"] == pytest.approx(0.5)
    assert edge["binary_average_precision"] == pytest.approx(1 / 3)


def test_unproven_or_partial_module_measurements_are_not_supervised(tmp_path, corpus):
    from monolith.real_learning import train_real_model
    records = copy.deepcopy(corpus)
    records[0]["complete_module"] = True
    records[0]["labels"]["area"] = {
        "value": 100, "unit": "um2", "scope": "complete_module",
        "evidence_class": "eda_derived", "tool": "fixture-yosys",
        # Missing source_evaluation_id is deliberately untrustworthy.
    }
    records[1]["complete_module"] = False
    records[1]["labels"]["area"] = {
        "value": 200, "unit": "um2", "scope": "complete_module",
        "evidence_class": "eda_derived", "tool": "fixture-yosys",
        "source_evaluation_id": "fixture-measurement-for-the-whole-module",
    }
    summary = train_real_model(records, tmp_path, epochs=1, device="cpu", hidden=16, batch_size=2)
    assert summary["eda_supervision"]["eligible_labels"] == []
    assert summary["eda_supervision"]["training_observations"] == 0
    assert summary["eda_supervision"]["excluded_labels"] == 2


def engineering_label(value: float, **overrides):
    return {"value": value, "unit": "um2", "scope": "complete_module",
            "evidence_class": "eda_derived", "tool": "fixture-yosys",
            "source_evaluation_id": f"fixture-evaluation-{value}",
            "technology": "fixture-library-a", "conditions_id": "fixture-common-conditions",
            **overrides}


@pytest.mark.parametrize("field,value", [("unit", "mm2"),
                                        ("technology", "fixture-library-b"),
                                        ("conditions_id", "fixture-different-constraints")])
def test_incompatible_measurement_contexts_cannot_share_a_target(tmp_path, corpus, field, value):
    from monolith.real_learning import train_real_model
    records = copy.deepcopy(corpus)
    for record, value0 in zip(records[:2], [10, 30]):
        record["complete_module"] = True
        record["labels"]["area"] = engineering_label(value0)
    records[1]["labels"]["area"][field] = value
    with pytest.raises(ValueError, match="(?i)(context|compatible|unit|technology|condition)"):
        train_real_model(records, tmp_path, epochs=1, device="cpu", hidden=16, batch_size=2)


def test_trustworthy_module_targets_use_only_observed_training_labels(tmp_path, corpus):
    from monolith.real_learning import encode_records, load_real_model, train_real_model
    records = copy.deepcopy(corpus)
    for record, value in zip(records[:2], [10, 30]):
        record["complete_module"] = True
        record["labels"]["area"] = engineering_label(value)
    records[-1]["complete_module"] = True
    records[-1]["labels"]["area"] = engineering_label(1000000)
    summary = train_real_model(records, tmp_path, epochs=1, device="cpu", hidden=16, batch_size=2)
    _, metadata = load_real_model(summary["checkpoint"], "cpu")
    assert metadata["label_targets"] == ["area"]
    assert metadata["label_normalizers"]["area"]["fit_count"] == 2
    assert metadata["label_normalizers"]["area"]["mean"] == 20
    assert metadata["label_normalizers"]["area"]["std"] == 10
    assert summary["eda_supervision"]["training_observations"] == 2
    frequency = summary["controls"]["frequency"]["by_split"]
    assert frequency["train"]["engineering_labels"]["area"]["count"] == 2
    assert frequency["train"]["engineering_labels"]["area"]["mae"] == 10
    assert frequency["train"]["engineering_labels"]["area"]["r2"] == 0
    assert frequency["test"]["engineering_labels"]["area"]["mae"] == 999980
    batch = encode_records(records[:4], metadata)
    assert batch["label_mask"].flatten().tolist() == [True, True, False, False]
    assert batch["label_targets"][:2, 0].tolist() == [-1, 1]


def test_resume_rejects_changed_corpus(trained, corpus):
    from monolith.real_learning import train_real_model
    directory, _ = trained
    changed = copy.deepcopy(corpus)
    changed[0]["nodes"][0]["input_width"] += 1
    with pytest.raises(ValueError, match="(?i)(dataset|corpus|record|digest|changed)"):
        train_real_model(changed, directory, epochs=2, device="cpu", seed=11,
                         hidden=32, batch_size=2, resume=True)


def test_family_overlap_is_rejected_before_training(tmp_path, corpus):
    from monolith.real_learning import train_real_model
    changed = copy.deepcopy(corpus)
    changed[-1]["provenance"]["family"] = changed[0]["provenance"]["family"]
    with pytest.raises(ValueError, match="(?i)(leak|family|split)"):
        train_real_model(changed, tmp_path, epochs=1, device="cpu", hidden=32, batch_size=2)
