"""Check pre-decision conflict evidence and actual consumption by the sampler."""
import copy
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from monolith.architecture_decision_context import temporary_bank_input, capacity_witness_scores
from monolith import architecture_learning as learning


def context(*, write_ports=1, units=None):
    return temporary_bank_input(2, [[2], [1, 1], [2], [2]], [[0, 1]] * 4,
                                units or {"mac": 1, "mul": 1, "add": 1},
                                {"A": 1, "B": 1, "C": 1}, [1, 2], [-1.0, -2.0],
                                write_ports=write_ports)


def test_conflict_input_is_a_real_dependency_ready_pair():
    data = context()
    pair = data["independent_pair"]
    assert [(op["output_index"], op["kind"]) for op in pair["operations"]] == [(0, "mac"), (1, "mul")]
    assert pair["units_needed_by_kind"] == {"mac": 1, "mul": 1}
    assert all(not op["dependencies"] for op in pair["operations"])
    assert [c["unavoidable_serialized_writes"] for c in data["candidate_features"]] == [1, 0]
    assert capacity_witness_scores(data)[0] < capacity_witness_scores(data)[1]
    assert "compiler cycles" in data["not_yet_known"]


def test_port_capacity_or_single_unit_removes_the_write_conflict():
    for data in (context(write_ports=2), context(units={"mac": 1, "mul": 0, "add": 1})):
        assert all(c["unavoidable_serialized_writes"] == 0 for c in data["candidate_features"])
        assert capacity_witness_scores(data) == data["base_scores"]


@pytest.fixture(scope="module")
def frozen_trained002():
    root = Path(__file__).resolve().parents[1]
    base = root / "runs/monolith-decoder-comparison/attempts/trained/002"
    if not base.exists():
        pytest.skip("Requires the existing frozen Trained 002 artifacts")
    raw = json.loads((base / "raw-decisions.json").read_text())
    info = json.loads((base / "sampling-metadata.json").read_text())
    metadata = torch.load(raw["provenance"]["checkpoint"], map_location="cpu", weights_only=False)
    with np.load(base / "raw-decoder-tensors.npz", allow_pickle=False) as arrays:
        surface = {key: arrays[key].copy() for key in arrays.files}
    return raw, info, metadata, surface


def sample(frozen, scorer=None):
    raw, info, metadata, surface = frozen
    def frozen_surface(*args, **kwargs):
        return metadata, surface, info["slots"], info["groups"], raw["provenance"]["checkpoint"]
    with patch.object(learning, "_proposal_surface", frozen_surface):
        return json.loads(json.dumps(learning.sample_architecture_decisions(
            4, 110101, "trained", raw["provenance"]["checkpoint"],
            {"max_units": 8, "max_banks": 8, "max_cycles": 256}, device="cpu",
            temporary_bank_scorer=scorer)))


def test_input_is_delivered_to_scorer_and_default_replays_frozen_choices(frozen_trained002):
    raw = frozen_trained002[0]
    default = sample(frozen_trained002)
    request = default["decision_trace"][118].pop("decision_input")
    default["decision_trace"][118].pop("score_source")
    assert default == raw
    assert [v["unavoidable_serialized_writes"] for v in request["candidate_features"]] == [1, 0]
    seen = []
    def consumer(data):
        seen.append(copy.deepcopy(data))
        return capacity_witness_scores(data)
    changed = sample(frozen_trained002, consumer)
    assert seen == [request]
    assert changed["decisions"]["bank_counts"]["temp"] == 2
    for key in ("chunk_sizes", "k_orders", "reduction_trees", "unit_counts", "unit_assignments"):
        assert changed["decisions"][key] == raw["decisions"][key]


@pytest.mark.parametrize("scorer", [lambda data: [0.0], lambda data: [float("nan")] * len(data["options"])])
def test_invalid_scorer_output_fails_closed(frozen_trained002, scorer):
    with pytest.raises(ValueError, match="one score per option|Non-finite"):
        sample(frozen_trained002, scorer)
