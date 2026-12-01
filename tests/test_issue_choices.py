"""Synthetic legality fixtures are software tests, never corpus examples."""
import copy
import math

import pytest
import torch

from monolith.issue_choices import (SCHEMA, action_features, equivalent_actions, legal_actions, legality,
                                   rename_state_and_action)
from monolith.issue_model import IssueChoiceScorer, equivalence_class_loss


def fixture_state():
    resources = [{"id": name, "kind": "local_register", "width": 32, "read_ports": 1, "write_ports": 1,
                  "readable": True, "writable": True, "value_role": "operand", "overwrite_requires": None}
                 for name in ("A", "B", "out0", "out1")]
    units = [{"id": f"mul{i}", "kind": "mac", "available": True, "input_width": 8, "accumulator_width": 32}
             for i in range(2)]
    operations = [{"id": f"op{i}", "kind": "mac", "compatible_units": ["mul0", "mul1"],
                   "dependencies": [{"id": "input", "available": True, "role": "operand"}],
                   "reads": [{"resource": name, "word": "slot0", "role": "operand"} for name in ("A", "B")],
                   "writes": [{"resource": f"out{i}", "word": "slot0"}]} for i in range(2)]
    return {"schema": SCHEMA, "resources": resources, "units": units, "operations": operations,
            "groups": [{"id": "bundle", "operations": ["op0", "op1"]}],
            "context": {"remaining_terms": 1, "remaining_blocks": 1, "controller_active": True}}


def test_port_conflicts_and_missing_dependencies_are_excluded():
    state = fixture_state()
    actions = legal_actions(state)
    assert len(actions) == 3  # idle plus two equivalent physical assignments
    target = actions[1]
    # Two independent multipliers cannot make two writes to a one-port bank.
    conflict = copy.deepcopy(state)
    conflict["operations"][1]["writes"][0]["resource"] = "out0"
    assert "write-port capacity exceeded" in legality(conflict, target)["reasons"]
    unavailable = copy.deepcopy(state)
    unavailable["operations"][0]["dependencies"][0]["available"] = False
    assert legal_actions(unavailable) == [{"groups": [], "bindings": {}}]
    assert legality(state, target)["read_words"] == {"A": ["slot0"], "B": ["slot0"]}


def test_interchangeable_unit_assignments_form_one_target_class():
    state = fixture_state()
    idle, a, b = legal_actions(state)
    assert a["bindings"] != b["bindings"]
    assert equivalent_actions(state, a, state, b)
    assert action_features(state, a) == action_features(state, b)
    loss = equivalence_class_loss(torch.zeros(3), [False, True, True])
    assert float(loss) == pytest.approx(math.log(3) - math.log(2))
    assert not equivalent_actions(state, idle, state, a)


def test_unit_lane_bank_and_operation_renaming_preserves_scores_exactly():
    state = fixture_state()
    action = legal_actions(state)[1]
    other, renamed, mapping = rename_state_and_action(state, action, include_mapping=True)
    assert equivalent_actions(state, action, other, renamed, node_mapping=mapping)
    assert action_features(state, action) == action_features(other, renamed)
    model = IssueChoiceScorer()
    assert torch.equal(model.score_actions(state, [action]), model.score_actions(other, [renamed]))
    # A bogus claimed renaming cannot bypass exact edge/label checks.
    mapping[next(iter(mapping))] = next(iter(mapping))
    assert not equivalent_actions(state, action, other, renamed, node_mapping=mapping)


def test_illegal_bindings_are_masked_and_current_or_post_decision_context_is_rejected():
    state = fixture_state()
    legal = legal_actions(state)[1]
    illegal = copy.deepcopy(legal)
    illegal["bindings"] = {"op0": "mul0", "op1": "mul0"}
    model = IssueChoiceScorer()
    scores = model.score_actions(state, [illegal, legal])
    assert torch.isneginf(scores[0]) and torch.isfinite(scores[1])
    for forbidden in ("native_issue", "post_state", "cycle", "target"):
        contaminated = copy.deepcopy(state)
        contaminated["context"][forbidden] = 1
        with pytest.raises(ValueError, match="pre-decision"):
            action_features(contaminated, legal)


def test_completed_result_must_be_consumed_before_overwrite():
    state = fixture_state()
    state["resources"][2]["value_role"] = "completed_result"
    state["resources"][2]["overwrite_requires"] = "publish"
    state["resources"].append({"id": "sink", "kind": "output", "width": 32, "read_ports": 0, "write_ports": 1,
                               "readable": False, "writable": True, "value_role": "output", "overwrite_requires": None})
    state["operations"].append({"id": "emit", "kind": "publish", "compatible_units": [], "result_words": 1,
                               "dependencies": [{"id": "done", "role": "completed_result", "available": True}],
                               "reads": [{"resource": "out0", "word": "slot0", "role": "completed_result"}],
                               "writes": [{"resource": "sink", "word": "packet"}]})
    state["groups"].append({"id": "publish", "operations": ["emit"]})
    compute = {"groups": ["bundle"], "bindings": {"op0": "mul0", "op1": "mul1"}}
    assert not legality(state, compute)["legal"]
    assert legality(state, {**compute, "groups": ["bundle", "publish"]})["legal"]


def test_declared_port_binding_cannot_borrow_another_idle_port():
    state = fixture_state()
    target = legal_actions(state)[1]
    state["resources"][0]["read_ports"] = 2
    for i, op in enumerate(state["operations"]):
        op["reads"][0].update(word=f"word{i}", port=0)
    assert "multiple words on one read port" in legality(state, target)["reasons"]
    state["operations"][1]["reads"][0]["port"] = 1
    assert legality(state, target)["legal"]
    state["operations"][1]["writes"][0]["port"] = 1
    assert "write port absent" in legality(state, target)["reasons"]


def test_renaming_does_not_equate_different_operand_slices():
    state = fixture_state()
    target = legal_actions(state)[1]
    other = copy.deepcopy(state)
    other["operations"][0]["reads"][0]["bit_offset"] = 8
    assert not equivalent_actions(state, target, other, target)
