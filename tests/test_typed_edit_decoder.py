"""Tests for typed edit application and contract-masked proposal scoring."""
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "runs/monolith-architecture-intelligence-v1/training"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TRAINING))

from monolith.architecture_graph import build_architecture, validate_architecture  # noqa: E402
from monolith.architecture_search import architecture_constraints  # noqa: E402
from typed_edit_decoder import (  # noqa: E402
    SET_HIERARCHY,
    SET_MACHINE,
    TypedEditDecoder,
    action_valid_options,
    apply_action,
    score_valid_compositions,
)


def base_decisions():
    return {
        "chunk_sizes": [[2] for _ in range(4)],
        "k_orders": [[0, 1] for _ in range(4)],
        "reduction_trees": [0 for _ in range(4)],
        "unit_counts": {"mul": 1, "mac": 1, "add": 1},
        "bank_counts": {"A": 1, "B": 1, "C": 1, "temp": 1},
        "read_ports": 2,
        "write_ports": 1,
        "hierarchy_groups": 1,
    }


def split_machine_payload():
    return {
        "chunk_sizes": [[1, 1] for _ in range(4)],
        "k_orders": [[0, 1], [1, 0], [0, 1], [1, 0]],
        "reduction_trees": [[0, 1] for _ in range(4)],
        "unit_counts": {"mul": 1, "mac": 0, "add": 1},
        "bank_counts": {"A": 1, "B": 1, "C": 1, "temp": 2},
        "read_ports": 2,
        "write_ports": 1,
    }


def test_typed_machine_and_hierarchy_actions_materialize_a_valid_graph():
    constraints = architecture_constraints(2)
    decisions = base_decisions()
    decisions, _ = apply_action(decisions, SET_MACHINE, split_machine_payload(), constraints)
    hierarchy = {"hierarchy_groups": 2, "hierarchy_assignments": {}}
    decisions, graph = apply_action(decisions, SET_HIERARCHY, hierarchy, constraints)
    report = validate_architecture(graph)
    assert report["valid"]
    assert report["symbolic_correct"]
    assert decisions["hierarchy_groups"] == 2
    assert all(len(row) == 2 for row in decisions["chunk_sizes"])


def test_contract_checker_masks_invalid_machine_arguments():
    constraints = architecture_constraints(2)
    source = base_decisions()
    invalid = split_machine_payload()
    invalid["unit_counts"] = {"mul": 0, "mac": 0, "add": 0}
    valid, rejected = action_valid_options(
        source, SET_MACHINE, {SET_MACHINE: [invalid]}, constraints)
    assert valid == []
    assert rejected == [0]


def test_autoregressive_decoder_scores_only_contract_valid_action_pairs():
    constraints = architecture_constraints(2)
    source = base_decisions()
    machine = split_machine_payload()
    hierarchy = {"hierarchy_groups": 1, "hierarchy_assignments": {}}
    catalogs = {SET_MACHINE: [machine], SET_HIERARCHY: [hierarchy]}
    model = TypedEditDecoder(graph_hidden=16, machine_arguments=1,
                             hierarchy_arguments=1, hidden=16, heads=4,
                             layers=1, dropout=0.0, max_steps=3).eval()
    memory = torch.randn(6, 16)
    memory_mask = torch.ones(6, dtype=torch.bool)
    scored = score_valid_compositions(model, memory, memory_mask, "area",
                                      source, catalogs, constraints)
    assert len(scored) == 1
    assert scored[0]["validation"]["valid"]
    assert scored[0]["validation"]["symbolic_correct"]
    assert [row["op"] for row in scored[0]["action_trace"]] == [
        SET_MACHINE, SET_HIERARCHY, "stop"]
