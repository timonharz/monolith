"""The real controller capture is evidence; synthetic mutations are rejection tests."""
import copy
import importlib.util
import json
from pathlib import Path
import sys

import pytest

from monolith.issue_choices import legal_actions, legality

WORKSPACE = Path(__file__).resolve().parents[1]
RUN = WORKSPACE / "runs/monolith-issue-learning"


@pytest.fixture(scope="module")
def evidence():
    if not (RUN / "corpus/decisions.jsonl").exists():
        pytest.skip("Optional native SNAX capture is not present")
    def readlines(path):
        return [json.loads(line) for line in path.read_text().splitlines()]
    return (readlines(RUN / "corpus/decisions.jsonl"), readlines(RUN / "native/observations.jsonl"),
            json.loads((RUN / "native/scenarios.json").read_text()))


@pytest.fixture
def source_modules(monkeypatch):
    directory = WORKSPACE / "staging/issue-learning"
    monkeypatch.syspath_prepend(str(directory))
    def load(name):
        spec = importlib.util.spec_from_file_location("issue_test_" + name, directory / (name + ".py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    return load("extract"), load("train")


def test_generated_manual_and_leaf_examples_cannot_enter_fitting(evidence, source_modules):
    row = evidence[0][0]
    _, trainer = source_modules
    trainer.require_native_example(row)
    for family in ("manual_33_cycle", "trained_002", "generated", "nvdla_cmac", "voldemoriarty_matmul"):
        bad = copy.deepcopy(row)
        bad["family"] = family
        with pytest.raises(ValueError, match="admitted original"):
            trainer.require_native_example(bad)
    for key, value in (("generated_architecture", True), ("controller_observed", False),
                       ("authentic_source", False), ("source_top", "GemmArray")):
        bad = copy.deepcopy(row)
        bad["provenance"][key] = value
        with pytest.raises(ValueError, match="admitted original"):
            trainer.require_native_example(bad)


def test_native_gate_rejects_fabricated_labels_and_inputs(evidence, source_modules):
    rows, raw, cases = evidence
    extractor, _ = source_modules
    assert extractor.audit_native_rows(rows[:1], raw[:1], cases) == 1
    for field in ("target", "input", "split", "observed_operations"):
        bad = copy.deepcopy(rows[0])
        if field == "target":
            bad[field] = {"groups": [], "bindings": {}}
        elif field == "input":
            bad[field]["resources"][0]["read_ports"] = 2
        elif field == "split":
            bad[field] = "test_within_family"
        else:
            bad[field] = []
        with pytest.raises(ValueError, match="Native evidence"):
            extractor.audit_native_rows([bad], raw[:1], cases)


def test_completed_output_and_recurrent_value_have_different_native_dependencies(evidence, source_modules):
    rows, raw, cases = evidence
    extractor, _ = source_modules
    both = next(row for row in rows if len(row["target"]["groups"]) == 2)
    before = raw[both["provenance"]["native_record"]]["before"]
    assert before["accumulation_counter"] == 0
    for op in both["input"]["operations"]:
        roles = [ref["role"] for ref in op["reads"]]
        assert (roles == ["operand", "operand"] if op["kind"] == "mac"
                else roles == ["completed_result"] * 16)
    assert not legality(both["input"], {**both["target"], "groups": ["compute"]})["legal"]
    stalled = copy.deepcopy(before)
    stalled["c_ready"] = 0
    state = extractor.state_before(cases[before["case"]], stalled)
    assert legal_actions(state) == [{"groups": [], "bindings": {}}]
    feedback = next(row for row in rows if "compute" in row["target"]["groups"]
                    and any(ref.get("role") == "feedback" for op in row["input"]["operations"] for ref in op["reads"]))
    assert sum(ref.get("role") == "feedback" for op in feedback["input"]["operations"] for ref in op["reads"]) == 16
