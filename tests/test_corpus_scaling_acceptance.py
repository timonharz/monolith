"""Check source-specialization fidelity; no graph here is a training record."""
import csv
import json
from pathlib import Path

import pytest

from monolith.architecture_verification import independent_reference, stimulus_cases
from monolith.corpus_scaling import write_comparison_status
from monolith.corpus_scaling_backend import validate_graph
from monolith.corpus_scaling_graphs import (
    NVDLA_COMMIT, SNAX_COMMIT, acceptance_graphs, nvdla_pipeline, snax_stationary,
)
from monolith.corpus_scaling_identity import active_isomorphic, active_summary


SOURCE_RUN = Path(__file__).resolve().parents[1] / "runs/monolith-corpus-scaling"


def execute_record(graph, a, b):
    """Test-only integer replay, independent of emitted Verilog or its compiler.

    Retain every edge's bank state to compare source pipeline/accumulator traces.
    This complements the real Icarus acceptance; it does not replace that gate.
    """
    analysis = validate_graph(graph)
    assert analysis["valid"], analysis
    banks = {bank["id"]: bank for bank in graph["banks"]}
    units = {unit["id"]: unit for unit in graph["units"]}
    state = {}
    for name, bank in banks.items():
        if bank.get("tensor"):
            matrix = a if bank["tensor"] == "A" else b
            state.update({(name, int(address)): matrix[index] for address, index in bank["tensor_indices"].items()})
        elif "init" in bank:
            state.update({(name, address): bank["init"] for address in range(bank["depth"])})
    snapshots = []
    def wrap(value, width):
        return (value + (1 << (width-1))) % (1 << width) - (1 << (width-1))
    for cycle, step in enumerate(graph["cycles"]):
        outputs = {}
        def read(reference):
            if "bank" in reference:
                return state[reference["bank"], reference["addr"]]
            if "unit" in reference:
                return outputs[reference["unit"]]
            return reference["const"]
        for name in analysis["unit_orders"][cycle]:
            values = {port: read(reference) for port, reference in step["bindings"][name].items()}
            kind = units[name]["kind"]
            value = values["a"] if kind == "sext" else (values["a"]*values["b"] if kind == "mul" else values["a"]+values["b"])
            outputs[name] = wrap(value, units[name]["width"])
        # Every write sees pre-edge storage, including concurrent pipeline writes.
        updates = {(write["bank"], write["addr"]): wrap(read(write["value"]), banks[write["bank"]]["width"])
                   for write in step["writes"]}
        state.update(updates)
        snapshots.append(dict(state))
    return [state[item["bank"], item["addr"]] for item in graph["outputs"]], snapshots


def test_source_links_configuration_and_training_exclusion_are_explicit():
    graphs = acceptance_graphs()
    assert set(graphs) == {"snax_stationary", "nvdla_pipeline"}
    assert {g["provenance"]["family"] for g in graphs.values()} == {"snax_gemm", "nvdla_cmac"}
    for graph, commit in ((graphs["snax_stationary"], SNAX_COMMIT), (graphs["nvdla_pipeline"], NVDLA_COMMIT)):
        provenance = graph["provenance"]
        assert len(commit) == 40 and provenance["commit"] == commit
        assert f"/blob/{commit}/" in provenance["source_url"]
        assert provenance["training_eligible"] is False
        assert "generated" in provenance["training_exclusion"]
        assert provenance["adapter_changes"]
        assert provenance["generated_adapter"]["input_snapshot_bits"] == 256
        assert provenance["generated_adapter"]["output_snapshot_bits"] == 512
    snax = graphs["snax_stationary"]["provenance"]["configuration"]
    assert [snax[name] for name in ("meshRow", "tileSize", "meshCol")] == [4, 1, 4]
    assert graphs["nvdla_pipeline"]["provenance"]["configuration"]["inactive_lanes"] == [4, 5, 6, 7]


def test_same_arithmetic_has_distinct_active_storage_routing_and_scheduling():
    snax, nvdla = snax_stationary(), nvdla_pipeline()
    assert validate_graph(snax)["valid"] and validate_graph(nvdla)["valid"]
    a, b = active_summary(snax), active_summary(nvdla)
    assert a["contributing_operations"] == b["contributing_operations"] == 112
    assert (a["active_units"], b["active_units"]) == (32, 7)
    assert (a["active_banks"], b["active_banks"]) == (18, 6)
    assert a["active_register_writes"] == b["active_register_writes"] == 64
    assert (len(snax["cycles"]), len(nvdla["cycles"])) == (4, 19)
    assert not active_isomorphic(snax, nvdla)
    # Every source compute stage has an observed role; graph count alone is not proof.
    assert a["rtl_verified"] is b["rtl_verified"] is False


@pytest.mark.parametrize("factory", [snax_stationary, nvdla_pipeline])
def test_source_specializations_preserve_signed_math_on_extrema_and_random_vectors(factory):
    graph = factory()
    for case in stimulus_cases(4, seed=20261101, samples=16):
        result, _ = execute_record(graph, case["a"], case["b"])
        assert result == independent_reference(case["a"], case["b"], 4), case["name"]


def test_snax_each_partial_sum_matches_actual_upstream_trace_when_available():
    path = SOURCE_RUN / "source-tests/snax/rtl-trace.json"
    if not path.exists():
        pytest.skip("Source execution artifacts unavailable")
    rows = json.loads(path.read_text())
    matrices = json.loads((SOURCE_RUN / "source-tests/snax/matrices.json").read_text())
    graph = snax_stationary()
    assert len(matrices) == 135
    assert len(rows) == 4*len(matrices)
    checked = 0
    for matrix in matrices:
        result, states = execute_record(graph, matrix["a"], matrix["b"])
        assert result == matrix["c_reference"]
        for k, state in enumerate(states):
            row = rows[4*matrix["matrix"]+k]
            assert (row["matrix"], row["k"]) == (matrix["matrix"], k)
            assert [state[f"acc{i}", 0] for i in range(16)] == row["partial_sums"]
            checked += 16
    assert checked == 8640


def test_nvdla_trace_aligns_source_three_stages_with_separate_adapter_capture():
    path = SOURCE_RUN / "source-tests/nvdla/trace.csv"
    if not path.exists():
        pytest.skip("Source execution artifacts unavailable")
    matrices = json.loads((SOURCE_RUN / "source-tests/nvdla/matrices.json").read_text())
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    graph = nvdla_pipeline()
    result, states = execute_record(graph, matrices[0]["a"], matrices[0]["b"])
    assert result == matrices[0]["c_reference"]
    checked = 0
    for cycle, state in enumerate(states):
        # CSV cycles are 1-based input-capture edges; graph program cycles are 0-based.
        assert int(rows[cycle]["cycle"]) == cycle+1
        for pipe in range(3):
            if pipe <= cycle <= 15+pipe:
                assert rows[cycle][f"d{pipe+1}_valid"] == "1"
                assert state[f"pipe{pipe}", 0] == int(rows[cycle][f"d{pipe+1}"])
                checked += 1
        if cycle >= 3:
            assert state["C", cycle-3] == int(rows[cycle-1]["d3"])
            checked += 1
    assert checked == 64


@pytest.mark.parametrize("status,decision", [("pass", "collect_more_independent_qualifying_families"),
                                            ("fail", "fix_representation_compiler_first")])
def test_unrun_conditions_are_missing_not_zero_or_fabricated_measurements(tmp_path, status, decision):
    result = write_comparison_status(tmp_path, {"status": status})
    assert result["status"] == "not_run" and result["decision"] == decision
    assert result["training_invocations"] == result["gradient_updates"] == result["raw_search_proposals"] == 0
    assert result["synthetic_training_records"] == 0
    assert [condition["families"] for condition in result["conditions"]] == [2, 4, 6]
    for condition in result["conditions"]:
        assert [row["seed"] for row in condition["seeds"]] == [11, 23, 47]
        for row in condition["seeds"]:
            assert row["status"] == "not_run"
            assert row["correct_distinct_per_100"] is row["active_diversity"] is row["best_verified_latency"] is None
    with (tmp_path / "per-seed-results.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 9
    assert all(row["correct_distinct_per_100"] == "" for row in rows)
