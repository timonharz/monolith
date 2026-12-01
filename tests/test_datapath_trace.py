"""Observed RTL witness tests; no compiler/IR interpreter supplies trace values."""
import csv
from pathlib import Path

import pytest

from monolith.corpus_scaling_backend import compile_graph
from monolith.datapath_graphs import design_a, design_b
from monolith.datapath_rewrite import bypass_partial_sum, rewrite_split_sums
from monolith.datapath_trace import run_witness, witness
from monolith.real_eda import discover_toolchain


@pytest.fixture(scope="module")
def traces(tmp_path_factory):
    tools = discover_toolchain()
    if not tools["available"] or not all(tools["tools"].get(name) for name in ("iverilog", "vvp")):
        pytest.skip("Native simulator unavailable")
    root = tmp_path_factory.mktemp("datapath-witness")
    a = design_a()
    c = rewrite_split_sums(a)
    graphs = {"A": a, "B": design_b(), "C": c, "bypass": bypass_partial_sum(c)}
    results = {}
    for name, graph in graphs.items():
        compiled = compile_graph(graph, root/name/"compiler")
        assert compiled["status"] == "complete"
        observed = run_witness(graph, compiled, root/name/"witness")
        results[name] = {"compiled": compiled, "observed": observed}
    return results


def test_fixed_witness_has_independent_expected_answer():
    values = witness()
    assert values["a"][:4] == [1, 2, 3, 4]
    assert values["b"][::4] == [5, 6, 7, 8]
    assert values["expected"] == [70]+[0]*15


def test_original_running_sum_is_observed_at_each_edge(traces):
    result = traces["A"]["observed"]
    assert result["status"] == "pass" and result["observed_latency_cycles"] == 5
    steps = result["rows"][1:5]
    assert [row["pc_before"] for row in steps] == [0, 1, 2, 3]
    assert [row["product_a_before"] for row in steps] == [1, 2, 3, 4]
    assert [row["product_b_before"] for row in steps] == [5, 6, 7, 8]
    assert [row["product_y_before"] for row in steps] == [5, 12, 21, 32]
    assert [row["running_before"] for row in steps] == [0, 5, 17, 38]
    assert [row["sum_y_before"] for row in steps] == [5, 17, 38, 70]
    assert [row["running_after"] for row in steps] == [5, 17, 38, 70]
    assert result["rows"][-1]["c00_after"] == 70


def test_dot_product_groups_are_observed_before_one_storage_edge(traces):
    result = traces["B"]["observed"]
    assert result["status"] == "pass" and result["observed_latency_cycles"] == 2
    compute = result["rows"][1]
    assert [compute[f"product{k}_y_before"] for k in range(4)] == [5, 12, 21, 32]
    assert (compute["pair01_a_before"], compute["pair01_b_before"], compute["pair01_y_before"]) == (12, 5, 17)
    assert (compute["pair23_a_before"], compute["pair23_b_before"], compute["pair23_y_before"]) == (32, 21, 53)
    assert (compute["merge_a_before"], compute["merge_b_before"], compute["merge_y_before"]) == (53, 17, 70)
    assert compute["dot_before"] == 0 and compute["dot_after"] == 70
    assert compute["out_valid_after"] == 0
    assert result["rows"][-1]["out_valid_after"] == 1


def test_rewrite_has_two_useful_stored_partials_then_observed_merge(traces):
    result = traces["C"]["observed"]
    assert result["status"] == "pass" and result["observed_latency_cycles"] == 6
    steps = result["rows"][1:5]
    assert [row["product_y_before"] for row in steps] == [5, 12, 21, 32]
    assert [row["even_after"] for row in steps] == [5, 5, 26, 26]
    assert [row["odd_after"] for row in steps] == [0, 12, 12, 44]
    assert [row["merged_after"] for row in steps] == [0, 0, 0, 0]
    merge = result["rows"][5]
    assert (merge["even_before"], merge["odd_before"]) == (26, 44)
    assert (merge["accumulate_or_merge_a_before"], merge["accumulate_or_merge_b_before"],
            merge["accumulate_or_merge_y_before"]) == (26, 44, 70)
    assert merge["merged_after"] == 70 and merge["out_valid_after"] == 0
    assert result["rows"][-1]["c00_after"] == 70


def test_bypass_still_compiles_but_saved_witness_numerically_fails(traces):
    result = traces["bypass"]["observed"]
    assert result["compiled_and_simulated"]
    assert result["status"] == "mismatch"
    assert result["observed_latency_cycles"] == 6
    assert result["expected_output"] == 70 and result["observed_output"] == 26
    merge = result["rows"][5]
    assert (merge["even_before"], merge["odd_before"]) == (26, 44)
    assert merge["accumulate_or_merge_b_before"] == 0
    assert merge["accumulate_or_merge_y_before"] == merge["merged_after"] == 26
    log = Path(result["simulation"]["log_path"]).read_text()
    assert "WITNESS_MISMATCH expected_c00=70 observed_c00=26" in log
    assert result["simulation"]["tool_invocations"] == 2
    assert Path(result["csv"]).is_file()


def test_exported_trace_contains_observations_and_unsigned_control_flags(traces):
    compiler_hashes = set()
    for name, record in traces.items():
        result = record["observed"]
        compiler_hashes.add(record["compiled"]["compiler_sha256"])
        assert result["formal_proof"] is False
        assert "independent Python" in result["reference"]
        assert result["rows"][0]["in_valid_before"] == 1
        assert result["rows"][0]["in_ready_before"] == 1
        for row in result["rows"]:
            for flag in ("busy_before", "in_valid_before", "in_ready_before", "out_valid_after"):
                assert row[flag] in (0, 1), (name, row, flag)
        assert [row["out_valid_after"] for row in result["rows"]] == [0]*(len(result["rows"])-1)+[1]
        with Path(result["csv"]).open() as stream:
            exported = list(csv.DictReader(stream))
        assert len(exported) == len(result["rows"])
        for actual, row in zip(exported, result["rows"]):
            assert actual == {key: str(value) for key, value in row.items()}
        assert "DPTRACE," in Path(result["simulation"]["log_path"]).read_text()
    assert len(compiler_hashes) == 1
