"""Pure probe-selection tests; synthetic CSV rows are test inputs, not evidence."""
import copy
import csv

import pytest

from monolith.corpus_scaling_backend import validate_graph
from monolith.decoder_candidate_trace import prepare_observation, summarize_witness


def fixture():
    def ref(bank, addr=0):
        return {"bank": bank, "addr": addr}
    banks = [{"id": name, "width": 8, "depth": 16, "read_ports": 4, "write_ports": 1,
              "tensor": name, "tensor_indices": {str(i): i for i in range(16)}} for name in "AB"]
    banks += [{"id": name, "width": 32, "depth": depth, "read_ports": 2, "write_ports": 1, "init": 0}
              for name, depth in (("P", 2), ("C", 16))]
    units = [{"id": "m", "kind": "mul", "width": 32, "input_widths": {"a": 8, "b": 8}},
             {"id": "s", "kind": "add", "width": 32, "input_widths": {"a": 32, "b": 32}}]
    cycles = []
    for k in range(4):
        cycles.append({"bindings": {"m": {"a": ref("A", k), "b": ref("B", 4*k)},
            "s": {"a": ref("P", k//2) if k % 2 else {"const": 0, "width": 32}, "b": {"unit": "m"}}},
            "writes": [{"bank": "P", "addr": k//2, "value": {"unit": "s"}}]})
    cycles.append({"bindings": {"s": {"a": ref("P"), "b": ref("P", 1)}},
                   "writes": [{"bank": "C", "addr": 0, "value": {"unit": "s"}}]})
    # Same hardware and register used after C00 was saved: this is not ancestry.
    cycles.append({"bindings": {"m": {"a": ref("A", 4), "b": ref("B", 1)}},
                   "writes": [{"bank": "P", "addr": 0, "value": {"unit": "m"}}]})
    graph = {"schema": "corpus-scaling-scheduled-v1", "size": 4, "banks": banks,
             "units": units, "cycles": cycles, "outputs": [ref("C", i) for i in range(16)]}
    assert validate_graph(graph)["valid"]
    return graph


def synthetic_witness(graph, tmp_path):
    observation = graph["observation"]
    compiled = {"source_to_rtl_banks": {b["id"]: f"rtl_bank{index}" for index, b in enumerate(graph["banks"])},
                "source_to_rtl_units": {u["id"]: f"rtl_unit{index}" for index, u in enumerate(graph["units"])}}
    # Fixed test-only rows. The production summarizer must never recompute them.
    snapshots = [(0, 0, 0), (5, 0, 0), (17, 0, 0), (17, 21, 0), (17, 53, 0), (17, 53, 70), (99, 53, 70)]
    rows = []
    for cycle in range(6):
        row = {"edge": cycle+1, "pc_before": cycle, "busy_before": 1,
               "out_valid_after": 0, "c00_after": 0}
        for category in ("products", "combinations"):
            for label, name in observation[category].items():
                values = ([1, 2, 3, 4, 0, 9], [5, 6, 7, 8, 0, 11], [5, 12, 21, 32, 0, 99]) if name == "m" else (
                    [0, 5, 0, 21, 17, 0], [5, 12, 21, 32, 53, 0], [5, 17, 21, 53, 70, 0])
                for port, value in zip(("a", "b", "y"), values):
                    row[f"{label}_{port}_before"] = value[cycle]
        for label, ref in observation["registers"].items():
            for when, state in (("before", snapshots[cycle]), ("after", snapshots[cycle+1])):
                if ref["bank"] == "P":
                    value = state[ref["addr"]]
                elif ref["bank"] == "C":
                    value = state[2]
                elif ref["bank"] == "A":
                    value = ref["addr"]+1
                else:
                    value = ref["addr"]//4+5
                row[f"{label}_{when}"] = value
        rows.append(row)
    published = {key: 0 for key in rows[0]}
    published.update(edge=7, pc_before=6, busy_before=1, out_valid_after=1, c00_after=70)
    rows.append(published)
    path = tmp_path/"synthetic_test_rows.csv"
    def save():
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    save()
    return compiled, {"csv": str(path), "rows": rows, "observation": observation,
                      "status": "pass", "registers_only": False}, save


def test_backward_slice_preserves_prior_writes_and_excludes_later_reuse():
    original = fixture()
    before = copy.deepcopy(original)
    graph, audit = prepare_observation(original)
    assert original == before
    assert audit["contributing_cycles"] == [0, 1, 2, 3, 4]
    assert len(audit["events"]) == 14  # Four products, five additions, five stores.
    assert [e["k"] for e in audit["events"] if e["kind"] == "mul"] == [0, 1, 2, 3]
    second = next(e for e in audit["events"] if e["id"] == "unit:1:s")
    assert second["sources"]["a"]["event"] == "write:0:0"
    final = next(e for e in audit["events"] if e["id"] == "unit:4:s")
    assert final["sources"]["a"]["event"] == "write:1:0"
    assert final["sources"]["b"]["event"] == "write:3:0"
    assert all(ref.get("addr") != 4 for ref in graph["observation"]["registers"].values() if ref["bank"] == "A")
    assert graph["cycles"] == original["cycles"]


def test_summary_reads_observed_values_and_storage_names(tmp_path):
    graph, _ = prepare_observation(fixture())
    compiled, witness, _ = synthetic_witness(graph, tmp_path)
    result = summarize_witness(graph, compiled, witness)
    assert [e["observed_result"] for e in result["products"]] == [5, 12, 21, 32]
    assert [e["observed_after"] for e in result["stores"]] == [5, 17, 21, 53, 70]
    assert result["combinations"][-1]["observed_operands"] == {"a": 17, "b": 53}
    assert result["combinations"][-1]["operand_storage"]["a"]["rtl_register"] == "rtl_bank2[0]"
    assert result["output"]["observed_value"] == 70
    assert all(e["cycle"] != 5 for e in result["events"])
    assert result["products"][0]["edge"] == result["combinations"][0]["edge"] == result["stores"][0]["edge"]


def test_no_interpreter_fills_or_corrects_measured_values(tmp_path):
    graph, _ = prepare_observation(fixture())
    compiled, witness, save = synthetic_witness(graph, tmp_path)
    label = next(iter(graph["observation"]["products"]))
    witness["rows"][0][label+"_y_before"] = -2147483648
    save()
    assert summarize_witness(graph, compiled, witness)["products"][0]["observed_result"] == -2147483648
    witness["rows"][0][label+"_y_before"] = "x"
    save()
    with pytest.raises(ValueError, match="Missing/unknown"):
        summarize_witness(graph, compiled, witness)


def test_missing_duplicate_and_inactive_cycle_rows_fail(tmp_path):
    graph, _ = prepare_observation(fixture())
    compiled, witness, save = synthetic_witness(graph, tmp_path)
    witness["rows"][0]["busy_before"] = 0
    save()
    with pytest.raises(ValueError, match="exactly one active"):
        summarize_witness(graph, compiled, witness)
    witness["rows"][0]["busy_before"] = 1
    witness["rows"].insert(0, copy.deepcopy(witness["rows"][0]))
    save()
    with pytest.raises(ValueError, match="exactly one active"):
        summarize_witness(graph, compiled, witness)


def test_resource_names_and_list_order_do_not_define_k():
    graph = fixture()
    mapping = {item["id"]: f"punctuation/[resource]{index}" for index, item in enumerate(graph["banks"]+graph["units"])}
    for bank in graph["banks"]:
        bank["id"] = mapping[bank["id"]]
    for unit in graph["units"]:
        unit["id"] = mapping[unit["id"]]
    def rename(ref):
        for field in ("bank", "unit"):
            if field in ref:
                ref[field] = mapping[ref[field]]
    for step in graph["cycles"]:
        step["bindings"] = {mapping[name]: operands for name, operands in step["bindings"].items()}
        for operands in step["bindings"].values():
            for ref in operands.values():
                rename(ref)
        for write in step["writes"]:
            rename(write)
            rename(write["value"])
    for ref in graph["outputs"]:
        rename(ref)
    graph["units"].reverse()
    _, audit = prepare_observation(graph)
    assert [e["k"] for e in audit["events"] if e["kind"] == "mul"] == [0, 1, 2, 3]
    assert all(label.startswith("probe_") for label in audit["observation"]["products"])


def test_sext_is_rejected_without_inventing_a_probe():
    graph = fixture()
    graph["units"][0].update(kind="sext", input_widths={"a": 8})
    for step in graph["cycles"]:
        if "m" in step["bindings"]:
            del step["bindings"]["m"]["b"]
    with pytest.raises(ValueError, match="sext"):
        prepare_observation(graph)


def test_duplicate_product_use_is_not_four_distinct_products():
    graph = fixture()
    graph["cycles"][4]["bindings"]["s"]["b"] = {"bank": "P", "addr": 0}
    with pytest.raises(ValueError, match="exactly one use"):
        prepare_observation(graph)
