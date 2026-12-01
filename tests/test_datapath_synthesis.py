"""Mapped structural evidence fixtures, never training or arithmetic oracles."""
import json

import pytest

from monolith.datapath_synthesis import _groups, inspect_mapped_dependencies


LIBERTY = '''library(test) {
cell(DFF) { ff("IQ", "IQN") { next_state:"D"; clocked_on:"CK"; }
 pin(CK){ direction:input; } pin(D){ direction:input; }
 pin(Q){ direction:output; function:"IQ"; } }
cell(OR) { pin(A){direction:input;} pin(B){direction:input;}
 pin(Y){direction:output;function:"A|B";} }
cell(INV) { pin(A){direction:input;} pin(Y){direction:output;function:"!A";} }
}'''


def fixture(tmp_path):
    graph = {"banks": [{"id": name, "width": 1, "depth": 1} for name in ["E", "O", "C"]],
             "units": [{"id": "merge", "kind": "add"}]}
    compiled = {"top": "top", "source_to_rtl_banks": {"E": "bank_0", "O": "bank_1", "C": "bank_2"},
                "source_to_rtl_units": {"merge": "unit_0"}}
    cells = {
        "E_ff": {"type": "DFF", "connections": {"CK": [2], "D": [40], "Q": [10]}},
        "O_ff": {"type": "DFF", "connections": {"CK": [2], "D": [41], "Q": [11]}},
        "C_ff": {"type": "DFF", "connections": {"CK": [2], "D": [30], "Q": [12]}},
        "E_hold": {"type": "OR", "connections": {"A": [10], "B": [20], "Y": [40]}},
        "O_hold": {"type": "OR", "connections": {"A": [11], "B": [21], "Y": [41]}},
        "merge": {"type": "OR", "connections": {"A": [10], "B": [11], "Y": [30]}},
    }
    mapped = {"modules": {"top": {"ports": {"clk": {"direction": "input", "bits": [2]},
        "a": {"direction": "input", "bits": [20]}, "b": {"direction": "input", "bits": [21]}},
        "cells": cells, "netnames": {"bank_0[0]": {"bits": [10]}, "bank_1[0]": {"bits": [11]},
                                    "bank_2[0]": {"bits": [12]}, "unit_0_y": {"bits": [30]}}}}}
    library, netlist = tmp_path/"test.lib", tmp_path/"mapped.json"
    library.write_text(LIBERTY)
    netlist.write_text(json.dumps(mapped))
    return graph, compiled, mapped, library, netlist


def requirements():
    return {"feedback": ["E", "O"], "distinct": [["E", "O"]],
            "dependencies": [{"from": "E", "to": "C"}, {"from": "O", "to": "C"}],
            "only_sources": [{"to": "C", "allowed": ["E", "O"]}], "no_extra_storage": True}


def test_two_state_sets_reach_final_register_without_crossing_a_register(tmp_path):
    graph, compiled, _, library, netlist = fixture(tmp_path)
    report = inspect_mapped_dependencies(graph, compiled, netlist, liberty=library, requirements=requirements())
    assert report["status"] == "pass"
    assert report["slots"]["C[0]"]["upstream_source_slots_at_D"] == ["E[0]", "O[0]"]
    assert report["total_mapped_register_cells"] == 3
    assert report["units"]["merge"]["upstream_source_slots"] == ["E[0]", "O[0]"]
    assert "Hold muxes" in report["checks"][0]["limitation"]
    assert not report["preservation_attributes_added"]


def test_bypassed_branch_does_not_receive_false_preservation_pass(tmp_path):
    graph, compiled, mapped, library, netlist = fixture(tmp_path)
    mapped["modules"]["top"]["cells"]["merge"]["connections"]["B"] = ["0"]
    netlist.write_text(json.dumps(mapped))
    report = inspect_mapped_dependencies(graph, compiled, netlist, liberty=library, requirements=requirements())
    assert report["status"] == "fail"
    failures = [check for check in report["checks"] if not check["pass"]]
    assert failures == [{"kind": "combinational_register_dependency", "from": "O", "to": "C",
                         "source_register_cells_in_D_cone": [], "pass": False}]


def test_register_alias_and_missing_name_are_not_distinct_storage(tmp_path):
    graph, compiled, mapped, library, netlist = fixture(tmp_path)
    mapped["modules"]["top"]["netnames"]["bank_1[0]"]["bits"] = [10]
    netlist.write_text(json.dumps(mapped))
    report = inspect_mapped_dependencies(graph, compiled, netlist, liberty=library,
                                         requirements={"distinct": [["E", "O"]]})
    assert report["status"] == "fail"
    assert report["checks"][0]["shared_register_cells"] == ["E_ff"]
    del mapped["modules"]["top"]["netnames"]["bank_1[0]"]
    netlist.write_text(json.dumps(mapped))
    report = inspect_mapped_dependencies(graph, compiled, netlist, liberty=library,
                                         requirements={"distinct": [["E", "O"]]})
    assert report["status"] == "fail"
    assert not report["slots"]["O[0]"]["netname_survives"]


def test_unary_inversion_is_still_the_same_register_and_unknown_cells_fail(tmp_path):
    graph, compiled, mapped, library, netlist = fixture(tmp_path)
    mapped["modules"]["top"]["cells"]["E_inv"] = {"type": "INV", "connections": {"A": [10], "Y": [50]}}
    mapped["modules"]["top"]["netnames"]["bank_0[0]"]["bits"] = [50]
    netlist.write_text(json.dumps(mapped))
    report = inspect_mapped_dependencies(graph, compiled, netlist, liberty=library, requirements=requirements())
    assert report["status"] == "pass"
    assert report["slots"]["E[0]"]["register_cells"] == ["E_ff"]
    mapped["modules"]["top"]["cells"]["E_inv"]["type"] = "UNKNOWN"
    netlist.write_text(json.dumps(mapped))
    with pytest.raises(ValueError, match="Unresolved mapped cell"):
        inspect_mapped_dependencies(graph, compiled, netlist, liberty=library)


def test_liberty_strings_with_line_continuations_and_comment_braces():
    source = 'cell(a) { /* } */ table:"a { \\\n b }"; pin(A) {direction:input;} }'
    cells = list(_groups(source, "cell"))
    assert len(cells) == 1
    assert list(_groups(cells[0][1], "pin")) == [("A", "direction:input;")]
