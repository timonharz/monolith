import copy

import pytest

from monolith.rtl_graph import (
    assign_family_splits, audit_split_leakage, cell_semantics,
    extract_training_views, extract_yosys_graph, module_fingerprint,
    restore_yosys_json, views_isomorphic, modules_isomorphic,
)


def provenance(family="ibex", design="alu"):
    return {"family": family, "source_id": family, "design_id": family + "__" + design,
            "split_group": family, "commit": "0" * 40, "authentic_source": True,
            "augmentation": False, "source_files": [{"path": f"{family}/{design}.v", "sha256": family+design}]}


def cell(kind, inputs, outputs, parameters=None):
    return {"type": kind, "parameters": parameters or {}, "attributes": {"src": "fixture.v:1"},
            "connections": {**inputs, **outputs},
            "port_directions": {**{p: "input" for p in inputs}, **{p: "output" for p in outputs}}}


def sample():
    return {"creator": "fixture Yosys JSON (test-only, not corpus)", "future_root": {"retain": True},
            "modules": {"top": {"attributes": {"top": "1", "src": "fixture.v:1"},
              "ports": {"a": {"direction": "input", "bits": [2, 3]},
                        "b": {"direction": "input", "bits": [4, 5]},
                        "y": {"direction": "output", "bits": [8, 9]}},
              "cells": {"add": cell("$add", {"A": [2, 3], "B": [4, 5]}, {"Y": [6, 7]}, {"Y_WIDTH": "10"}),
                        "invert": cell("$not", {"A": [6, 7]}, {"Y": [8, 9]})},
              "netnames": {"middle": {"bits": [6, 7], "attributes": {"src": "fixture.v:2"}}},
              "future_module": ["retained"]}}}


def test_lossless_roundtrip_preserves_hierarchy_and_unknown_fields():
    raw = sample()
    raw["modules"]["outer"] = {"ports": {"a": {"direction": "input", "bits": [2, 3]},
                                             "y": {"direction": "output", "bits": [4, 5]}},
                                  "cells": {"u": {"type": "top", "parameters": {},
                                                   "connections": {"a": [2, 3], "b": ["0", "0"], "y": [4, 5]}}}}
    graph = extract_yosys_graph(raw, provenance(), top="outer")
    assert restore_yosys_json(graph) == raw
    assert graph["hierarchy"] == [{"parent_module": "outer", "instance": "u", "child_module": "top",
                                   "parameters": {}, "connections": raw["modules"]["outer"]["cells"]["u"]["connections"], "attributes": {}}]
    node = graph["modules"]["outer"]["graph"]["nodes"][0]
    assert node["module_reference"] == "top"
    assert node["ports"]["a"]["direction"] == "input"
    assert node["ports"]["y"]["width"] == 2
    assert graph["labels"] == {}


def test_port_bit_connectivity_and_source_names_are_exact():
    graph = extract_yosys_graph(sample(), provenance())
    views = extract_training_views(graph)
    assert len(views) == 1
    view = views[0]
    assert view["source_cells"] == ["add", "invert"]
    assert view["nodes"][0]["source_cell"] == "add"
    assert view["edges"] == [{"src": 0, "dst": 1, "src_port": "Y", "dst_port": "A", "kind": "data", "width": 2,
                               "bit_pairs": [{"net": "wire:6", "src_index": 0, "dst_index": 0},
                                             {"net": "wire:7", "src_index": 1, "dst_index": 1}]}]
    assert len(view["boundary"]["inputs"]) == 4
    assert len(view["boundary"]["outputs"]) == 2
    assert view["independent_architecture"] is False
    assert view["labels"] == {}


def test_sequential_feedback_is_not_forced_into_a_dag():
    raw = {"modules": {"counter": {"ports": {"clk": {"direction": "input", "bits": [2]},
                                                       "q": {"direction": "output", "bits": [3]}},
             "cells": {"ff": cell("$dff", {"CLK": [2], "D": [4]}, {"Q": [3]}, {"CLK_POLARITY": "1"}),
                       "not": cell("$not", {"A": [3]}, {"Y": [4]})}, "netnames": {"q": {"bits": [3], "attributes": {"init": "0"}}}}}}
    graph = extract_yosys_graph(raw, provenance())
    view = extract_training_views(graph)[0]
    assert {(e["src"], e["dst"]) for e in view["edges"]} == {(0, 1), (1, 0)}
    assert view["nodes"][0]["sequential"] is True
    assert view["nodes"][0]["ports"]["CLK"]["role"] == "clock"
    assert next(n for n in view["nets"] if n["bit"] == 3)["initial_values"] == ["0"]
    assert view["trainable"] is True


def test_unknown_blackbox_direction_is_visible_and_not_repaired():
    raw = {"modules": {"top": {"cells": {"u": {"type": "unknown_mac", "connections": {"I": [2], "O": [3]}}}}}}
    graph = extract_yosys_graph(raw, provenance())
    assert graph["modules"]["top"]["graph"]["diagnostics"]
    view = extract_training_views(graph)[0]
    assert not view["trainable"]
    assert view["nodes"][0]["semantic_class"] == "opaque"
    assert view["nodes"][0]["ports"]["I"]["direction"] == "unknown"
    assert not view["edges"]


def renumber(raw):
    raw = copy.deepcopy(raw)
    module = raw["modules"].pop("top")
    raw["modules"]["renamed"] = module
    module["cells"] = {"z": module["cells"]["add"], "a": module["cells"]["invert"]}
    for p in module["ports"].values():
        p["bits"] = [v+100 if isinstance(v, int) else v for v in p["bits"]]
    for c in module["cells"].values():
        c["connections"] = {p: [v+100 if isinstance(v, int) else v for v in bits] for p, bits in c["connections"].items()}
    for n in module["netnames"].values():
        n["bits"] = [v+100 if isinstance(v, int) else v for v in n["bits"]]
    return raw


def test_identity_ignores_cell_names_and_signal_numbers_but_not_bit_order():
    a = extract_yosys_graph(sample(), provenance())
    b = extract_yosys_graph(renumber(sample()), provenance("serv"))
    av, bv = extract_training_views(a)[0], extract_training_views(b)[0]
    assert av["attributed_fingerprint"] == bv["attributed_fingerprint"]
    assert views_isomorphic(av, bv)
    assert module_fingerprint(a, "top") == module_fingerprint(b, "renamed")
    raw = sample()
    raw["modules"]["top"]["cells"]["invert"]["connections"]["A"] = [7, 6]
    cv = extract_training_views(extract_yosys_graph(raw, provenance()))[0]
    assert not views_isomorphic(av, cv)


def test_refinement_collision_cannot_replace_exact_bit_connectivity_matching(monkeypatch):
    import networkx as nx
    from monolith import rtl_graph
    raw = sample()
    first = extract_training_views(extract_yosys_graph(raw, provenance()))[0]
    renamed = extract_training_views(extract_yosys_graph(renumber(raw), provenance("serv")))[0]
    raw["modules"]["top"]["cells"]["invert"]["connections"]["A"] = [7, 6]
    changed = extract_training_views(extract_yosys_graph(raw, provenance()))[0]
    # Deliberately destroy every refinement distinction: VF2 must still match
    # the real node/edge labels and reject the altered bus bit correspondence.
    monkeypatch.setattr(rtl_graph, "_refine_isomorphism_nodes",
                        lambda graph: nx.set_node_attributes(graph, ("collision",), "_iso_colors"))
    assert views_isomorphic(first, renamed)
    assert not views_isomorphic(first, changed)


def test_wide_bus_permutation_preserves_identity_but_bit_crossing_does_not():
    width = 64
    raw = {"modules": {"top": {"cells": {
        "add": cell("$add", {"A": list(range(100, 100+width)), "B": ["0"]*width},
                    {"Y": list(range(200, 200+width))}),
        "invert": cell("$not", {"A": list(range(200, 200+width))},
                       {"Y": list(range(300, 300+width))})}, "ports": {}, "netnames": {}}}}
    original = extract_training_views(extract_yosys_graph(raw, provenance()))[0]
    renamed = extract_training_views(extract_yosys_graph(renumber(raw), provenance("serv")))[0]
    assert views_isomorphic(original, renamed)
    raw["modules"]["top"]["cells"]["invert"]["connections"]["A"][:2] = [201, 200]
    crossed = extract_training_views(extract_yosys_graph(raw, provenance()))[0]
    assert not views_isomorphic(original, crossed)


def test_wire_renumbering_is_proved_without_search_or_refinement(monkeypatch):
    from monolith import rtl_graph
    raw = sample()
    renamed = renumber(raw)
    module = renamed["modules"]["renamed"]
    module["cells"] = {"add": module["cells"]["z"], "invert": module["cells"]["a"]}
    first = extract_training_views(extract_yosys_graph(raw, provenance()))[0]
    second = extract_training_views(extract_yosys_graph(renamed, provenance("serv")))[0]
    def forbidden(*args, **kwargs):
        raise AssertionError("An exact pin-incidence bijection needs no graph search")
    monkeypatch.setattr(rtl_graph, "_prepare_isomorphism", forbidden)
    assert views_isomorphic(first, second)


def test_symmetric_branches_and_long_chain_are_proved_after_cell_permutation(monkeypatch):
    import networkx as nx
    cells = {"ff": cell("$dff", {"CLK": [2], "D": [3, 4]}, {"Q": [5, 6]})}
    for index in range(10):
        cells[f"comparison_{index:02}"] = cell("$logic_not", {"A": [5, 6]}, {"Y": [100+index]})
    for index in range(8):
        cells[f"mux_{index:02}"] = cell("$mux", {"A": ["0"] if index == 0 else [200+index-1],
                                                  "B": [300+index], "S": [100+index]}, {"Y": [200+index]})
    raw = {"modules": {"top": {"ports": {}, "cells": cells, "netnames": {}}}}
    renamed = copy.deepcopy(raw)
    renamed["modules"]["top"]["cells"] = {f"permuted_{len(cells)-i:03}": value
                                              for i, value in enumerate(cells.values())}
    first = extract_training_views(extract_yosys_graph(raw, provenance()))[0]
    second = extract_training_views(extract_yosys_graph(renamed, provenance("serv")))[0]
    def forbidden(*args, **kwargs):
        raise AssertionError("Stable colors and exact cell/pin/net mapping should prove this symmetry")
    monkeypatch.setattr(nx, "is_isomorphic", forbidden)
    assert views_isomorphic(first, second)


def test_constants_repeated_bits_and_signed_parameters_affect_identity():
    raw = sample()
    raw["modules"]["top"]["cells"]["add"]["connections"]["B"] = ["0", "1"]
    original = extract_training_views(extract_yosys_graph(raw, provenance()))[0]
    assert len(original["boundary"]["constants"]) == 2
    raw["modules"]["top"]["cells"]["add"]["connections"]["B"] = ["1", "0"]
    changed = extract_training_views(extract_yosys_graph(raw, provenance()))[0]
    assert not views_isomorphic(original, changed)
    raw = sample()
    raw["modules"]["top"]["cells"]["add"]["parameters"]["A_SIGNED"] = "1"
    signed = extract_training_views(extract_yosys_graph(raw, provenance()))[0]
    unsigned = extract_training_views(extract_yosys_graph(sample(), provenance()))[0]
    assert not views_isomorphic(signed, unsigned)
    assert views_isomorphic(signed, unsigned, attributed=False)


def test_bounded_views_preserve_boundary_and_are_deterministic():
    graph = extract_yosys_graph(sample(), provenance())
    first = extract_training_views(graph, max_cells=1)
    assert first == extract_training_views(graph, max_cells=1)
    assert len(first) == 2
    assert all(len(view["nodes"]) == 1 and not view["edges"] for view in first)
    assert all(view["boundary"]["inputs"] and view["boundary"]["outputs"] for view in first)


def test_family_splits_stratify_shared_motifs_without_throwing_them_away():
    a = extract_training_views(extract_yosys_graph(sample(), provenance("ibex")))
    b = extract_training_views(extract_yosys_graph(renumber(sample()), provenance("serv")))
    records = assign_family_splits(a+b, train_families=["ibex"], validation_families=["serv"], test_families=[])
    assert len(records) == 2
    assert records[1]["overlap_to_train"] is True
    audit = audit_split_leakage(records)
    assert audit["passed"]
    assert audit["heldout_views_seen_in_training"] == 1
    assert audit["possible_duplicate_parent_modules"]


def test_parent_or_source_file_cannot_leak_across_splits():
    view = extract_training_views(extract_yosys_graph(sample(), provenance()))[0]
    train, test = copy.deepcopy(view), copy.deepcopy(view)
    train["split"], test["split"] = "train", "test"
    with pytest.raises(ValueError, match="split leakage"):
        audit_split_leakage([train, test])
    test["provenance"] = provenance("aes")
    test["provenance"]["source_files"] = train["provenance"]["source_files"]
    with pytest.raises(ValueError, match="source_file_hash"):
        audit_split_leakage([train, test])


def test_unverified_augmented_input_is_not_relabelled_authentic():
    p = provenance()
    p["augmentation"] = True
    graph = extract_yosys_graph(sample(), p)
    assert not graph["authentic_source"]
    assert extract_training_views(graph)[0]["sample_kind"] == "rtl_view_unverified_or_augmented"
    with pytest.raises(ValueError, match="provenance requires"):
        extract_yosys_graph(sample(), {})


def test_control_roles_do_not_guess_function_from_arbitrary_module_names():
    assert cell_semantics("$add")["semantic_class"] == "arithmetic"
    assert cell_semantics("my_clk_gate")["semantic_class"] == "opaque"
    raw = sample()
    raw["modules"]["top"]["cells"]["add"]["connections"]["A"] = [True]
    with pytest.raises(ValueError, match="signal bit"):
        extract_yosys_graph(raw, provenance())


def test_hierarchical_identity_includes_child_definition_and_exact_audit():
    raw = sample()
    raw["modules"]["wrapper"] = {"ports": copy.deepcopy(raw["modules"]["top"]["ports"]),
                                   "cells": {"child": {"type": "top", "parameters": {},
                                                        "connections": {"a": [2, 3], "b": [4, 5], "y": [8, 9]}}}}
    first = extract_yosys_graph(raw, provenance("ibex"))
    renamed = copy.deepcopy(raw)
    renamed["modules"]["renamed_child"] = renamed["modules"].pop("top")
    renamed["modules"]["wrapper"]["cells"]["child"]["type"] = "renamed_child"
    second = extract_yosys_graph(renamed, provenance("serv"))
    assert module_fingerprint(first, "wrapper") == module_fingerprint(second, "wrapper")
    assert modules_isomorphic(first, "wrapper", second, "wrapper")
    rows = assign_family_splits(extract_training_views(first)+extract_training_views(second),
                                train_families=["ibex"], validation_families=["serv"], test_families=[])
    audit = audit_split_leakage(rows, parent_graphs=[first, second])
    assert audit["passed"]
    assert audit["exact_attributed_module_overlap"]
    assert not audit["parent_module_overlap_requires_exact_verification"]
    renamed["modules"]["renamed_child"]["cells"]["invert"]["type"] = "$neg"
    third = extract_yosys_graph(renamed, provenance("aes"))
    assert not modules_isomorphic(first, "wrapper", third, "wrapper")
    assert module_fingerprint(first, "wrapper") != module_fingerprint(third, "wrapper")


def test_complete_single_cell_modules_survive_minimum_context_size():
    raw = {"modules": {"buffer": {"cells": {"u": cell("$not", {"A": [2]}, {"Y": [3]})}}}}
    view = extract_training_views(extract_yosys_graph(raw, provenance()), min_cells=2)[0]
    assert view["complete_module"]
    assert view["below_min_cells_complete_module"]
    assert view["trainable"]


def test_debug_and_verification_cells_are_preserved_but_not_hardware_samples():
    raw = {"modules": {"metadata_only": {"cells": {"scope": cell("$scopeinfo", {}, {})}},
                       "real": {"cells": {"scope": cell("$scopeinfo", {}, {}),
                                           "inverter": cell("$not", {"A": [2]}, {"Y": [3]})}}}}
    graph = extract_yosys_graph(raw, provenance())
    assert restore_yosys_json(graph) == raw
    assert graph["counts"]["verification_or_metadata_cells"] == 2
    views = extract_training_views(graph, min_cells=2)
    assert len(views) == 1 and views[0]["source_cells"] == ["inverter"]
    assert views[0]["complete_hardware_module"] and not views[0]["complete_module"]
