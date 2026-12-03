from monolith.nangate45_capacitance_repair import parse_cells, repair_netlist


def test_buffer_nets_are_declared_before_use_with_identical_gate_connectivity(tmp_path):
    source = tmp_path / "source.v"
    source.write_text("""module design(input a, b, output y0, y1);
  wire shared;
  NAND2_X1 _first_ (.A1(shared), .A2(b), .ZN(y0));
  INV_X1 _driver_ (.A(a), .ZN(shared));
  NAND2_X1 _second_ (.A1(shared), .A2(b), .ZN(y1));
endmodule
""")
    log = tmp_path / "sta.log"
    log.write_text("max capacitance\n_driver_/ZN 10.000 18.000 -8.000 (VIOLATED)\n")
    legacy, portable = tmp_path / "v1.v", tmp_path / "v2.v"
    v1 = repair_netlist(source, log, legacy, max_loads_per_buffer=1)
    v2 = repair_netlist(source, log, portable, max_loads_per_buffer=1, declare_before_use=True)
    assert v1["buffer_instances"] == v2["buffer_instances"]
    assert len(v1["buffer_instances"]) == 2
    assert v1["protocol"].endswith("-v1") and v2["protocol"].endswith("-v2")
    before, after = legacy.read_text(), portable.read_text()
    first_load = after.index("NAND2_X1 _first_")
    for branch in v2["buffer_instances"]:
        declaration = "wire " + branch["output_net"] + ";"
        assert after.index(declaration) < first_load
        assert before.index(declaration) > before.index("NAND2_X1 _second_")
    def pins(text):
        return [(c["cell"], c["instance"], c["ports"]) for c in parse_cells(text)]
    assert pins(before) == pins(after)
