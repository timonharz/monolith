import json

import pytest

from monolith.nangate45_capacitance_repair import repair_netlist, _max_capacitance_violations


def test_capacitance_parser_ignores_slew_rows_and_deduplicates_driver_pins():
    log = """max slew
_driver_/ZN 0.100 0.120 -0.020 (VIOLATED)

max capacitance
_driver_/ZN 10.000 18.000 -8.000 (VIOLATED)
_driver_/ZN 10.000 19.000 -9.000 (VIOLATED)

max fanout
_other_/ZN 20 25 -5 (VIOLATED)
"""
    rows = _max_capacitance_violations(log)
    assert len(rows) == 1
    assert rows[0].group("instance", "pin", "limit", "cap") == (
        "_driver_", "ZN", "10.000", "19.000")


def test_repair_splits_only_the_max_capacitance_net(tmp_path):
    netlist = tmp_path / "mapped.v"
    netlist.write_text("""module test(a, b);
  input a, b;
  wire shared, y0, y1;
  INV_X1 _driver_ (.A(a), .ZN(shared));
  NAND2_X1 _load0_ (.A1(shared), .A2(b), .ZN(y0));
  NAND2_X1 _load1_ (.A1(shared), .A2(b), .ZN(y1));
endmodule
""")
    log = tmp_path / "opensta.log"
    log.write_text("""max slew
_driver_/ZN 0.100 0.120 -0.020 (VIOLATED)

max capacitance
_driver_/ZN 10.000 18.000 -8.000 (VIOLATED)

max fanout
""")
    output = tmp_path / "mapped-buffered.v"

    receipt = repair_netlist(netlist, log, output)

    assert receipt["buffer_count"] == 1
    repaired = output.read_text()
    assert ".A1(shared)" not in repaired
    assert "BUF_X1 _MONOLITH_CAPBUF_0_ (.A(shared), .Z(_MONOLITH_CAPBUF_NET_0_));" in repaired
    assert repaired.count(".A1(_MONOLITH_CAPBUF_NET_0_)") == 2
    saved = json.loads(output.with_suffix(output.suffix + ".repair.json").read_text())
    assert saved["output_netlist_sha256"] == receipt["output_netlist_sha256"]


def test_repair_terminates_escaped_verilog_net_identifiers(tmp_path):
    netlist = tmp_path / "mapped.v"
    netlist.write_text("""module test(a, y0, y1);
  input a;
  output y0, y1;
  wire \\core.state [4], y0, y1;
  INV_X1 _driver_ (.A(a), .ZN(\\core.state [4] ));
  NAND2_X1 _load0_ (.A1(\\core.state [4] ), .A2(a), .ZN(y0));
  NAND2_X1 _load1_ (.A1(\\core.state [4] ), .A2(a), .ZN(y1));
endmodule
""")
    log = tmp_path / "opensta.log"
    log.write_text("""max capacitance
_driver_/ZN 10.000 18.000 -8.000 (VIOLATED)
""")

    output = tmp_path / "mapped-buffered.v"
    receipt = repair_netlist(netlist, log, output)

    assert receipt["buffer_count"] == 1
    repaired = output.read_text()
    assert ".A(\\core.state [4] )," in repaired
    assert "_load0_ (.A1(_MONOLITH_CAPBUF_NET_0_)" in repaired


def test_slew_only_violation_does_not_trigger_capacitance_repair(tmp_path):
    netlist = tmp_path / "mapped.v"
    netlist.write_text("module test; endmodule\n")
    log = tmp_path / "opensta.log"
    log.write_text("max slew\n_driver_/ZN 0.100 0.120 -0.020 (VIOLATED)\n")

    with pytest.raises(ValueError, match="max-capacitance violation rows"):
        repair_netlist(netlist, log, tmp_path / "mapped-buffered.v")
