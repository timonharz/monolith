"""Name correspondence tests run only synthetic text/JSON; no native jobs."""
import copy
import json

import pytest

from monolith.decoder_netlist_aliases import map_netlist_aliases


VERILOG = r'''
module top(a, y);
  input [1:0] a;
  wire [1:0] a;
  output [1:0] y;
  wire [1:0] y;
  wire _0_;
  wire _1_;
  wire [1:0] \partial[0] ;
  INV_X1 _100_ (.A(a[0]), .ZN(_0_));
  INV_X1 _101_ (.A(a[1]), .ZN(_1_));
  assign y = {_1_, _0_};
  assign \partial[0]  = y;
endmodule
'''
MODULE = {
    'ports': {'a': {'direction': 'input', 'bits': [2, 3]},
              'y': {'direction': 'output', 'bits': [4, 5]}},
    'cells': {'$abc$0': {'type': 'INV_X1', 'connections': {'A': [2], 'ZN': [4]}},
              '$abc$1': {'type': 'INV_X1', 'connections': {'A': [3], 'ZN': [5]}}},
    'netnames': {'a': {'bits': [2, 3], 'hide_name': 0},
                 'y': {'bits': [4, 5], 'hide_name': 0},
                 'partial[0]': {'bits': [4, 5], 'hide_name': 0},
                 '$hidden': {'bits': [4], 'hide_name': 1}},
}


def verify(tmp_path, verilog=VERILOG, module=None):
    v, j = tmp_path / 'mapped.v', tmp_path / 'mapped.json'
    v.write_text(verilog)
    j.write_text(json.dumps({'modules': {'top': module or MODULE}}))
    return map_netlist_aliases(v, j, 'top')


def test_verified_correspondence_handles_vector_assigns_and_escaped_aliases(tmp_path):
    result = verify(tmp_path)
    assert result['cells']['_100_']['json_cell'] == '$abc$0'
    assert result['cells']['_100_']['port_bits']['ZN'] == [4]
    assert {'name': 'partial[0]', 'bit_index': 0, 'hide_name': False} in result['bit_aliases']['4']
    assert {'name': '$hidden', 'bit_index': 0, 'hide_name': True} in result['bit_aliases']['4']
    assert result['verification']['status'] == 'verified'
    assert result['verification']['cell_count'] == 2


def test_emission_order_and_cell_types_alone_are_insufficient(tmp_path):
    # Both types still match, but the observed input connectivity does not.
    with pytest.raises(ValueError, match='conflicting JSON bits'):
        verify(tmp_path, VERILOG.replace('.A(a[0])', '.A(a[1])', 1))


def test_original_top_port_bindings_are_required(tmp_path):
    module = copy.deepcopy(MODULE)
    module['ports']['a']['bits'] = [3, 2]
    with pytest.raises(ValueError, match='conflicting JSON bits'):
        verify(tmp_path, module=module)


def test_disconnected_emitted_signals_cannot_share_json_bit(tmp_path):
    module = copy.deepcopy(MODULE)
    module['cells']['$abc$2'] = {'type': 'INV_X1', 'connections': {'A': [2], 'ZN': [4]}}
    verilog = VERILOG.replace('  INV_X1 _100_', '  wire spare;\n  INV_X1 _102_ (.A(a[0]), .ZN(spare));\n  INV_X1 _100_')
    # Keep the proposal order aligned so only the connectivity check rejects it.
    verilog = verilog.replace('  INV_X1 _102_ (.A(a[0]), .ZN(spare));\n', '')
    verilog = verilog.replace('  assign y', '  INV_X1 _102_ (.A(a[0]), .ZN(spare));\n  assign y')
    with pytest.raises(ValueError, match='unconnected emitted wires'):
        verify(tmp_path, verilog, module)


def test_explicit_constant_aliases_are_verified_not_assumed(tmp_path):
    module = copy.deepcopy(MODULE)
    module['cells']['$abc$0']['connections']['A'] = ['0']
    verilog = VERILOG.replace('  wire _0_;', '  wire _0_;\n  wire [1:0] zeros;\n  wire floating;')
    verilog = verilog.replace('.A(a[0])', '.A(zeros[0])').replace('  assign y', "  assign zeros = {2{1'b0}};\n  assign y")
    assert verify(tmp_path, verilog, module)['verification']['status'] == 'verified'
    with pytest.raises(ValueError, match='constant value differs'):
        verify(tmp_path, verilog.replace('.A(zeros[0])', '.A(floating)'), module)


def test_ascending_nonzero_vector_indices_preserve_alias_indices(tmp_path):
    module = copy.deepcopy(MODULE)
    for net in (module['netnames']['a'], module['ports']['a']):
        net.update(offset=4, upto=1)
    verilog = VERILOG.replace('[1:0] a', '[4:5] a').replace('a[0]', 'a[5]').replace('a[1]', 'a[4]')
    result = verify(tmp_path, verilog, module)
    assert {'name': 'a', 'bit_index': 5, 'hide_name': False} in result['bit_aliases']['2']


@pytest.mark.parametrize('edit', [
    lambda text: text.replace('INV_X1 _100_', 'BUF_X1 _100_'),
    lambda text: text.replace('.ZN(_0_)', '.Z(_0_)'),
    lambda text: text.replace('.A(a[0])', '.A(a)'),
    lambda text: text.replace('endmodule', 'always @(a) y = a; endmodule'),
    lambda text: text + '\nmodule surprise(); endmodule',
])
def test_unsupported_or_different_netlists_fail_closed(tmp_path, edit):
    with pytest.raises(ValueError):
        verify(tmp_path, edit(VERILOG))
