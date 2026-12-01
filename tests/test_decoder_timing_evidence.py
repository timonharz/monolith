"""Exact native report extraction is pure and must never launch EDA."""
import json

import pytest

from monolith import decoder_timing_evidence as evidence


UNITS = ' time 1ns\n capacitance 1fF\n'
CAP = '''max capacitance

Pin                                          Limit           Cap         Slack
------------------------------------------------------------------------------
_38673_/ZN                             13.80920029   18.95757484   -5.14837456 (VIOLATED)

_21813_/ZN                             16.02169991   19.38125038   -3.35955119 (VIOLATED)

MONOLITH_TIMING_PHASE electrical_checks_done elapsed_seconds 1.967
'''


def test_electrical_rows_preserve_pins_units_values_and_native_text():
    result = evidence.parse_reports(UNITS + CAP, log_path='/original/tool.log')
    assert len(result['violations']) == 2
    row = result['violations'][0]
    assert row['type'] == 'max_capacitance'
    assert row['pin'] == '_38673_/ZN'
    assert (row['required'], row['actual'], row['slack']) == (13.80920029, 18.95757484, -5.14837456)
    assert (row['unit'], row['unit_scale']) == ('fF', 1.)
    assert row['evidence_file'] == '/original/tool.log'
    assert row['native_text'] == (UNITS + CAP).splitlines()[row['line'] - 1]
    assert not result['unparsed_violated_lines']


def test_electrical_unknown_units_are_explicit():
    row = evidence.parse_reports(CAP)['violations'][0]
    assert row['unit'] is None


def test_max_slew_and_fanout_have_distinct_units():
    result = evidence.parse_reports(UNITS + 'max slew\na/Z 1.0 2.0 -1.0 (VIOLATED)\nmax fanout\nb/Z 20 25 -5 (VIOLATED)\n')
    assert [row['unit'] for row in result['violations']] == ['ns', 'count']


def test_minimum_clock_checks_reorder_actual_and_required_correctly():
    clock = '''                         Required       Actual
Pin                           Width        Width        Slack
ff/CK (high)                    0.1          0.08        -0.02 (VIOLATED)
                                           Min
Pin                          Period       Period        Slack
ff/CK                          0.09          0.10        -0.01 (VIOLATED)
'''
    rows = evidence.parse_reports(UNITS, clock)['violations']
    assert [(row['type'], row['required'], row['actual']) for row in rows] == [
        ('min_pulse_width', .1, .08), ('min_period', .10, .09)]
    assert rows[0]['pin'] == 'ff/CK' and rows[0]['clock_phase'] == 'high'
    assert rows[1]['required_relation'] == 'actual >= required'


@pytest.mark.parametrize('path_type,kind,required,actual,slack', [('max', 'setup', 9.8, 10.1, -.3), ('min', 'hold', .1, .08, -.02)])
def test_setup_hold_preserve_failing_path_excerpt(path_type,kind,required,actual,slack):
    path = f'''Startpoint: first (rising edge-triggered flip-flop clocked by clk)
Endpoint: second (rising edge-triggered flip-flop clocked by clk)
Path Type: {path_type}
 {actual} data arrival time
 {required} data required time
 {-actual} data arrival time
 {slack} slack (VIOLATED)
'''
    rows = evidence.parse_reports(UNITS + path)['violations']
    assert len(rows) == 1
    assert (rows[0]['type'], rows[0]['required'], rows[0]['actual'], rows[0]['slack']) == (kind, required, actual, slack)
    assert rows[0]['pin'] == 'second'
    assert rows[0]['native_text'].startswith('Startpoint: first')


def test_unknown_violated_rows_are_retained_not_dropped():
    line = 'unknown report details (VIOLATED)'
    parsed = evidence.parse_reports(UNITS + line)
    assert not parsed['violations']
    assert parsed['unparsed_violated_lines'][0]['native_text'] == line


def test_attach_mapping_records_only_verified_connectivity():
    rows = [{'pin':'_1_/ZN'}, {'pin':'unknown/X'}]
    aliases = {'cells': {'_1_':{'json_cell':'$abc$original', 'cell_type':'NOR2_X1', 'port_bits':{'ZN':[17]}}},
               'bit_aliases':{'17':[{'name':'surviving_name', 'bit_index':0, 'hide_name':0}]}}
    evidence._attach_mapping(rows, aliases)
    assert rows[0]['mapped_pin']['port_bits'] == [17]
    assert rows[0]['mapped_pin']['surviving_net_aliases'][0]['aliases'][0]['name'] == 'surviving_name'
    assert rows[1]['mapped_pin']['status'] == 'unresolved'


def test_unfinalized_evaluation_is_never_read_or_written_inside(tmp_path):
    design = {'id':'trained/001'}
    directory = tmp_path / 'designs/trained/001/timing'
    directory.mkdir(parents=True)
    (directory / 'tool.log').write_text(UNITS + CAP)
    before = sorted(str(path) for path in tmp_path.rglob('*'))
    assert evidence.extract_design(tmp_path, design)['status'] == 'pending'
    assert sorted(str(path) for path in tmp_path.rglob('*')) == before


def test_pass_report_does_not_require_alias_mapping_or_modify_evaluation(tmp_path):
    directory = tmp_path / 'designs/sequential'
    timing_dir = directory / 'timing'
    timing_dir.mkdir(parents=True)
    log = timing_dir / 'tool.log'
    log.write_text(UNITS)
    record = {'status':'complete', 'artifact_sha256':{'timing/tool.log':evidence._sha(log)},
        'timing':{'log_path':str(log), 'run_dir':str(timing_dir), 'outcome':'pass', 'timing_pass':True,
                  'failure_reasons':[], 'timing_data':{'max_capacitance_violation_count':0}}}
    evaluation = directory / 'evaluation.json'
    evaluation.write_text(json.dumps(record))
    original = evaluation.read_bytes()
    result = evidence.extract_design(tmp_path, {'id':'sequential'})
    assert evaluation.read_bytes() == original
    assert result['json'] == str(tmp_path / 'report-evidence/sequential/violations.json')
    assert result['mapping_status'] == 'not_needed'
    assert result['electrical_counts_agree'] is True


def test_native_hash_changes_are_rejected(tmp_path):
    directory = tmp_path / 'designs/sequential'
    directory.mkdir(parents=True)
    (directory / 'evaluation.json').write_text(json.dumps({'status':'complete', 'artifact_sha256':{'tool.log':'wrong'}}))
    with pytest.raises(ValueError, match='Frozen evaluation artifact changed'):
        evidence.extract_design(tmp_path, {'id':'sequential'})
