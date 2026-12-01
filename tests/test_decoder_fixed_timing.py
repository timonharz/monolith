"""Fixed-target evidence gates; pure fixtures never launch native timing jobs."""
import copy
import json
from pathlib import Path

import pytest

from monolith import decoder_fixed_timing as timing


def complete_phase(tmp_path):
    data = {'status': 'characterized', 'worst_setup_slack_ns': .5, 'worst_hold_slack_ns': .05,
        'register_count': 3, 'clock_pin_count': 3, 'clock_checks_status': 'computed',
        'clock_check_violations': False, 'diagnostics_status': 'computed',
        **{name: 0 for name in timing.ELECTRICAL}}
    for kind in timing.PATH_CLASSES:
        data[kind + '_path_count'] = 0
    data.update(register_to_register_path_count=1, register_to_register_setup_slack_ns=.5,
                register_to_register_data_delay_ns=9.4,
                register_to_register_startpoint='first/CK', register_to_register_endpoint='second/D')
    return {'status': 'complete', 'timed_out': False, 'returncode': 0,
            'timing_data': data, 'log_path': str(tmp_path / 'tool.log'), 'run_dir': str(tmp_path)}


def test_fixed_target_pass_never_derives_or_relaxes_period(tmp_path):
    phase = complete_phase(tmp_path)
    result = timing.classify_timing(phase, 10.)
    assert result['timing_pass'] is True and result['outcome'] == 'pass'
    assert result['target_period_ns'] == 10.
    assert 'operating_period_ns' not in result['metrics']
    phase['timing_data']['worst_setup_slack_ns'] = -0.5
    result = timing.classify_timing(phase, 10.)
    assert result['timing_pass'] is False and result['outcome'] == 'fail'
    assert result['failure_reasons'][0]['code'] == 'setup_violation'


def test_resolved_constraints_can_be_frozen_and_reused_without_coverage_changes():
    settings = timing.resolve_constraints()
    assert timing.resolve_constraints(settings) == settings
    with pytest.raises(ValueError, match='cannot change'):
        timing.resolve_constraints({**settings, 'path_classes': ['register_to_register']})


@pytest.mark.parametrize('change,code', [
    ({'worst_hold_slack_ns': -.01}, 'hold_violation'),
    ({'clock_check_violations': True}, 'clock_check_violation'),
    ({'max_capacitance_violation_count': 7}, 'max_capacitance_violation_count'),
    ({'max_slew_violation_count': 3}, 'max_slew_violation_count'),
])
def test_measured_failures_remain_explicit(tmp_path, change, code):
    phase = complete_phase(tmp_path)
    phase['timing_data'].update(change)
    result = timing.classify_timing(phase, 10.)
    assert result['outcome'] == 'fail' and result['timing_pass'] is False
    assert code in [reason['code'] for reason in result['failure_reasons']]


@pytest.mark.parametrize('key,value', [
    ('worst_setup_slack_ns', 'not_computed'), ('worst_hold_slack_ns', float('nan')),
    ('clock_check_violations', None), ('register_to_register_endpoint', None),
    ('max_fanout_violation_count', 'not_computed'), ('diagnostics_status', 'not_computed'),
])
def test_missing_checks_are_unknown_never_pass(tmp_path, key, value):
    phase = complete_phase(tmp_path)
    phase['timing_data'][key] = value
    result = timing.classify_timing(phase, 10.)
    assert result['timing_pass'] is None and result['outcome'] == 'tool_error'
    assert result['failure_reasons'][-1]['code'] == 'incomplete_diagnostics'


def test_electrical_early_rejection_does_not_claim_uncomputed_setup_pass(tmp_path):
    phase = complete_phase(tmp_path)
    phase['timing_data'] = {'status': 'design_rule_violations', 'max_capacitance_violation_count': 12,
        'worst_setup_slack_ns': 'not_computed', 'worst_hold_slack_ns': 'not_computed',
        'clock_check_violations': None}
    result = timing.classify_timing(phase, 10.)
    assert result['outcome'] == 'fail' and result['timing_pass'] is False
    assert result['metrics']['setup_slack_ns'] is None
    assert result['failure_reasons'][0]['count'] == 12


@pytest.mark.parametrize('status,expected', [('timeout', 'timeout'), ('failed', 'tool_error')])
def test_native_failure_overrides_partial_success_metrics(tmp_path, status, expected):
    phase = complete_phase(tmp_path)
    phase['status'] = status
    result = timing.classify_timing(phase, 10.)
    assert result['outcome'] == expected and result['timing_pass'] is None


def test_unsupported_clock_coverage_is_not_a_measured_timing_failure(tmp_path):
    phase = complete_phase(tmp_path)
    phase['timing_data']['status'] = 'unsupported_derived_or_missing_clock'
    result = timing.classify_timing(phase, 10.)
    assert result['outcome'] == 'unsupported' and result['timing_pass'] is None


def test_script_only_omits_minimum_period_search(tmp_path):
    lib = tmp_path / 'fixture.lib'
    lib.write_text('cell (DFF) { ff (q, qn) { } }')
    constraints = timing.resolve_constraints()
    base = timing.sequential._script(tmp_path / 'mapped.v', 'top', lib, constraints)
    script = timing.fixed_script(tmp_path / 'mapped.v', 'top', lib, constraints)
    assert 'sta::find_clk_min_period' in base and 'sta::find_clk_min_period' not in script
    assert 'report_check_types -min_pulse_width -min_period' in script
    assert 'set_clock_uncertainty -hold' in script and 'set_clock_uncertainty -setup' in script
    assert 'check_setup -verbose' in script and 'unsupported_derived_or_missing_clock' in script
    assert 'report_checks -path_delay min_max' in script
    for name in ('setup_metric', 'hold_metric', 'electrical_checks'):
        assert f'monolith_phase $stream {name}_start $started' in script
    for kind in timing.PATH_CLASSES:
        assert 'monolith_path $stream ' + kind in script


@pytest.mark.parametrize('options', [
    {'clock_period_ns': float('inf')}, {'hold_uncertainty_ns': -1},
    {'clock_port': 'clk;exec'}, {'reset_port': 'clk'}, {'input_min_delay_ns': 1},
    {'reset_inactive_value': True}, {'unknown': 3},
])
def test_invalid_constraints_reject_before_tool_invocation(options):
    with pytest.raises(ValueError):
        timing.resolve_constraints(options)


def test_mocked_single_job_saves_exact_failure_report(tmp_path, monkeypatch):
    netlist, lib = tmp_path / 'mapped.v', tmp_path / 'fixture.lib'
    netlist.write_text('module top; endmodule')
    lib.write_text('cell (DFF) { ff (q, qn) { } }')
    monkeypatch.setattr(timing, 'discover_opensta', lambda *_: {'available': True, 'executable': 'fake-sta'})
    calls = []
    def job(directory, specification, commands, script, outputs, timeout, resume, filelists):
        calls.append((specification, commands))
        directory.mkdir()
        log = directory / 'tool.log'
        log.write_text('Pin Required Actual Slack\nreg/D 0.100 0.300 -0.200 (VIOLATED)\n')
        (directory / 'timing-data.txt').write_text('max_slew_violation_count 1\nstatus design_rule_violations\n')
        for name,text in filelists.items():
            (directory/name).write_text(text)
        return {'status': 'complete', 'timed_out': False, 'returncode': 0, 'run_dir': str(directory),
            'input_digest': 'mock', 'log_path': str(log), 'output_sha256': {},
            'reused': False, 'new_tool_invocations': 1, 'tool_invocations': 1}
    monkeypatch.setattr(timing, '_job', job)
    result = timing.run_fixed_timing(netlist, 'top', lib, tmp_path / 'timing')
    assert len(calls) == 1 and result['timing_pass'] is False
    assert result['new_tool_invocations'] == 1
    details = json.loads(Path(result['failure_details']).read_text())
    assert 'reg/D 0.100 0.300 -0.200' in details['native_report_verbatim']
    assert result['constraints']['clock_period_ns'] == 10.
