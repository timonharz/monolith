"""One fixed-clock OpenSTA check, isolated from the main campaign's Fmax flow.

The shared sequential timing harness supplies constraints and coverage checks.
This wrapper removes only its unrequested minimum-period search, executes one
STA job at the declared target, and never repairs hardware or relaxes the clock.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re

from . import architecture_timing as sequential
from .real_eda import _digest, _finish, _identifier, _job, _sha
from .real_timing import discover_opensta


VERSION = 'decoder-fixed-target-sta-v1'
DEFAULT_CONSTRAINTS = {
    'clock_port': 'clk', 'reset_port': 'rst', 'reset_inactive_value': 0,
    'clock_period_ns': 10.0, 'input_delay_ns': .2, 'input_min_delay_ns': .05,
    'output_delay_ns': .2, 'output_min_delay_ns': 0., 'input_slew_ns': .05,
    'clock_slew_ns': .05, 'output_load_ff': 5., 'setup_uncertainty_ns': .1,
    'hold_uncertainty_ns': .02, 'wire_load_model': '5K_hvratio_1_1',
}
PATH_CLASSES = ('register_to_register', 'input_to_register', 'register_to_output', 'input_to_output')
ELECTRICAL = ('max_slew_violation_count', 'max_capacitance_violation_count', 'max_fanout_violation_count')
CONSTRAINT_METADATA = {
    'clock_model': 'single direct ideal rising-edge clock, 50% duty cycle',
    'reset_model': 'reset held at declared inactive value; asynchronous controls verified against Liberty; no reset transition/recovery timing claim',
    'path_classes': list(PATH_CLASSES), 'extracted_parasitics': False, 'physical_clock_tree': False,
}


def resolve_constraints(overrides=None):
    supplied = dict(overrides or {})
    for key, expected in CONSTRAINT_METADATA.items():
        if key in supplied and supplied.pop(key) != expected:
            raise ValueError(f'Fixed timing coverage/model cannot change: {key}')
    unknown = set(supplied) - set(DEFAULT_CONSTRAINTS)
    if unknown:
        raise ValueError(f'Unsupported fixed timing constraints: {sorted(unknown)}')
    values = {**DEFAULT_CONSTRAINTS, **supplied}
    values['clock_port'] = _identifier(values['clock_port'])
    if values['reset_port'] is not None:
        values['reset_port'] = _identifier(values['reset_port'])
        if values['reset_port'] == values['clock_port']:
            raise ValueError('Reset and clock must be distinct')
    if type(values['reset_inactive_value']) is not int or values['reset_inactive_value'] not in (0, 1):
        raise ValueError('reset_inactive_value must be integer zero or one')
    for key, default in DEFAULT_CONSTRAINTS.items():
        if isinstance(default, float):
            values[key] = sequential._finite(key, values[key], positive=key in (
                'clock_period_ns', 'input_slew_ns', 'clock_slew_ns', 'output_load_ff'))
    if values['input_min_delay_ns'] > values['input_delay_ns'] or values['output_min_delay_ns'] > values['output_delay_ns']:
        raise ValueError('Minimum external delay must not exceed maximum external delay')
    if not isinstance(values['wire_load_model'], str) or not values['wire_load_model']:
        raise ValueError('An explicit wireload model is required')
    values.update(CONSTRAINT_METADATA)
    return values


def fixed_script(netlist, top, liberty, constraints):
    """Keep the base harness byte-for-byte except its minimum-period search."""
    original = sequential._script(netlist, top, liberty, constraints)
    pattern = (r'    monolith_phase \$stream minimum_period_start \$started\n'
               r'.*?    monolith_phase \$stream minimum_period_done \$started\n')
    removed = re.findall(pattern, original, flags=re.S)
    if len(removed) != 1 or removed[0].count('sta::find_clk_min_period') != 1:
        raise ValueError('Shared timing harness changed; fixed-target adaptation needs review')
    script = original.replace(removed[0], '    puts $stream "minimum_period_search_status not_requested_fixed_target"\n')
    metric = '    puts $stream "opensta_min_period_ns [expr {$opensta_min_period * 1e9}]"\n'
    if script.count(metric) != 1:
        raise ValueError('Shared minimum-period emission changed')
    script = script.replace(metric, '')
    if 'sta::find_clk_min_period' in script or '$opensta_min_period' in script:
        raise ValueError('Minimum-period search unexpectedly remains')
    return script


def _parse_data(directory):
    path = directory / 'timing-data.txt'
    data = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            fields = line.split(maxsplit=1)
            if len(fields) != 2:
                continue
            key, value = fields
            try:
                data[key] = float(value)
            except ValueError:
                data[key] = value
    clock = directory / 'clock-checks.txt'
    data['clock_check_violations'] = 'VIOLATED' in clock.read_text() if clock.is_file() else None
    return data


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def classify_timing(phase, target_period_ns):
    """Classify only measured target-clock evidence; missing checks never pass."""
    data = phase.get('timing_data', {})
    reasons = []
    metrics = {'target_period_ns': target_period_ns,
               'setup_slack_ns': data.get('worst_setup_slack_ns') if _number(data.get('worst_setup_slack_ns')) else None,
               'hold_slack_ns': data.get('worst_hold_slack_ns') if _number(data.get('worst_hold_slack_ns')) else None,
               **{key: data.get(key) if _number(data.get(key)) else None for key in ELECTRICAL}}
    def reason(code, message, **details):
        reasons.append({'code': code, 'message': message, **details})
    for key in ELECTRICAL:
        value = data.get(key)
        if _number(value) and value > 0:
            reason(key, f'{int(value)} {key.replace("_", " ")}', count=value,
                   evidence=phase.get('log_path'))
    for key, code in (('worst_setup_slack_ns', 'setup_violation'), ('worst_hold_slack_ns', 'hold_violation')):
        value = data.get(key)
        if _number(value) and value < -sequential.SLACK_TOLERANCE_NS:
            reason(code, f'{key}={value:.12g}ns at the fixed {target_period_ns:g}ns target',
                   slack_ns=value, tolerance_ns=sequential.SLACK_TOLERANCE_NS)
    if data.get('clock_check_violations') is True:
        reason('clock_check_violation', 'OpenSTA reports a minimum-pulse-width or minimum-period violation',
               evidence=str(Path(phase.get('run_dir', '')) / 'clock-checks.txt'))
    status = data.get('status')
    if phase.get('timed_out') or phase.get('status') == 'timeout':
        reason('tool_timeout', 'OpenSTA exceeded the frozen wall-clock budget; incomplete checks cannot pass',
               returncode=phase.get('returncode'))
        outcome, passed = 'timeout', None
    elif phase.get('status') != 'complete':
        reason('tool_error', 'OpenSTA did not complete successfully', returncode=phase.get('returncode'),
               missing_outputs=phase.get('missing_outputs', []), evidence=phase.get('log_path'))
        outcome, passed = 'tool_error', None
    elif isinstance(status, str) and (status.startswith('unsupported_') or status in ('no_registers', 'no_data_ports', 'no_timing_paths')):
        reason(status, f'Shared timing harness cannot certify this design: {status}')
        outcome, passed = 'unsupported', None
    elif status == 'design_rule_violations' and reasons:
        outcome, passed = 'fail', False
    elif status != 'characterized':
        reason('incomplete_characterization', f'No complete target timing characterization: {status!r}')
        outcome, passed = 'tool_error', None
    else:
        required = ['worst_setup_slack_ns', 'worst_hold_slack_ns', 'register_count', 'clock_pin_count', *ELECTRICAL]
        incomplete = [key for key in required if not _number(data.get(key))]
        for path in PATH_CLASSES:
            count_key = path + '_path_count'
            count = data.get(count_key)
            if not _number(count) or count < 0:
                incomplete.append(count_key)
            elif count > 0:
                for suffix in ('setup_slack_ns', 'data_delay_ns'):
                    if not _number(data.get(path + '_' + suffix)):
                        incomplete.append(path + '_' + suffix)
                for suffix in ('startpoint', 'endpoint'):
                    if not isinstance(data.get(path + '_' + suffix), str) or not data[path + '_' + suffix]:
                        incomplete.append(path + '_' + suffix)
        if data.get('diagnostics_status') != 'computed':
            incomplete.append('diagnostics_status')
        if data.get('clock_checks_status') != 'computed' or not isinstance(data.get('clock_check_violations'), bool):
            incomplete.append('clock_checks_status')
        if incomplete:
            reason('incomplete_diagnostics', 'Missing/nonfinite timing evidence prevents a pass', fields=sorted(set(incomplete)))
            outcome, passed = 'tool_error', None
        elif data['register_count'] <= 0 or data['clock_pin_count'] != data['register_count']:
            reason('inconsistent_clock_coverage', 'Positive register count and equal directly-clocked pin count required')
            outcome, passed = 'unsupported', None
        elif any(data[key] < 0 for key in ELECTRICAL):
            reason('invalid_violation_count', 'Electrical violation counts cannot be negative')
            outcome, passed = 'tool_error', None
        elif reasons:
            outcome, passed = 'fail', False
        else:
            outcome, passed = 'pass', True
    return {'outcome': outcome, 'timing_pass': passed, 'failure_reasons': reasons, 'metrics': metrics,
            'measurement_status': 'fixed_target_' + outcome, 'target_period_ns': target_period_ns}


def run_fixed_timing(mapped_verilog, top, liberty, directory, *, constraints=None, executable=None,
                     timeout=180, resume=True, **explicit_options):
    """Run one target-clock job. All constraints are common explicit inputs."""
    overlap = set(constraints or {}) & set(explicit_options)
    if overlap:
        raise ValueError(f'Timing options supplied twice: {sorted(overlap)}')
    settings = resolve_constraints({**(constraints or {}), **explicit_options})
    timeout = sequential._finite('timeout', timeout, positive=True)
    top = _identifier(top)
    netlist, library, directory = Path(mapped_verilog).resolve(), Path(liberty).resolve(), Path(directory).resolve()
    for path in (netlist, library):
        if not path.is_file():
            raise FileNotFoundError(path)
    tool = discover_opensta(executable)
    if not tool['available']:
        raise RuntimeError('Native OpenSTA is unavailable')
    script = fixed_script(netlist, top, library, settings)
    specification = {'kind': 'fixed_target_sequential_timing', 'version': VERSION, 'top': top,
        'mapped_verilog': str(netlist), 'mapped_verilog_sha256': _sha(netlist),
        'liberty': str(library), 'liberty_sha256': _sha(library), 'constraints': settings,
        'toolchain': tool, 'wrapper_sha256': _sha(__file__),
        'base_harness_sha256': _sha(sequential.__file__),
        'adaptation': 'Remove only unrequested minimum-period search and its emitted Fmax metric. Retain fixed-target setup, hold, clock coverage, electrical and pulse/period checks.'}
    phase = _job(directory, specification,
        [[tool['executable'], '-no_splash', '-no_init', '-exit', str(directory / 'timing.tcl')]],
        '', ['timing-data.txt'], timeout, resume, filelists={'timing.tcl': script})
    phase['timing_data'] = _parse_data(directory)
    for name in ('constraints.sdc', 'clock-checks.txt'):
        if (directory / name).is_file():
            phase['output_sha256'][name] = _sha(directory / name)
    classified = classify_timing(phase, settings['clock_period_ns'])
    # The complete native report preserves exact violating pins/nets, limits,
    # observed values and slack. Do not guess these from the numerical counts.
    log = Path(phase['log_path']).read_text() if Path(phase['log_path']).is_file() else ''
    details = {'failure_reasons': classified['failure_reasons'], 'outcome': classified['outcome'],
        'native_timing_status': phase['timing_data'].get('status'), 'native_job_status': phase['status'],
        'native_log': phase['log_path'], 'native_report_verbatim': log,
        'clock_checks_verbatim': (directory / 'clock-checks.txt').read_text() if (directory / 'clock-checks.txt').is_file() else None,
        'uncomputed_diagnostics': [key for key,value in phase['timing_data'].items() if value == 'not_computed']}
    details_path = directory / 'failure-details.json'
    content = json.dumps(details, indent=2, sort_keys=True, allow_nan=False) + '\n'
    if details_path.exists() and details_path.read_text() != content:
        raise ValueError('Retained fixed-target failure details changed')
    if not details_path.exists():
        details_path.write_text(content)
    phase['output_sha256']['failure-details.json'] = _sha(details_path)
    return _finish(phase, **classified, constraints=settings, constraints_digest=_digest(settings),
        fixed_timing_version=VERSION, failure_details=str(details_path),
        scope='Single common-clock pre-layout Nangate/Liberty estimate; no Fmax search, period relaxation, physical timing or reset-transition claim.')
