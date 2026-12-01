"""Physical comparison gating and isolation checks, without native EDA jobs."""
import json
from pathlib import Path
import sys
from types import ModuleType

import pytest

from monolith import decoder_physical_evaluation as evaluation


def protocol():
    return {
        'version': 'test-physical', 'scope': 'mocked25-design evaluation',
        'fixed_clock_period_ns': 10., 'mapped_area_cap': 40000.,
        'liberty': 'frozen.lib', 'toolchain': {'root': 'frozen-tools'},
        'opensta': {'executable': 'frozen-sta'},
        'mapping': {'frontend': 'slang', 'driving_cell': 'BUF_X1', 'output_load_ff': 5.},
        'timing': {'clock_period_ns': 10., 'input_delay_ns': .2, 'output_delay_ns': .2},
        'verification': {'seed': 110170, 'samples': 128, 'max_cycles': 1024},
        'timeouts_seconds': {'verification': 120, 'synthesis': 300, 'timing': 300},
    }


def verified(status='pass', latency=69, interval=71):
    return {'status': status, 'metrics': {
        'latency_cycles': [latency, latency], 'latency_cycles_min': latency,
        'latency_cycles_max': latency, 'latency_cycles_mean': float(latency),
        'output_accept_intervals_cycles': [interval, interval],
        'completed_transactions': 275, 'accepted_transactions': 277,
        'reset_aborted_transactions': 2}, 'test_case_count': 136,
        'measured_performance_valid': status == 'pass'}


def completed_record():
    return {'id': 'trained/001', 'method': 'trained', 'attempt': 1, 'seed': 110100,
        'record_path': '/frozen/evaluation.json',
        'verification': verified(), 'mapped_verification': verified(),
        'synthesis': {'status': 'complete', 'metrics': {'cell_area_library_units': 32000.},
                      'log_path': '/frozen/synthesis/tool.log'},
        'timing': {'timing_pass': True, 'outcome': 'pass', 'failure_reasons': [],
                   'target_period_ns': 10., 'log_path': '/frozen/timing/tool.log',
                   'failure_details': '/frozen/timing/failure-details.json'},
        'trace': {'status': 'pass', 'summary_path': '/frozen/trace/summary.json'}}


@pytest.mark.parametrize(('outcome', 'timing_pass'), [
    ('fail', False), ('timeout', None), ('tool_error', None), ('unsupported', None),
])
def test_unclosed_or_unknown_timing_never_gets_execution_time(outcome, timing_pass):
    row = completed_record()
    reason = {'code': outcome, 'message': 'Exact retained timing failure'}
    row['timing'].update(outcome=outcome, timing_pass=timing_pass, failure_reasons=[reason])
    result = evaluation.summarize_design(row, protocol())
    assert result['timing_pass'] is timing_pass
    assert result['timing_outcome'] == outcome
    assert result['timing_failure_reasons'] == [reason]
    assert result['estimated_execution_time_ns'] is None
    assert result['eligible_under_all_constraints'] is False
    assert result['mapped_area'] == 32000.


@pytest.mark.parametrize('field', ['verification', 'mapped_verification'])
def test_functional_failure_cannot_receive_execution_time(field):
    row = completed_record()
    row[field]['status'] = 'fail'
    result = evaluation.summarize_design(row, protocol())
    assert result['timing_pass'] is True
    assert result['functional_pass'] is False
    assert result['estimated_execution_time_ns'] is None
    assert result['eligible_under_all_constraints'] is False


def test_fixed_target_uses_observed_cycles_and_exact_failure_details_path():
    row = completed_record()
    row['claimed_compiler_latency_cycles'] = 1
    row['timing']['metrics'] = {'operating_period_ns': 1.2, 'estimated_min_period_ns': 1.1}
    result = evaluation.summarize_design(row, protocol())
    assert result['cycles_per_transaction'] == 69
    assert result['initiation_interval_cycles'] == 71
    assert result['estimated_execution_time_ns'] == 690.
    assert result['eligible_under_all_constraints'] is True
    assert result['evidence']['timing_failure_details'] == '/frozen/timing/failure-details.json'


@pytest.mark.parametrize(('latency', 'interval'), [(70, 71), (69, 72)])
def test_mapped_cycle_mismatch_prevents_a_combined_execution_claim(latency, interval):
    row = completed_record()
    row['mapped_verification'] = verified(latency=latency, interval=interval)
    result = evaluation.summarize_design(row, protocol())
    assert result['estimated_execution_time_ns'] is None
    assert result['eligible_under_all_constraints'] is False


def test_area_failure_is_separate_from_fixed_target_timing_pass():
    row = completed_record()
    row['synthesis']['metrics']['cell_area_library_units'] = 50001.
    result = evaluation.summarize_design(row, protocol())
    assert result['timing_pass'] is True
    assert result['area_pass'] is False
    assert '50001' in result['area_failure_reason'] and '40000' in result['area_failure_reason']
    # The frozen policy permits a timing-qualified estimate outside the area
    # budget, while clearly excluding that design from overall eligibility.
    assert result['estimated_execution_time_ns'] == 690.
    assert result['eligible_under_all_constraints'] is False


def setup_design(tmp_path, monkeypatch, *, area=32000., timing_pass=True,
                 synthesis_status='complete', reference=False):
    root = tmp_path / 'isolated-evaluation'
    root.mkdir()
    protected = tmp_path / 'main-campaign'
    protected.mkdir()
    rtl = protected / 'frozen.sv'
    rtl.write_text('module frozen; endmodule\n')
    artifact_path = protected / 'artifact.json'
    artifact_path.write_text(json.dumps({'rtl_files': [str(rtl)], 'top': 'frozen'}))
    graph_path = protected / 'scheduled-graph.json'
    graph_path.write_text('{}\n')
    identifier = 'sequential' if reference else 'trained/001'
    design = {'id': identifier, 'method': 'sequential' if reference else 'trained',
        'attempt': None if reference else 1, 'seed': None if reference else 110100,
        'artifact_path': str(artifact_path), 'graph_path': None if reference else str(graph_path),
        'rtl_sha256': evaluation.sha(rtl)}
    calls = []

    def verification(files, top, size, directory, **kwargs):
        directory = Path(directory)
        assert directory.is_relative_to(root)
        directory.mkdir(parents=True)
        (directory / 'retained-verification.txt').write_text('independent pass\n')
        calls.append(('verification', list(files), top, size, directory, kwargs))
        return verified()

    def synthesis(files, top, directory, **kwargs):
        directory = Path(directory)
        assert directory.is_relative_to(root)
        directory.mkdir(parents=True)
        mapped = directory / 'mapped.v'
        mapped.write_text('module frozen; endmodule\n')
        calls.append(('synthesis', list(files), top, directory, kwargs))
        return {'status': synthesis_status, 'mapped_verilog': str(mapped),
            'metrics': {'cell_area_library_units': area}, 'measurement_error': 'mapping failed' if synthesis_status != 'complete' else None}

    def timing(netlist, top, liberty, directory, **kwargs):
        directory = Path(directory)
        assert directory.is_relative_to(root)
        directory.mkdir(parents=True)
        log = directory / 'tool.log'
        log.write_text('fixed10ns check\n')
        calls.append(('timing', netlist, top, liberty, directory, kwargs))
        return {'timing_pass': timing_pass, 'outcome': 'pass' if timing_pass else 'fail',
                'failure_reasons': [] if timing_pass else [{'code': 'hold_violation', 'slack_ns': -.1}],
                'log_path': str(log), 'failure_details': str(directory / 'failure-details.json')}

    def trace(*args, **kwargs):
        directory = Path(args[-1])
        assert directory.is_relative_to(root)
        directory.mkdir(parents=True)
        (directory / 'trace.csv').write_text('edge,observed\n1,70\n')
        calls.append(('trace', directory, kwargs))
        return {'status': 'pass', 'summary_path': str(directory / 'summary.json')}

    monkeypatch.setattr(evaluation, 'verify_rtl', verification)
    monkeypatch.setattr(evaluation, 'synthesize_architecture', synthesis)
    monkeypatch.setattr(evaluation, 'run_fixed_timing', timing)
    for name, function in [('decoder_parallel_trace', 'run_parallel_witness'),
                           ('decoder_reference_trace', 'run_reference_witness')]:
        module = ModuleType('monolith.' + name)
        setattr(module, function, trace)
        monkeypatch.setitem(sys.modules, 'monolith.' + name, module)
    before = {str(p): evaluation.sha(p) for p in protected.rglob('*') if p.is_file()}
    return root, protected, design, calls, before


def test_over_area_design_still_gets_sta_mapped_verification_and_trace(tmp_path, monkeypatch):
    root, protected, design, calls, before = setup_design(tmp_path, monkeypatch, area=50001.)
    result = evaluation.evaluate_design(design, root, protocol(), root / 'cells.v')
    assert [c[0] for c in calls] == ['verification', 'synthesis', 'timing', 'verification', 'trace']
    assert result['summary']['area_pass'] is False
    assert result['summary']['timing_pass'] is True
    assert result['summary']['eligible_under_all_constraints'] is False
    assert result['summary']['trace_status'] == 'pass'
    assert calls[2][-1]['constraints']['clock_period_ns'] == 10.
    assert calls[1][-1]['driving_cell'] == 'BUF_X1' and calls[1][-1]['output_load_ff'] == 5.
    assert {str(p): evaluation.sha(p) for p in protected.rglob('*') if p.is_file()} == before


@pytest.mark.parametrize('reference', [False, True])
def test_timing_failure_does_not_skip_functional_check_or_trace(tmp_path, monkeypatch, reference):
    root, _, design, calls, _ = setup_design(tmp_path, monkeypatch, timing_pass=False, reference=reference)
    result = evaluation.evaluate_design(design, root, protocol(), root / 'cells.v')
    assert [c[0] for c in calls] == ['verification', 'synthesis', 'timing', 'verification', 'trace']
    assert result['summary']['estimated_execution_time_ns'] is None
    assert result['summary']['cycles_per_transaction'] == 69
    assert result['summary']['trace_status'] == 'pass'


def test_sta_exception_still_retains_mapped_verification_and_trace(tmp_path, monkeypatch):
    root, _, design, calls, _ = setup_design(tmp_path, monkeypatch)

    def fail(*_args, **_kwargs):
        raise RuntimeError('STA launch failed with exact retained reason')

    monkeypatch.setattr(evaluation, 'run_fixed_timing', fail)
    result = evaluation.evaluate_design(design, root, protocol(), root / 'cells.v')
    assert [c[0] for c in calls] == ['verification', 'synthesis', 'verification', 'trace']
    assert result['status'] == 'error'
    assert result['mapped_verification']['status'] == 'pass'
    assert result['summary']['trace_status'] == 'pass'
    assert result['summary']['estimated_execution_time_ns'] is None
    assert 'STA launch failed' in str(result['summary']['timing_failure_reasons'])


def test_synthesis_failure_is_retained_and_original_rtl_still_traced(tmp_path, monkeypatch):
    root, _, design, calls, _ = setup_design(tmp_path, monkeypatch, synthesis_status='failed')
    result = evaluation.evaluate_design(design, root, protocol(), root / 'cells.v')
    assert [c[0] for c in calls] == ['verification', 'synthesis', 'trace']
    summary = result['summary']
    assert summary['mapped_area'] is None and summary['timing_pass'] is None
    assert summary['estimated_execution_time_ns'] is None
    assert 'mapping failed' in str(summary['timing_failure_reasons'])
    assert summary['trace_status'] == 'pass'


def test_retained_artifact_tampering_rejected_without_new_jobs(tmp_path, monkeypatch):
    root, _, design, calls, _ = setup_design(tmp_path, monkeypatch)
    first = evaluation.evaluate_design(design, root, protocol(), root / 'cells.v')
    assert evaluation.evaluate_design(design, root, protocol(), root / 'cells.v') == first
    assert len(calls) == 5
    mapped = root / 'designs/trained/001/synthesis/mapped.v'
    mapped.write_text('changed mapping\n')
    with pytest.raises(ValueError, match='artifact changed'):
        evaluation.evaluate_design(design, root, protocol(), root / 'cells.v')
    assert len(calls) == 5


def test_all25_designs_remain_in_comparison_despite_failures(tmp_path, monkeypatch):
    p = protocol()
    p['designs'] = [{'id': 'sequential', 'method': 'sequential'}] + [
        {'id': f'{method}/{index:03d}', 'method': method}
        for index in range(1, 9) for method in evaluation.METHODS]
    evaluation.write(tmp_path / 'protocol.json', p)
    monkeypatch.setattr(evaluation, '_audit', lambda *_: None)
    monkeypatch.setattr(evaluation, '_cell_models', lambda *_: (tmp_path / 'cells.v', {'status': 'complete'}))
    seen = []

    def evaluate(design, root, supplied, cells):
        assert supplied == p
        seen.append(design['id'])
        return {'summary': {**design, 'timing_pass': None if design['id'].endswith('003') else False,
                            'estimated_execution_time_ns': None}}

    monkeypatch.setattr(evaluation, 'evaluate_design', evaluate)
    result = evaluation.run(tmp_path)
    assert seen == [d['id'] for d in p['designs']]
    assert result['design_count'] == 25 and len(result['results']) == 25
    assert result['new_proposals'] == 0 and result['hardware_repairs'] == []
    assert result['main_campaign_modified'] is False
