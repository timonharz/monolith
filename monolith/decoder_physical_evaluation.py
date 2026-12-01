"""Frozen 24-candidate plus sequential-reference implementation experiment.

No proposals are generated, changed, repaired or selected. This run owns its
input copies, mapping/verification/timing caches and journals, separately from
the main architecture campaign.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import shutil

from .architecture_eda import synthesize_architecture
from .architecture_verification import verify_rtl
from .decoder_fixed_timing import run_fixed_timing
from .decoder_integration import frozen, journal, sha, write
from .real_eda import _job, _quote, discover_toolchain
from .real_timing import default_liberty, discover_opensta


METHODS = ('trained', 'untrained', 'uniform')


def _copy(source, target):
    source, target = Path(source), Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    before = sha(source)
    shutil.copyfile(source, target)
    if sha(source) != before or sha(target) != before:
        raise ValueError(f'Input changed during freeze: {source}')
    return before


def freeze_experiment(root):
    root = Path(root).resolve()
    if root.exists():
        raise ValueError('Use a new evaluation directory; existing experiments are never overwritten')
    source = Path('runs/monolith-decoder-comparison').resolve()
    manifest = json.loads((source / 'artifact-manifest.json').read_text())
    for name, digest in manifest['files'].items():
        if sha(source / name) != digest:
            raise ValueError(f'Frozen 24-candidate experiment changed: {name}')
    campaign = json.loads((source / 'campaign-result.json').read_text())
    if len(campaign['attempts']) != 24 or any(row['status'] != 'correct' for row in campaign['attempts']):
        raise ValueError('Expected exactly the 24 previously correct frozen candidates')
    budget_path = Path('runs/monolith-corpus-scaling/protocol.json').resolve()
    hardware = json.loads(budget_path.read_text())['hardware']
    reference = Path('runs/monolith-v0.3/architecture-baselines/N4/sequential').resolve()
    baseline = json.loads((reference / 'baseline.json').read_text())
    for name, digest in baseline['artifact_sha256'].items():
        if sha(reference / name) != digest:
            raise ValueError('Sequential reference changed')
    for record in baseline['source_files']:
        if sha(record['path']) != record['sha256']:
            raise ValueError('Sequential upstream source changed')
    root.mkdir(parents=True)
    lineage = root / 'inputs/lineage'
    for name in ('artifact-manifest.json', 'campaign-result.json', 'protocol.json', 'datapath-comparison.json'):
        _copy(source / name, lineage / name)
    _copy(budget_path, lineage / 'inherited-hardware-protocol.json')
    designs = []
    for row in campaign['attempts']:
        identifier = f"{row['method']}/{row['attempt']:03d}"
        old, new = Path(row['directory']), root / 'inputs' / identifier
        for name in ('raw-decisions.json', 'legacy-graph.json', 'scheduled-graph.json', 'compiler-actions.json', 'attempt.json'):
            _copy(old / name, new / name)
        for name in ('architecture.sv', 'compile.json', 'graph.json'):
            _copy(old / 'compiled' / name, new / 'compiled' / name)
        artifact = json.loads((new / 'compiled/compile.json').read_text())
        artifact.update(rtl_files=[str(new / 'compiled/architecture.sv')], rtl_path=str(new / 'compiled/architecture.sv'))
        write(new / 'artifact.json', artifact)
        designs.append({'id': identifier, 'method': row['method'], 'attempt': row['attempt'], 'seed': row['seed'],
            'artifact_path': str(new / 'artifact.json'), 'graph_path': str(new / 'scheduled-graph.json'),
            'source_attempt': str(old), 'rtl_sha256': sha(new / 'compiled/architecture.sv')})
    seq = root / 'inputs/sequential'
    for name in ('baseline.json', 'design.sv', 'adapter.sv', 'UPSTREAM_LICENSE'):
        _copy(reference / name, seq / name)
    seq_artifact = {**baseline, 'files': [str(seq / 'design.sv')], 'rtl_files': [str(seq / 'design.sv')],
                    'rtl_path': str(seq / 'design.sv'), 'status': 'complete'}
    write(seq / 'artifact.json', seq_artifact)
    designs = [{'id': 'sequential', 'method': 'sequential', 'attempt': None, 'seed': None,
        'artifact_path': str(seq / 'artifact.json'), 'graph_path': None,
        'source_reference': str(reference), 'rtl_sha256': sha(seq / 'design.sv')}] + designs
    package = root / 'audit/runtime/monolith'
    package.mkdir(parents=True)
    for name in ('decoder_fixed_timing.py', 'decoder_parallel_trace.py', 'decoder_reference_trace.py'):
        if not Path(__file__).with_name(name).exists():
            raise ValueError(f'Missing implementation before freeze: {name}')
    runtime = {}
    for path in sorted(Path(__file__).parent.glob('*.py')):
        target = package / path.name
        runtime[str(target)] = _copy(path, target)
    write(root / 'audit/runtime-manifest.json', runtime)
    inputs = {str(p.relative_to(root)): sha(p) for p in sorted((root / 'inputs').rglob('*')) if p.is_file()}
    write(root / 'input-manifest.json', inputs)
    toolchain, sta, liberty = discover_toolchain(), discover_opensta(), default_liberty()
    if not toolchain['available'] or not sta['available'] or liberty is None:
        raise ValueError('The common native toolchain and Liberty library must be present')
    tool_files = {}
    for name in ('yosys', 'yosys-abc', 'iverilog', 'vvp'):
        launcher = Path(toolchain['tools'][name])
        for path in (launcher, Path(toolchain['root']) / 'libexec' / name):
            if path.is_file():
                tool_files[str(path)] = sha(path)
    # Keep the common source library bytes as an explicit frozen input too.
    library_copy = root / 'technology/NangateOpenCellLibrary_typical.lib'
    _copy(liberty, library_copy)
    timing = {'clock_period_ns': hardware['fixed_clock_period_ns'], 'clock_port': 'clk',
        'reset_port': 'rst', 'reset_inactive_value': 0,
        'input_delay_ns': 0.2, 'input_min_delay_ns': 0.05, 'output_delay_ns': 0.2, 'output_min_delay_ns': 0.0,
        'input_slew_ns': 0.05, 'clock_slew_ns': 0.05, 'output_load_ff': hardware['output_load_ff'],
        'setup_uncertainty_ns': 0.1, 'hold_uncertainty_ns': 0.02, 'wire_load_model': '5K_hvratio_1_1'}
    from .decoder_parallel_trace import dense_witness
    protocol = {'version': 'monolith-frozen-decoder-physical-v1', 'frozen_at_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'Separate 24 fixed candidates plus sequential reference; no generation, repair, winner selection or main90-campaign cache writes.',
        'candidate_source': str(source), 'candidate_manifest_sha256': sha(source / 'artifact-manifest.json'),
        'inherited_budget_source': str(budget_path), 'inherited_budget_source_sha256': sha(budget_path),
        'runtime_package': str(package), 'runtime_manifest_sha256': sha(root / 'audit/runtime-manifest.json'),
        'input_manifest_sha256': sha(root / 'input-manifest.json'), 'designs': designs,
        'fixed_clock_period_ns': hardware['fixed_clock_period_ns'], 'mapped_area_cap': hardware['mapped_area_cap'],
        'area_units': hardware['area_units'], 'liberty': str(library_copy), 'liberty_sha256': sha(library_copy),
        'toolchain': toolchain, 'tool_file_sha256': tool_files, 'opensta': sta,
        'mapping': {'frontend': 'slang', 'driving_cell': hardware['driving_cell'], 'output_load_ff': hardware['output_load_ff']},
        'timing': timing, 'timeouts_seconds': {'synthesis': 300, 'timing': 300, 'verification': 120},
        'verification': {'seed': 110170, 'samples': 128, 'max_cycles': 1024},
        'trace_witness': dense_witness(),
        'measurement': {'latency_cycles': 'Actual accepted-input edge to first out_valid edge; complete adapters included.',
            'initiation_interval_cycles': 'Actual accepted-output spacing under continuous valid input and ready output.',
            'execution_time': 'Observed latency multiplied by common10ns only if fixed-target timing and both RTL/mapped functional checks pass. Area eligibility is separately reported.',
            'timing_pass': 'Fixed-target setup/hold, clock coverage/pulse-period and slew/capacitance/fanout checks; unknown/timeout is never pass.',
            'mapping_scope': 'Whole RTL including original/generated I/O adapters, all registers, muxes and control. No free SRAM, retiming, per-candidate mapping changes or physical-layout claim.',
            'area_policy': 'Run timing even when area exceeds40000; area failure is distinct from timing failure.'},
        'new_proposals': 0, 'hardware_repairs': [], 'main_campaign_modified': False}
    write(root / 'protocol.json', protocol)
    (root / 'protocol.sha256').write_text(sha(root / 'protocol.json') + '\n')
    return protocol


def _audit(root, protocol):
    if Path(__file__).resolve().parent != Path(protocol['runtime_package']):
        raise ValueError('Execute the saved runtime with python -P and its PYTHONPATH')
    if sha(root / 'protocol.json') != (root / 'protocol.sha256').read_text().strip():
        raise ValueError('Frozen protocol changed')
    for name, key in (('input-manifest.json', 'input_manifest_sha256'), ('audit/runtime-manifest.json', 'runtime_manifest_sha256')):
        if sha(root / name) != protocol[key]:
            raise ValueError('Frozen manifest changed')
        for path, digest in json.loads((root / name).read_text()).items():
            file = Path(path) if Path(path).is_absolute() else root / path
            if sha(file) != digest:
                raise ValueError(f'Frozen artifact changed: {file}')
    if sha(protocol['liberty']) != protocol['liberty_sha256']:
        raise ValueError('Frozen Liberty library changed')
    current = discover_toolchain(protocol['toolchain']['root'])
    for name, path in protocol['toolchain']['tools'].items():
        if current['tools'][name] != path:
            raise ValueError('Native tool path changed')
    if sha(protocol['opensta']['executable']) != protocol['opensta']['binary_sha256']:
        raise ValueError('OpenSTA binary changed')
    for path, digest in protocol['tool_file_sha256'].items():
        if sha(path) != digest:
            raise ValueError(f'Frozen native executable changed: {path}')


def _cell_models(root, protocol):
    directory = root / 'technology/cell-models'
    path = directory / 'cells.v'
    tool = protocol['toolchain']
    script = f"read_liberty -ignore_miss_func {_quote(protocol['liberty'])}\nwrite_verilog -noattr {_quote(path)}\n"
    result = _job(directory, {'kind': 'liberty_cell_models', 'liberty_sha256': protocol['liberty_sha256'], 'toolchain': tool},
        [[tool['tools']['yosys'], '-p', script]], script, ['cells.v'], 120, True)
    if result['status'] != 'complete':
        raise RuntimeError('Common mapped simulation cell models could not be generated')
    return path, result


def summarize_design(record, protocol):
    """Separate timing/area/functional outcomes; never time an unclosed design."""
    synthesis, timing = record.get('synthesis', {}), record.get('timing', {})
    verification, mapped = record.get('verification', {}), record.get('mapped_verification', {})
    def observed(value):
        metrics = value.get('metrics', {})
        intervals = metrics.get('output_accept_intervals_cycles') or []
        if value.get('status') != 'pass':
            return None, None
        return metrics.get('latency_cycles_max'), max(intervals) if intervals else None
    rtl_latency, rtl_interval = observed(verification)
    mapped_latency, mapped_interval = observed(mapped)
    latency = mapped_latency if mapped_latency is not None else rtl_latency
    interval = mapped_interval if mapped_interval is not None else rtl_interval
    cycles_agree = (rtl_latency is not None and mapped_latency is not None
                    and (rtl_latency, rtl_interval) == (mapped_latency, mapped_interval))
    area = synthesis.get('metrics', {}).get('cell_area_library_units') if synthesis.get('status') == 'complete' else None
    functional = verification.get('status') == 'pass' and mapped.get('status') == 'pass'
    timing_pass = timing.get('timing_pass')
    area_pass = area <= protocol['mapped_area_cap'] if area is not None else None
    reasons = list(timing.get('failure_reasons', []))
    if not timing:
        reasons.append({'kind': 'timing_not_evaluated', 'reason': record.get('error') or synthesis.get('measurement_error') or 'Mapping did not complete'})
    result = {'id': record['id'], 'method': record['method'], 'attempt': record.get('attempt'), 'seed': record.get('seed'),
        'functional_pass': functional, 'rtl_verification_status': verification.get('status'),
        'mapped_verification_status': mapped.get('status'),
        'timing_pass': timing_pass, 'timing_outcome': timing.get('outcome', 'not_evaluated'), 'timing_failure_reasons': reasons,
        'mapped_area': area, 'area_cap': protocol['mapped_area_cap'], 'area_pass': area_pass,
        'area_failure_reason': f"Mapped area {area} exceeds cap {protocol['mapped_area_cap']}" if area_pass is False else None,
        'cycles_per_transaction': latency, 'initiation_interval_cycles': interval,
        'rtl_latency_cycles': rtl_latency, 'mapped_latency_cycles': mapped_latency,
        'rtl_initiation_interval_cycles': rtl_interval, 'mapped_initiation_interval_cycles': mapped_interval,
        'cycle_measurements_agree': cycles_agree,
        'cycle_measurement_basis': 'mapped RTL' if mapped_latency is not None else 'source RTL',
        'target_period_ns': protocol['fixed_clock_period_ns'],
        'estimated_execution_time_ns': latency * protocol['fixed_clock_period_ns'] if timing_pass is True and functional and cycles_agree else None,
        'eligible_under_all_constraints': timing_pass is True and functional and cycles_agree and area_pass is True,
        'trace_status': record.get('trace', {}).get('status'),
        'synthesis_status': synthesis.get('status'), 'evaluation_error': record.get('error'),
        'evidence': {'record': record['record_path'], 'timing_log': timing.get('log_path'),
                     'timing_failure_details': timing.get('failure_details'),
                     'synthesis_log': synthesis.get('log_path'), 'trace': record.get('trace', {}).get('summary_path')}}
    return result


def evaluate_design(design, root, protocol, cells):
    directory = root / 'designs' / design['id']
    path = directory / 'evaluation.json'
    if path.exists():
        saved = json.loads(path.read_text())
        for name, digest in saved['artifact_sha256'].items():
            if sha(directory / name) != digest:
                raise ValueError(f'Evaluation artifact changed: {directory / name}')
        return saved
    directory.mkdir(parents=True, exist_ok=True)
    record = {**design, 'record_path': str(path), 'status': 'running'}
    artifact = json.loads(Path(design['artifact_path']).read_text())
    files = artifact.get('rtl_files', artifact.get('files'))
    if len(files) != 1 or sha(files[0]) != design['rtl_sha256']:
        raise ValueError('Frozen design RTL changed')
    journal(root, 'evaluation_started', id=design['id'])
    # Each stage has a local cache; unexpected interruption can resume native
    # work without changing any hardware or shared experimental assumption.
    def stage(name, action):
        try:
            record[name] = action()
        except Exception as error:
            record.setdefault('stage_errors', {})[name] = f'{type(error).__name__}: {error}'
    stage('verification', lambda: verify_rtl(files, artifact['top'], 4, directory / 'verification',
            **protocol['verification'], timeout=protocol['timeouts_seconds']['verification'], tool_root=protocol['toolchain']['root']))
    stage('synthesis', lambda: synthesize_architecture(files, artifact['top'], directory / 'synthesis',
            liberty=protocol['liberty'], **protocol['mapping'], timeout=protocol['timeouts_seconds']['synthesis'],
            tool_root=protocol['toolchain']['root']))
    journal(root, 'mapping_completed', id=design['id'], status=record.get('synthesis', {}).get('status', 'error'))
    if record.get('synthesis', {}).get('status') == 'complete':
        stage('timing', lambda: run_fixed_timing(record['synthesis']['mapped_verilog'], artifact['top'], protocol['liberty'],
                directory / 'timing', constraints=protocol['timing'], executable=protocol['opensta']['executable'],
                timeout=protocol['timeouts_seconds']['timing']))
        journal(root, 'timing_completed', id=design['id'], outcome=record.get('timing', {}).get('outcome', 'error'))
        stage('mapped_verification', lambda: verify_rtl([record['synthesis']['mapped_verilog'], str(cells)],
                artifact['top'], 4, directory / 'mapped-verification', **protocol['verification'],
                timeout=protocol['timeouts_seconds']['verification'], tool_root=protocol['toolchain']['root']))
    def trace():
        if design['graph_path']:
            from .decoder_parallel_trace import run_parallel_witness
            return run_parallel_witness(json.loads(Path(design['graph_path']).read_text()), artifact,
                directory / 'trace', tool_root=protocol['toolchain']['root'])
        else:
            from .decoder_reference_trace import run_reference_witness
            return run_reference_witness(artifact, directory / 'trace', tool_root=protocol['toolchain']['root'])
    stage('trace', trace)
    record['status'] = 'error' if record.get('stage_errors') else 'complete'
    if record.get('stage_errors'):
        record['error'] = '; '.join(f'{key}: {value}' for key, value in record['stage_errors'].items())
    record['summary'] = summarize_design(record, protocol)
    record['artifact_sha256'] = {str(p.relative_to(directory)): sha(p) for p in sorted(directory.rglob('*'))
                                 if p.is_file() and p.name != 'evaluation.json'}
    write(path, record)
    journal(root, 'evaluation_completed', id=design['id'], summary=record['summary'])
    print(json.dumps(record['summary']), flush=True)
    return record


def run(root):
    root = Path(root).resolve()
    protocol = json.loads((root / 'protocol.json').read_text())
    _audit(root, protocol)
    cells, export = _cell_models(root, protocol)
    rows = [evaluate_design(design, root, protocol, cells) for design in protocol['designs']]
    result = {'version': protocol['version'], 'status': 'complete', 'design_count': len(rows),
        'results': [row['summary'] for row in rows], 'cell_model_export': export,
        'new_proposals': 0, 'hardware_repairs': [], 'main_campaign_modified': False,
        'scope': protocol['scope']}
    write(root / 'summary.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', default='runs/monolith-decoder-physical')
    parser.add_argument('--freeze', action='store_true')
    args = parser.parse_args()
    root = Path(args.run_dir).resolve()
    if args.freeze:
        protocol = freeze_experiment(root)
        print(json.dumps({'protocol': str(root / 'protocol.json'), 'designs': len(protocol['designs'])}))
        return
    with (root / '.run.lock').open('a+') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = run(root)
    print(json.dumps({'status': result['status'], 'design_count': result['design_count']}))


if __name__ == '__main__':
    main()
