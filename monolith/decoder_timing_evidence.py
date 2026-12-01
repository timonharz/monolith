"""Report-only projections of fixed-timing violations and verified net aliases.

This module never launches EDA, changes a candidate, or writes inside native
evaluation directories. Full original native reports remain authoritative.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import re


VERSION = 'decoder-timing-evidence-v1'
NUMBER = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'
TABLE_ROW = re.compile(r'^\s*(?P<pin>.+?)\s+(?P<a>' + NUMBER + r')\s+(?P<b>' + NUMBER +
                       r')\s+(?P<slack>' + NUMBER + r')\s+\(VIOLATED\)\s*$')
HEADINGS = {'max capacitance': 'max_capacitance', 'max slew': 'max_slew',
            'max fanout': 'max_fanout', 'min pulse width': 'min_pulse_width',
            'min period': 'min_period'}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    temporary.replace(path)


def parse_reports(log_text, clock_text='', *, log_path='tool.log', clock_path='clock-checks.txt'):
    """Parse actual OpenSTA table values, units and failing path excerpts.

    Unknown VIOLATED lines remain explicit instead of being silently dropped.
    Required/actual values are display units exactly as report_units declared;
    min-period short reports reverse the normal first-two-column ordering.
    """
    units = {}
    for line in log_text.splitlines():
        match = re.fullmatch(r'\s*(time|capacitance|resistance|voltage|current|power|distance)\s+(' + NUMBER + r')([A-Za-z]+)\s*', line)
        if match:
            units[match[1]] = {'scale': float(match[2]), 'unit': match[3], 'native_declaration': line.strip()}
    rows, unparsed = [], []
    for text, source in ((log_text, log_path), (clock_text, clock_path)):
        kind, path_block = None, None
        for number, line in enumerate(text.splitlines(), 1):
            lowered = line.strip().lower()
            if lowered in HEADINGS:
                kind = HEADINGS[lowered]
            if re.match(r'^Pin\s+Width\s+Width\s+Slack\s*$', line.strip()):
                kind = 'min_pulse_width'
            elif re.match(r'^Pin\s+Period\s+Period\s+Slack\s*$', line.strip()):
                kind = 'min_period'
            if line.startswith('MONOLITH_TIMING_PHASE'):
                kind = None
            if line.startswith('Startpoint:'):
                path_block = {'first_line': number, 'lines': [], 'startpoint': line.partition(':')[2].split(' (', 1)[0].strip()}
                kind = None
            if path_block is not None:
                path_block['lines'].append(line)
                if line.startswith('Endpoint:'):
                    path_block['endpoint'] = line.partition(':')[2].split(' (', 1)[0].strip()
                elif line.startswith('Path Type:'):
                    path_block['path_type'] = line.partition(':')[2].strip()
                for label, key in (('data required time', 'required'), ('data arrival time', 'actual')):
                    match = re.fullmatch(r'\s*(' + NUMBER + r')\s+' + label + r'\s*', line)
                    # The first arrival value is physical arrival; summary
                    # arithmetic may subsequently print its negative.
                    if match and key not in path_block:
                        path_block[key] = float(match[1])
                slack = re.fullmatch(r'\s*(' + NUMBER + r')\s+slack \((MET|VIOLATED)\)\s*', line)
                if slack:
                    if slack[2] == 'VIOLATED':
                        direction = path_block.get('path_type')
                        unit = units.get('time', {})
                        rows.append({'type': 'setup' if direction == 'max' else 'hold' if direction == 'min' else 'path_timing_unknown',
                            'pin': path_block.get('endpoint'), 'startpoint': path_block.get('startpoint'),
                            'required': path_block.get('required'), 'actual': path_block.get('actual'),
                            'slack': float(slack[1]), 'unit': unit.get('unit'), 'unit_scale': unit.get('scale'),
                            'required_relation': 'actual <= required' if direction == 'max' else 'actual >= required',
                            'evidence_file': source, 'line': number, 'first_line': path_block['first_line'],
                            'native_text': '\n'.join(path_block['lines'])})
                    path_block = None
                    continue
            if '(VIOLATED)' not in line:
                continue
            match = TABLE_ROW.fullmatch(line)
            if match and kind is not None:
                a, b = float(match['a']), float(match['b'])
                quantity = 'capacitance' if kind == 'max_capacitance' else 'time'
                unit = units.get(quantity, {}) if kind != 'max_fanout' else {'scale': 1., 'unit': 'count'}
                pin = match['pin'].strip()
                edge = re.search(r'\s+\((high|low)\)$', pin)
                rows.append({'type': kind, 'pin': pin[:edge.start()].strip() if edge else pin,
                    'clock_phase': edge[1] if edge else None,
                    'required': b if kind == 'min_period' else a,
                    'actual': a if kind == 'min_period' else b, 'slack': float(match['slack']),
                    'unit': unit.get('unit'), 'unit_scale': unit.get('scale'),
                    'required_relation': 'actual >= required' if kind.startswith('min_') else 'actual <= required',
                    'evidence_file': source, 'line': number, 'native_text': line})
            else:
                unparsed.append({'evidence_file': source, 'line': number, 'native_text': line,
                                 'reason': 'No supported table/path context; inspect original report'})
    return {'reported_units': units, 'violations': rows, 'unparsed_violated_lines': unparsed}


def _attach_mapping(rows, aliases):
    for row in rows:
        pin = row.get('pin') or ''
        instance, separator, port = pin.rpartition('/')
        if pin in aliases['cells']:
            instance, port = pin, None
        cell = aliases['cells'].get(instance)
        if cell is None:
            row['mapped_pin'] = {'status': 'unresolved', 'reason': 'Native report name is not a verified mapped-cell instance/pin'}
            continue
        bits = cell['port_bits'].get(port) if port is not None else None
        if port is not None and bits is None:
            row['mapped_pin'] = {'status': 'unresolved', 'reason': 'Pin absent from verified mapped-cell ports'}
            continue
        net_aliases = [{'json_bit': bit, 'aliases': aliases['bit_aliases'].get(str(bit), [])} for bit in (bits or [])]
        row['mapped_pin'] = {'status': 'verified', 'verilog_instance': instance,
            'json_cell': cell['json_cell'], 'cell_type': cell['cell_type'], 'port': port,
            'port_bits': bits, 'surviving_net_aliases': net_aliases,
            'scope': 'Exact retained netlist connectivity/name correspondence, not inferred functional ownership or a causal critical-path claim.'}


def extract_design(root, design):
    """Read only a finalized evaluation; publish solely under report-evidence."""
    root = Path(root).resolve()
    path = root / 'designs' / design['id'] / 'evaluation.json'
    if not path.is_file():
        return {'id': design['id'], 'status': 'pending', 'reason': 'Evaluation is not finalized'}
    record = json.loads(path.read_text())
    if record.get('status') == 'running':
        return {'id': design['id'], 'status': 'pending', 'reason': 'Evaluation is running'}
    for relative, expected in record.get('artifact_sha256', {}).items():
        source = path.parent / relative
        if not source.is_file() or _sha(source) != expected:
            raise ValueError(f'Frozen evaluation artifact changed: {source}')
    timing = record.get('timing', {})
    directory = root / 'report-evidence' / design['id']
    inputs = {str(path): _sha(path), str(Path(__file__).resolve()): _sha(__file__)}
    if not timing:
        result = {'version': VERSION, 'id': design['id'], 'status': 'no_timing_evidence',
            'failure_reasons': record.get('summary', {}).get('timing_failure_reasons', []),
            'violations': [], 'source_sha256': inputs}
    else:
        log_path = Path(timing['log_path'])
        clock_path = Path(timing['run_dir']) / 'clock-checks.txt'
        inputs[str(log_path)] = _sha(log_path)
        if clock_path.is_file():
            inputs[str(clock_path)] = _sha(clock_path)
        result = {'version': VERSION, 'id': design['id'], 'status': 'complete',
            'timing_pass': timing['timing_pass'], 'timing_outcome': timing['outcome'],
            'failure_reasons': timing['failure_reasons'], 'native_timing_data': timing['timing_data'],
            **parse_reports(log_path.read_text(), clock_path.read_text() if clock_path.is_file() else '',
                            log_path=str(log_path), clock_path=str(clock_path))}
        expected = {kind: timing['timing_data'].get(kind + '_violation_count') for kind in ('max_slew', 'max_capacitance', 'max_fanout')}
        observed = Counter(row['type'] for row in result['violations'])
        result['electrical_counts'] = {'native': expected, 'parsed': {kind: observed[kind] for kind in expected},
            'agree': all(not isinstance(value, (int, float)) or observed[kind] == value for kind,value in expected.items())}
        result['parsing_complete'] = (result['electrical_counts']['agree'] and
            not result['unparsed_violated_lines'] and all(row['unit'] is not None for row in result['violations']))
        if result['violations']:
            synthesis = record.get('synthesis', {})
            mapped_v, mapped_json = Path(synthesis['mapped_verilog']), Path(synthesis['mapped_json'])
            inputs.update({str(p): _sha(p) for p in (mapped_v, mapped_json)})
            artifact = json.loads(Path(record['artifact_path']).read_text())
            try:
                from . import decoder_netlist_aliases
                inputs[str(Path(decoder_netlist_aliases.__file__).resolve())] = _sha(decoder_netlist_aliases.__file__)
                aliases = decoder_netlist_aliases.map_netlist_aliases(mapped_v, mapped_json, artifact['top'])
                _attach_mapping(result['violations'], aliases)
                result['mapping_verification'] = aliases['verification']
            except (ValueError, KeyError, TypeError) as error:
                result['mapping_verification'] = {'status': 'unresolved', 'error': f'{type(error).__name__}: {error}'}
                for row in result['violations']:
                    row['mapped_pin'] = {'status': 'unresolved', 'reason': result['mapping_verification']['error']}
        else:
            result['mapping_verification'] = {'status': 'not_needed', 'reason': 'No native violation rows'}
        result['source_sha256'] = inputs
    result['scope'] = 'Report-only extraction of original OpenSTA evidence; no native jobs, resynthesis, hardware repairs or causal source attribution.'
    result['coverage'] = 'Every reported electrical/clock violation row is retained. Setup/hold path excerpts follow the bounded native report_checks output and do not enumerate every violating path.'
    _write(directory / 'violations.json', result)
    output = io.StringIO()
    fields = ['type', 'pin', 'required', 'actual', 'slack', 'unit', 'unit_scale', 'required_relation',
              'clock_phase', 'evidence_file', 'line', 'mapped_cell', 'mapped_cell_type', 'port_bits', 'surviving_net_aliases', 'mapping_status']
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    for row in result['violations']:
        mapping = row.get('mapped_pin', {})
        value = {key: row.get(key) for key in fields}
        value.update(mapped_cell=mapping.get('json_cell'), mapped_cell_type=mapping.get('cell_type'),
            port_bits=json.dumps(mapping.get('port_bits')), surviving_net_aliases=json.dumps(mapping.get('surviving_net_aliases')),
            mapping_status=mapping.get('status'))
        writer.writerow(value)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'violations.csv').write_text(output.getvalue())
    return {'id': design['id'], 'status': result['status'], 'violations': len(result['violations']),
        'json': str(directory / 'violations.json'), 'csv': str(directory / 'violations.csv'),
        'electrical_counts_agree': result.get('electrical_counts', {}).get('agree'),
        'mapping_status': result.get('mapping_verification', {}).get('status'),
        'unparsed_violated_lines': len(result.get('unparsed_violated_lines', []))}


def extract_all(root, *, require_complete=False):
    root = Path(root).resolve()
    protocol = json.loads((root / 'protocol.json').read_text())
    rows = [extract_design(root, design) for design in protocol['designs']]
    summary = {'version': VERSION, 'designs': rows, 'complete': sum(row['status'] != 'pending' for row in rows),
        'pending': sum(row['status'] == 'pending' for row in rows), 'new_native_jobs': 0}
    _write(root / 'report-evidence/summary.json', summary)
    if require_complete and summary['pending']:
        raise ValueError(f"{summary['pending']} native evaluations are not finalized")
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', default='runs/monolith-decoder-physical')
    parser.add_argument('--require-complete', action='store_true')
    args = parser.parse_args()
    print(json.dumps(extract_all(args.run_dir, require_complete=args.require_complete), indent=2))
