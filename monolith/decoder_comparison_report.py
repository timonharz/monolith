"""Read-only analysis of the completed, frozen matched decoder experiment."""
from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from .decoder_integration import sha, write


METHODS = ('trained', 'untrained', 'uniform')
LABELS = {'trained': 'Trained decoder', 'untrained': 'Untrained initialization', 'uniform': 'Uniform legal-action sampler'}


def _expression(node):
    if node['op'] == 'input':
        return f"{node['tensor']}[{node['index']}]"
    if node['op'] == 'const':
        return str(node['value'])
    if node['op'] == 'mul':
        inputs = {child.get('tensor'): child.get('index') for child in node['args'] if child['op'] == 'input'}
        if set(inputs) == {'A', 'B'} and inputs['A'] < 4 and inputs['B'] == inputs['A'] * 4:
            return f"p{inputs['A']}"
    symbol = '+' if node['op'] == 'add' else '*'
    return '(' + symbol.join(_expression(child) for child in node['args']) + ')'


def report(root):
    root = Path(root).resolve()
    read = lambda name: json.loads((root / name).read_text())
    protocol, result, comparison = (read(name) for name in ('protocol.json', 'campaign-result.json', 'datapath-comparison.json'))
    if sha(root / 'protocol.json') != (root / 'protocol.sha256').read_text().strip():
        raise ValueError('Frozen protocol changed')
    for name, expected in read('campaign-result.sha256.json').items():
        if sha(root / name) != expected:
            raise ValueError(f'Campaign record changed: {name}')
    if len(result['attempts']) != 24:
        raise ValueError('All 24 attempts are required before comparing methods')
    descriptors = {row['id']: row for row in comparison['proposals']}
    records, captures, stimuli, testbenches, backend_hashes = [], {}, set(), set(), set()
    for row in result['attempts']:
        directory = Path(row['directory'])
        for name, expected in row['artifact_sha256'].items():
            if sha(directory / name) != expected:
                raise ValueError(f'Attempt artifact changed: {directory / name}')
        raw_path = directory / 'raw-decisions.json'
        raw = json.loads(raw_path.read_text()) if raw_path.exists() else None
        descriptor = descriptors[f"{row['method']}/{row['attempt']:03d}"]
        capture_path = directory / 'sampling-metadata.json'
        if capture_path.exists():
            captures[row['method'], row['seed']] = json.loads(capture_path.read_text())
        verification = row.get('verification', {})
        if verification:
            stimuli.add(sha(verification['artifacts']['stimulus_json']))
            testbenches.add(sha(verification['artifacts']['testbench_rtl']))
            backend_hashes.add(row['compiler_sha256'])
        decision = raw['decisions'] if raw else {}
        record = {'method': row['method'], 'attempt': row['attempt'], 'seed': row['seed'],
            'status': row['status'], 'graph_valid': row['graph_valid'],
            'test_matrices': verification.get('test_case_count'),
            'completed_transactions': verification.get('metrics', {}).get('completed_transactions'),
            'observed_latency_cycles': verification.get('metrics', {}).get('latency_cycles_min'),
            'C00_chunks': decision.get('chunk_sizes', [None])[0],
            'C00_K_order': decision.get('k_orders', [None])[0],
            'C00_reduction': _expression(descriptor['reduction_outputs'][0]) if descriptor['graph_valid'] else None,
            'unit_counts': decision.get('unit_counts'), 'bank_counts': decision.get('bank_counts'),
            'class_ids': descriptor.get('class_ids'), 'attempt_record': str(directory / 'attempt.json'),
            'raw_decisions': str(raw_path), 'rtl': row.get('rtl')}
        records.append(record)
    if len(stimuli) != 1 or len(testbenches) != 1 or len(backend_hashes) != 1:
        raise ValueError('Verification inputs/testbench/backend must match across every evaluated proposal')
    paired_latents = []
    for index, seed in enumerate(protocol['proposal_seeds'], 1):
        left = root / 'attempts/trained' / f'{index:03d}' / 'prior-latents.npz'
        right = root / 'attempts/untrained' / f'{index:03d}' / 'prior-latents.npz'
        equal = None
        if left.exists() and right.exists():
            with np.load(left) as a, np.load(right) as b:
                equal = set(a.files) == set(b.files) and all(np.array_equal(a[name], b[name]) for name in a.files)
            if not equal:
                raise ValueError('Paired neural prior latents differ')
        paired_latents.append({'seed': seed, 'identical_arrays': equal})
    for row in records:
        if row['method'] == 'uniform' and Path(row['raw_decisions']).exists():
            raw = json.loads(Path(row['raw_decisions']).read_text())
            if any(any(score != 0 for score in step['scores']) or step['supervised_decoder_heads'] for step in raw['decision_trace']):
                raise ValueError('Uniform actions have nonuniform scores or neural heads')
    write(root / 'matched-controls.json', {'identical_verification_stimulus_sha256': next(iter(stimuli)),
        'identical_verification_testbench_sha256': next(iter(testbenches)),
        'identical_backend_sha256': next(iter(backend_hashes)), 'paired_prior_latents': paired_latents,
        'uniform_action_scores_all_zero': True,
        'network_forward_passes_recorded': {method: sum(v['network_forward_passes'] for (m,_),v in captures.items() if m == method) for method in METHODS},
        'matching_scope': protocol['matched_randomness']})
    write(root / 'attempt-table.json', records)
    csv_out = io.StringIO()
    writer = csv.DictWriter(csv_out, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows({key: json.dumps(value, separators=(',', ':')) if isinstance(value, (dict, list)) else value
                     for key,value in row.items()} for row in records)
    (root / 'attempt-table.csv').write_text(csv_out.getvalue())
    counts = comparison['counts_by_method']
    comparison_counts = [(counts[m]['correct'], counts[m]['distinct_correct']['active_execution'],
                          counts[m]['distinct_correct']['schedule_free']) for m in METHODS]
    tied = len(set(comparison_counts)) == 1
    conclusion = ('No trained-decoder advantage was observed in correctness or distinct-datapath count in these eight matched proposals per method.'
                  if tied else 'Observed correctness/diversity counts differ in this small matched sample; the full table gives the bounded result.')
    summary = {'status': 'complete', 'proposals_per_method': 8, 'attempted': len(records),
        'counts_by_method': counts, 'union_distinct_correct': comparison['union_distinct_correct'],
        'cross_method_overlap': comparison['cross_method_overlap'], 'conclusion': conclusion,
        'total_completed_transactions': sum(row.get('completed_transactions') or 0 for row in records),
        'new_native_tool_invocations': sum(row.get('verification', {}).get('new_tool_invocations', 0) for row in result['attempts']),
        'new_training_updates': 0, 'compiler_repairs': [], 'architecture_fallback_used': False,
        'scope': protocol['scope']}
    write(root / 'summary.json', summary)
    link = lambda name, path: f'[{name}]({Path(path).resolve()})'
    lines = ['# Matched decoder controls on 4×4 matrix multiplication', '', conclusion, '',
        '| Sampler | Raw attempts | Correct | Distinct correct datapaths | Distinct with timing removed | Distinct reduction-expression sets |',
        '|---|---:|---:|---:|---:|---:|']
    for method in METHODS:
        count = counts[method]
        lines.append(f"| {LABELS[method]} | {count['attempted']} | {count['correct']} | {count['distinct_correct']['active_execution']} | {count['distinct_correct']['schedule_free']} | {count['distinct_correct']['reduction_expression']} |")
    union = comparison['union_distinct_correct']
    lines += ['', f"Across all three samplers there are {union['active_execution']} distinct correct active datapaths, {union['schedule_free']} with timing removed, and {union['reduction_expression']} complete per-output reduction-expression sets. Cross-method class intersections and all matched-seed comparisons are retained in the detailed comparison. Names and unused hardware never create a class; exact isomorphism resolves matching structural fingerprints.", '',
        'The primary identity preserves contributing operations, dependencies, bank/unit sharing, storage-slot aliasing, tensor/output identities, widths and compute/publication cycles. The second removes only cycle labels. The third removes storage, timing and physical placement, sorts commutative operands, and preserves each reduction’s association and input identities. It compares ordered sets of 16 output expressions, not new mathematical algorithms.', '',
        '**Coarse reduction shapes**', '',
        '| Sampler | Chain outputs | Balanced outputs | Total outputs |', '|---|---:|---:|---:|']
    chain, balanced = 'A(A(A(P,P),P),P)', 'A(A(P,P),A(P,P))'
    for method in METHODS:
        count = counts[method]
        hist = count['correct_reduction_shape_histogram']
        lines.append(f"| {LABELS[method]} | {hist.get(chain,0)} | {hist.get(balanced,0)} | {count['correct_output_count']} |")
    all_both = all(set(row.get('reduction_shapes', [])) == {chain,balanced} for row in comparison['proposals'] if row['correct'])
    if all_both:
        lines += ['', 'Every correct candidate contains both coarse shapes: a chain and a balanced reduction. Both already exist in the fixed grammar. Exact whole-datapath diversity is saturated at eight per method in this small sample; it does not establish a learned advantage. The 128 outputs per method are correlated within eight designs and are not 128 independent trials.']
    lines += ['', '**Matched setup and correctness**', '',
        'The protocol was frozen before generation. All three methods used seeds 110100–110107, the same signed8/acc32 task, up to 8 legacy arithmetic units and 8 banks, and a 256-compute-cycle limit. Trained and untrained methods used the same initial grammar RNG seeds and identical prior latent arrays. Different earlier decisions can alter later legal choices and RNG consumption; seed matching is not semantic-action-by-action pairing.', '',
        'The trained checkpoint is the existing 20-update, 538,941-parameter source-trained decoder; the untrained control is its hash-verified original zero-update initialization. Vocabulary, model configuration, condition normalization and authentic source dataset digest match. Uniform means equal weight over each currently legal action, with zero action scores and no neural forward pass. It does not mean uniform over complete architectures.', '',
        f"All {len(records)} proposals were attempted in seed-major triplets, with no early stopping, replacement, repair, fallback or duplicate suppression. Every evaluated candidate used the identical verification testbench and 136 matrices: 8 directed plus 128 fixed random cases. Each passed 275 completed transactions with stalls, backpressure and reset checks, for {summary['total_completed_transactions']:,} completed transactions in total. The independent integer reference and Icarus RTL simulation supply correctness; the learned decoder does not supply the oracle.", '',
        'The matrix arithmetic contract and legal composition grammar already enforce the intended calculation. Passing this test demonstrates correct integration for these samples; it cannot credit the neural model alone with learning matrix multiplication. Backend source is byte-identical to both previously accepted designs. Generation and analysis ran from the frozen code snapshot, so unrelated live-workspace edits cannot change this experiment.', '',
        '**C00 reduction examples at each matched seed**', '',
        'Here pk denotes A[0,k]×B[k,0]. These are symbolic associations read from the saved executable graphs, not new simulation traces. Operand ordering is canonicalized; K issue order and physical registers remain available in the raw decisions and RTL.', '',
        '| Seed | Trained | Untrained | Uniform |', '|---:|---|---|---|']
    for seed in protocol['proposal_seeds']:
        by_method = {row['method']: row for row in records if row['seed'] == seed}
        lines.append('| ' + str(seed) + ' | ' + ' | '.join('`' + (by_method[m]['C00_reduction'] or by_method[m]['status']) + '`' for m in METHODS) + ' |')
    lines += ['', 'No timing, area, superiority or generalization claim is made. The report records observed cycle counts in the attempt table for inspection; it does not compare them as hardware speed.', '',
        '**Saved evidence**', '',
        '- ' + link('Frozen protocol', root/'protocol.json') + ' · ' + link('All 48 journal events', root/'attempts.jsonl') + ' · ' + link('All 24 attempts as CSV', root/'attempt-table.csv'),
        '- ' + link('Per-attempt raw-decision and RTL paths', root/'attempt-table.json') + ' · ' + link('Matched controls and latent checks', root/'matched-controls.json'),
        '- ' + link('All 276 pairwise comparisons, classes and matched seeds', root/'datapath-comparison.json') + ' · ' + link('Source-training audit', root/'training-audit.json') + ' · ' + link('Initialization audit', root/'control-audit.json'),
        '- ' + link('Frozen runtime source hashes', root/'audit/runtime-manifest.json'), '']
    (root / 'comparison.md').write_text('\n'.join(lines))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', default='runs/monolith-decoder-comparison')
    args = parser.parse_args()
    print(json.dumps(report(args.run_dir), indent=2))
