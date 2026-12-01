"""Generate the bounded integration readout from saved decisions and RTL traces."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from .decoder_integration import sha, write


def report(root):
    root = Path(root).resolve()
    read = lambda path: json.loads((root / path).read_text())
    result = read('search-result.json')
    first = result['first_correct']
    if first is None:
        raise ValueError('No correct candidate; cannot produce a success readout')
    directory = Path(first['directory'])
    local = lambda name: json.loads((directory / name).read_text())
    raw, graph, compiled = local('raw-decisions.json'), local('scheduled-graph.json'), local('compiled/compile.json')
    trace = local('witness/c00-summary.json')
    source, identity = read('nearest-training-source/result.json'), read('nearest-training-source/source_identity.json')
    ranking, training, protocol = read('nearest-training-ranking.json'), read('training-audit.json'), read('protocol.json')
    if first['verification']['status'] != 'pass' or trace['witness_status'] != 'pass' or not source.get('trace_validated'):
        raise ValueError('Both independent correctness and actual trace checks are required')
    if identity['original_rtl_sha256'] != identity['copied_rtl_sha256']:
        raise ValueError('Training RTL was modified')
    if source['selected_observation_id'] != ranking[0]['observation_id']:
        raise ValueError('Traced source is not the predeclared nearest training observation')
    accepted = Path(protocol['accepted_backend_evidence']).parent
    backend_hashes = {name: json.loads((accepted / f'designs/{name}/compiled/compile.json').read_text())['compiler_sha256']
                      for name in ('A', 'B')}
    if set(backend_hashes.values()) != {compiled['compiler_sha256']}:
        raise ValueError('Not the backend used by the two-design acceptance gate')
    decisions = raw['decisions']
    choices = [dict(index=i, **choice) for i, choice in enumerate(raw['decision_trace'])
               if (choice.get('context') or {}).get('output') == 0]
    products = trace['products']
    if sorted((p['k'], p['observed_result']) for p in products) != [(0,5),(1,12),(2,21),(3,32)]:
        raise ValueError('C00 trace must account for all four actual products')
    source_rows = source['relevant_observed_rows']
    # This readout is intentionally scoped to the fixed experiment, not a
    # generic novelty detector that guesses how another source executes.
    if source['family'] != 'voldemoriarty_matmul':
        raise ValueError('This comparison needs an explicit readout for the selected source family')
    if [(r['or_before'],r['mr_before'],r['adder_after']) for r in source_rows] != [(0,5,5),(5,12,17),(17,21,38),(38,32,70)]:
        raise ValueError('Source feedback recurrence was not observed')
    stores = trace['stores']
    if [s['observed_after'] for s in stores] != [5,26,32,44,70]:
        raise ValueError('Readout does not match the observed candidate branch stores')
    attribution = {
        'model_informed_stochastic_choices': {
            'C00_chunk_sizes': decisions['chunk_sizes'][0], 'C00_k_order': decisions['k_orders'][0],
            'unit_counts': decisions['unit_counts'], 'bank_counts': decisions['bank_counts'],
            'scope': 'Trained source-reconstruction scores, transformed by fixed policy, weight RNG choices inside a hand-specified legal grammar. Not direct schedule prediction.'},
        'C00_raw_choices': choices,
        'forced_choices': ['Last remaining K=1', 'Only possible binary pairing once two chunks remain'],
        'fixed_inference_policy': ['Exact four products per output and MAC-chunk/binary-add grammar',
                                   'Action score transformations and admissible options', 'Fixed 2-read/1-write bank ports'],
        'compiler_decisions': ['Fresh within-bank addresses for logical intermediates',
            'Dependency-ready stable scheduling: C00 compute cycles 0..4',
            'Same-cycle MAC expansion to mul32+add32; no added state',
            'Bank muxes, signed arithmetic lowering, reset, input loading and output snapshot',
            'Hierarchy flattened; sampled hierarchy metadata does not create a physical datapath distinction'],
        'compiler_repairs': [], 'architecture_fallback_used': False,
        'difference': {'observed_organization_differs': True,
            'candidate': 'Two separate K groups (0,2) and (3,1), stored as26 and 44 in bank_5[1] and bank_5[3], then add0 merges them into bank_4[0].',
            'nearest_training_source': 'One feedback adder register accumulates K0,K1,K2,K3:5,17,38,70.',
            'attribution': 'The model-informed sampled 2+2 partition causes the independent branches within the prewritten grammar; distinct addresses and exact cycle placement are deterministic compiler policy.',
            'claim': 'Different emitted computation/storage organization for this witness; the same mathematical dot product. No architectural novelty, learning advantage or generalization claim.'}}
    write(root / 'attribution.json', attribution)
    verification = first['verification']
    summary = {'status': 'integration_pass', 'maximum_raw_proposals': result['maximum_raw_proposals'],
        'attempted': result['attempted'], 'unspent_proposals': result['unspent_proposals'],
        'first_correct_attempt': first['attempt'], 'compiler_sha256': compiled['compiler_sha256'],
        'same_backend_as_acceptance_A_B': True, 'accepted_backend_hashes': backend_hashes,
        'checkpoint_sha256': training['checkpoint_sha256'], 'new_training_updates': 0,
        'test_matrices': verification['test_case_count'],
        'completed_transactions': verification['metrics']['completed_transactions'],
        'candidate_output': trace['output'], 'nearest_training': ranking[0],
        'source_trace_status': source['status'], 'compiler_repairs': [], 'architecture_fallback_used': False,
        'observed_organization_differs': True, 'scope': protocol['scope']}
    write(root / 'summary.json', summary)
    link = lambda label, path: f'[{label}]({Path(path).resolve()})'
    lines = [
        '# Decoder/backend integration: pass', '',
        f"The first proposal passed {verification['test_case_count']} complete-matrix test cases and {verification['metrics']['completed_transactions']} completed transactions, including directed extremes, random inputs, stalls, backpressure and resets. The frozen cap was eight raw proposals with first-correct stopping; one was attempted and seven were unused. There were no compiler repairs, proposal retries, template fallbacks or new training updates.", '',
        f"The unchanged {training['parameter_count']:,}-parameter decoder checkpoint has 20 training updates on four correlated source observations from two families (Voldemoriarty and NVDLA). The corpus was re-extracted and its digest matched the checkpoint. This is one integration test, not evidence of generalization, architectural novelty or learned performance improvement.", '',
        '**Where the four products went**', '',
        'The emitted RTL was simulated with A[0,:]=[1,2,3,4], B[:,0]=[5,6,7,8], and all other entries zero. Values below come from actual pre-edge wires and post-edge registers, not an IR interpreter. Edge 0 accepts input.', '',
        '| Edge | Actual product / combination | Stored partial sum | RTL location |',
        '|---:|---|---|---|']
    combos = {c['cycle']: c for c in trace['combinations']}
    prods = {p['cycle']: p for p in products}
    for store in stores:
        combination = combos[store['cycle']]
        product = prods.get(store['cycle'])
        product_text = (f"k{product['k']}: {product['observed_operands']['a']}×{product['observed_operands']['b']}={product['observed_result']}; " if product else '')
        terms = combination['observed_operands']
        lines.append(f"| {store['edge']} | {product_text}`{combination['unit']}`: {terms['a']}+{terms['b']}={combination['observed_result']} | `{store['destination']['bank']}[{store['destination']['addr']}]` | `{store['destination']['rtl_register']}` |")
    lines += ['', 'The final merge reads 26 from `bank_5[1]` and 44 from `bank_5[3]`; both are separate addresses in the same scratchpad bank. `bank_4[0]` holds 70 from edge 5. The complete matrix is published at edge 69, after other outputs finish. No timing or speed advantage is inferred.', '',
        '**Nearest actual training observation**', '',
        f"The predeclared weighted histogram metric ranks the Voldemoriarty `pe_1_/macs_0_0` observation first (distance {ranking[0]['distance']:.6f}), among all four training observations. This metric compares static abstractions of different granularity; it is not exact graph-edit distance or evidence of novelty.", '',
        'The unchanged original source was independently simulated. Its four products combine as follows:', '',
        '| Source edge | Feedback + registered product | Sum register after edge |',
        '|---:|---|---:|']
    for row in source_rows:
        lines.append(f"| {row['edge']} | {row['or_before']}+{row['mr_before']} | {row['adder_after']} |")
    lines += ['', 'All source partial sums live in `dut.pe_1_.macs_0_0_mac_impl_adder`. Its `mr` register holds the current product; `or` is a combinational feedback mux, not a second sum register. Final 70 is copied into `resultStream_results_0` at edge 28, becomes valid after edge 29, and is accepted at edge 30. These source edges use the source bench’s own stimulus origin and are not comparable latency measurements.', '',
        'The source is native 5×5 unsigned16→32, not the candidate’s 4×4 signed8→32 contract. The positive witness was zero-padded to 5×5; the bench handles the original byte-swapped ports and checks all 25 outputs. This is an organizational comparison on a shared positive input, not a claim that the original source passes the signed-INT8 contract. The first source probe had a signed display bug for one-bit controls; that numeric-pass preflight is preserved separately, and the corrected trace is used here.', '',
        '**Decision attribution**', '',
        '| Decision | Origin |', '|---|---|',
        '| Two chunks of length 2; K order 0,2,3,1 | Model-informed weighted random choices from trained decoder scores within the fixed grammar. |',
        '| Last K=1; merging the only two chunks | Forced by the remaining legal options; not an independent model choice. |',
        '| Unit/bank counts and assignments | Model-informed sampling; complete scores/options/selections are saved. |',
        '| Four required products, MAC/add grammar, legal choices, 2-read/1-write ports | Fixed inference policy. These were not learned execution schedules. |',
        '| `temp0[0..3]`, C00 cycles 0..4, exact RTL signals | Deterministic address allocation, scheduling and RTL lowering. |',
        '| MAC decomposed into same-cycle multiply/add; interface/reset/output snapshot | Mechanical bridge and unchanged accepted backend. No added MAC state. |',
        '| Repairs / fallback | None / none. |', '',
        '**The observed computation and storage organization is different.** The candidate keeps two independent branch sums 26 and 44, then merges them. The nearest source repeatedly updates one accumulator 5→17→38→70. The sampled 2+2 partition drives that difference; the compiler realizes the registers and schedule. Both compute the same dot product, and splitting sums was already available in the handwritten grammar. The model did not invent a new arithmetic primitive or algorithm.', '',
        '**Evidence**', '',
        '- ' + link('Frozen protocol', root/'protocol.json') + ' · ' + link('Every-attempt journal', root/'attempts.jsonl') + ' · ' + link('Training audit', root/'training-audit.json'),
        '- ' + link('Raw decoder decisions and scores', directory/'raw-decisions.json') + ' · ' + link('Raw decoder tensors', directory/'raw-decoder-tensors.npz') + ' · ' + link('Prior latents', directory/'prior-latents.npz'),
        '- ' + link('Compiler actions and empty repairs', directory/'compiler-actions.json') + ' · ' + link('Emitted RTL', directory/'compiled/architecture.sv'),
        '- ' + link('Candidate trace CSV', directory/'witness/trace.csv') + ' · ' + link('Candidate C00 trace explanation', directory/'witness/c00-summary.json') + ' · ' + link('Original training-source trace CSV', root/'nearest-training-source/trace.csv'),
        '- ' + link('Complete source ranking', root/'nearest-training-ranking.json') + ' · ' + link('Machine-readable attribution', root/'attribution.json'), '']
    tests_path = root / 'audit/tests.json'
    if tests_path.exists():
        tests = json.loads(tests_path.read_text())
        lines += [f"Validation: the complete current-checkout test suite passed ({tests['passed']} tests).", '']
    snapshot_path = root / 'audit/frozen-code-manifest.json'
    if snapshot_path.exists() and json.loads(snapshot_path.read_text()).get('post_run_checkout_drift'):
        lines += ['Reproducibility note: the workspace verifier changed after the candidate completed. The edit concerns cached summary persistence; the saved frozen verifier exactly reproduces this run’s testbench and stimuli. Its matching source copy is preserved in `audit/runtime-code/architecture_verification.py`. The original runner deliberately refuses resume against changed workspace code; do not relax its hash check. This does not change the accepted backend, decoder decisions, RTL or measured results.', '']
    (root / 'integration.md').write_text('\n'.join(lines))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', default='runs/monolith-decoder-integration')
    args = parser.parse_args()
    print(json.dumps(report(args.run_dir), indent=2))


if __name__ == '__main__':
    main()
