"""Matched, fixed-budget decoder controls on the accepted scheduled backend.

Freeze code before sampling; run all eight seed-major triplets without repair,
resampling, early stopping, or duplicate suppression. Resume validates retained
artifacts and never generates a previously started proposal again.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
from unittest.mock import patch

import numpy as np
import torch

from . import architecture_learning as learning
from .architecture_graph import build_architecture, matmul_workload
from .architecture_verification import verify_rtl
from .corpus_scaling_backend import compile_graph
from .decoder_backend_bridge import adapt_legacy_graph
from .decoder_integration import audit_inputs, frozen, journal, sha, write


METHODS = ('trained', 'untrained', 'uniform')
SAMPLERS = {'trained': 'trained', 'untrained': 'untrained', 'uniform': 'random'}


def freeze_protocol(root):
    root = Path(root).resolve()
    if root.exists():
        raise ValueError('Use a new comparison directory; frozen protocols are never overwritten')
    previous = Path('runs/monolith-decoder-integration/protocol.json').resolve()
    original = json.loads(previous.read_text())
    trained = torch.load(original['checkpoint'], map_location='cpu', weights_only=False)
    initial_path = Path(trained['initial_checkpoint'])
    if sha(initial_path) != trained['initial_checkpoint_sha256']:
        raise ValueError('Paired initial checkpoint changed')
    initial = torch.load(initial_path, map_location='cpu', weights_only=False)
    if initial['control'] != 'untrained' or initial['gradient_updates'] != 0 or initial['epoch'] != 0:
        raise ValueError('The control must be the original untrained initialization')
    for key in ('model_config', 'dataset_digest', 'vocabulary', 'condition_normalizer'):
        if trained[key] != initial[key]:
            raise ValueError(f'Trained and initial metadata differ: {key}')
    accepted = Path(original['accepted_backend_evidence']).parent
    backend = Path(__file__).with_name('corpus_scaling_backend.py')
    if any(json.loads((accepted / f'designs/{name}/compiled/compile.json').read_text())['compiler_sha256'] != sha(backend)
           for name in ('A', 'B')):
        raise ValueError('Backend differs from the accepted two-design backend')
    package = root / 'audit/runtime/monolith'
    package.mkdir(parents=True)
    files = {}
    # Import the run from this snapshot with python -P and PYTHONPATH. This
    # isolates it from unrelated edits in the shared working checkout.
    for source in sorted(Path(__file__).parent.glob('*.py')):
        target = package / source.name
        before = sha(source)
        shutil.copyfile(source, target)
        if sha(source) != before or sha(target) != before:
            raise ValueError('Code changed while freezing runtime')
        files[str(target)] = before
    if not (package / 'decoder_comparison_identity.py').exists():
        raise ValueError('Identity implementation must be frozen before any proposal')
    write(root / 'audit/runtime-manifest.json', files)
    toolchain = json.loads(Path('.tools/eda-toolchain.json').read_text())
    verification = {**original['verification'], 'tool_root': toolchain['root']}
    protocol = {**{key: original[key] for key in ('checkpoint', 'checkpoint_sha256', 'corpus', 'corpus_sha256',
                     'accepted_backend_evidence', 'accepted_backend_evidence_sha256', 'constraints')},
        'version': 'monolith-matched-decoder-comparison-v1',
        'frozen_at_utc': datetime.now(timezone.utc).isoformat(),
        'previous_integration_protocol': str(previous), 'previous_integration_protocol_sha256': sha(previous),
        'initial_checkpoint': str(initial_path), 'initial_checkpoint_sha256': sha(initial_path),
        'methods': list(METHODS), 'samplers': SAMPLERS, 'proposals_per_method': 8,
        'proposal_seeds': list(range(110100, 110108)), 'total_proposals': 24,
        'execution_order': 'seed-major, then trained/untrained/uniform; native jobs sequential',
        'stopping_rule': 'Execute every one of24 planned attempts, including invalid, duplicate and failed proposals. No early stopping, retries, substitutions or fallback.',
        'device': 'cpu', 'workload': matmul_workload(4), 'verification': verification,
        'uniform_definition': 'Uniform over currently legal actions at every grammar choice, not over complete graphs. All action scores zero, no neural forward pass.',
        'matched_randomness': 'Same grammar RNG initial seed across methods; identical global/local prior latents for trained/untrained. Earlier decisions may cause later semantic actions and RNG consumption to diverge.',
        'fixed_code_sha256': files, 'runtime_package': str(package),
        'runtime_manifest_sha256': sha(root / 'audit/runtime-manifest.json'),
        'datapath_identity': {
            'primary': 'Exact active_execution_graph isomorphism: live dependencies, bank/unit sharing, slot aliasing, routes, widths, tensor bindings, compute cycles and publication cycle; names/dead hardware ignored.',
            'secondary': 'Exact isomorphism of the same live graph after removing only cycle and publication_cycle from node labels. Retain all dependencies, versioned storage and physical sharing.',
            'tertiary': 'Canonical per-output arithmetic expression, commutative add/mul children sorted, no reassociation; storage/timing/physical placement removed. A coarse reduction descriptor, not mathematical equivalence or novelty.',
            'shape_histogram': 'Per-output reduction-tree shapes additionally ignore input identities; descriptive only.',
            'counting': 'Report valid and correct classes separately, per method, union, pairwise intersections and matched-seed identities. Hash matches require exact isomorphism for primary/secondary.'},
        'scope': 'Small matched integration comparison within a fixed signed8/acc32 4x4 grammar. No generalization, architectural novelty or performance claim.',
        'new_training_updates': 0, 'architecture_fallback_used': False, 'compiler_repairs_allowed': False}
    write(root / 'protocol.json', protocol)
    (root / 'protocol.sha256').write_text(sha(root / 'protocol.json') + '\n')
    return protocol


def _audit(root, protocol):
    if Path(__file__).resolve().parent != Path(protocol['runtime_package']):
        raise ValueError('Run the frozen package with python -P and its PYTHONPATH, not the live checkout')
    if sha(root / 'audit/runtime-manifest.json') != protocol['runtime_manifest_sha256']:
        raise ValueError('Runtime manifest changed')
    audit_inputs(root, protocol)
    if sha(protocol['initial_checkpoint']) != protocol['initial_checkpoint_sha256']:
        raise ValueError('Paired initialization changed')
    trained = torch.load(protocol['checkpoint'], map_location='cpu', weights_only=False)
    initial = torch.load(protocol['initial_checkpoint'], map_location='cpu', weights_only=False)
    if trained['initial_checkpoint_sha256'] != protocol['initial_checkpoint_sha256']:
        raise ValueError('Initialization is not paired to trained checkpoint')
    if initial['control'] != 'untrained' or initial['gradient_updates'] != 0 or initial['epoch'] != 0:
        raise ValueError('Initialization has been trained')
    for key in ('model_config', 'dataset_digest', 'vocabulary', 'condition_normalizer'):
        if trained[key] != initial[key]:
            raise ValueError(f'Paired metadata changed: {key}')
    frozen(root / 'control-audit.json', {
        'trained_sha256': sha(protocol['checkpoint']), 'initial_sha256': sha(protocol['initial_checkpoint']),
        'trained_gradient_updates': trained['gradient_updates'], 'initial_gradient_updates': initial['gradient_updates'],
        'model_config': trained['model_config'], 'metadata_matched': True,
        'network_forward_passes_per_proposal': {'trained': 1, 'untrained': 1, 'uniform': 0},
        'new_training_updates': 0})


def sample_once(protocol, method, seed, directory):
    directory = Path(directory)
    sampler = SAMPLERS[method]
    original = learning._proposal_surface
    captured = []

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        metadata, surface, slots, groups, actual_checkpoint = result
        capture_info = {'method': method, 'sampler': sampler, 'seed': seed, 'slots': slots, 'groups': groups,
            'grammar_rng_seed': learning._namespace_seed(seed, 'shared_grammar_choices'),
            'network_forward_passes': 0 if surface is None else 1,
            'checkpoint_for_weights': actual_checkpoint if surface is not None else None,
            'checkpoint_for_weights_sha256': sha(actual_checkpoint) if surface is not None else None,
            'metadata_checkpoint_sha256': sha(protocol['checkpoint'])}
        if method == 'uniform':
            if surface is not None:
                raise ValueError('Uniform control must not execute a neural decoder')
        else:
            expected = protocol['checkpoint_sha256'] if method == 'trained' else protocol['initial_checkpoint_sha256']
            if surface is None or sha(actual_checkpoint) != expected:
                raise ValueError('Wrong neural checkpoint used')
            np.savez_compressed(directory / 'raw-decoder-tensors.npz', **surface)
            generator = torch.Generator(device='cpu').manual_seed(learning._namespace_seed(seed, 'shared_prior_latents'))
            config = metadata['model_config']
            np.savez_compressed(directory / 'prior-latents.npz',
                global_z=torch.randn((1, config['global_latent']), generator=generator).numpy(),
                local_z=torch.randn((1, groups, config['local_latent']), generator=generator).numpy())
            capture_info.update(tensor_shapes={k: list(v.shape) for k,v in surface.items()},
                tensor_sha256=sha(directory / 'raw-decoder-tensors.npz'),
                latent_sha256=sha(directory / 'prior-latents.npz'))
        write(directory / 'sampling-metadata.json', capture_info)
        captured.append(capture_info)
        return result

    with patch.object(learning, '_proposal_surface', capture):
        sampled = learning.sample_architecture_decisions(4, seed, sampler, protocol['checkpoint'],
                                                        protocol['constraints'], device=protocol['device'])
    write(directory / 'raw-decisions.json', sampled)
    if len(captured) != 1:
        raise ValueError('Exactly one proposal surface call is required')
    if method == 'uniform' and any(any(score != 0 for score in step['scores']) or step['supervised_decoder_heads']
                                   for step in sampled['decision_trace']):
        raise ValueError('Uniform grammar action scores must all be zero')
    return sampled


def _attempt_hashes(directory):
    return {str(p.relative_to(directory)): sha(p) for p in sorted(directory.rglob('*'))
            if p.is_file() and p.name != 'attempt.json'}


def _verify_retained(directory, row):
    for path, expected in row.get('artifact_sha256', {}).items():
        if not (directory / path).is_file() or sha(directory / path) != expected:
            raise ValueError(f'Retained attempt artifact changed: {directory / path}')


def run(root):
    root = Path(root).resolve()
    protocol = json.loads((root / 'protocol.json').read_text())
    _audit(root, protocol)
    if protocol['methods'] != list(METHODS) or protocol['proposals_per_method'] != 8 or len(protocol['proposal_seeds']) != 8:
        raise ValueError('This comparison requires exactly eight matched seed triplets')
    if (root / 'campaign-result.json').exists():
        receipt = json.loads((root / 'campaign-result.sha256.json').read_text())
        for name, expected in receipt.items():
            if sha(root / name) != expected:
                raise ValueError(f'Completed campaign record changed: {name}')
        saved = json.loads((root / 'campaign-result.json').read_text())
        for row in saved['attempts']:
            _verify_retained(Path(row['directory']), row)
        return saved
    attempts = []
    for index, seed in enumerate(protocol['proposal_seeds'], 1):
        for method in METHODS:
            directory = root / 'attempts' / method / f'{index:03d}'
            record_path = directory / 'attempt.json'
            if record_path.exists():
                row = json.loads(record_path.read_text())
                if (row['method'], row['attempt'], row['seed']) != (method, index, seed):
                    raise ValueError('Retained attempt identity changed')
                _verify_retained(directory, row)
                if row['status'] == 'started':
                    row.update(status='interrupted', error='Started attempt consumed its slot; never resampled',
                               artifact_sha256=_attempt_hashes(directory))
                    write(record_path, row)
                    journal(root, 'completed', **row)
            else:
                directory.mkdir(parents=True)
                row = {'method': method, 'sampler': SAMPLERS[method], 'attempt': index, 'seed': seed,
                    'status': 'started', 'graph_valid': False, 'directory': str(directory),
                    'architecture_fallback_used': False, 'repairs': []}
                write(record_path, row)
                journal(root, 'started', **row)
                phase = 'decoder'
                try:
                    for key in ('checkpoint', 'initial_checkpoint'):
                        if sha(protocol[key]) != protocol[key + '_sha256']:
                            raise ValueError(f'Frozen {key} changed between proposals')
                    sampled = sample_once(protocol, method, seed, directory)
                    phase = 'composer'
                    graph = build_architecture(matmul_workload(4), sampled['decisions'], constraints=protocol['constraints'])
                    write(directory / 'legacy-graph.json', graph)
                    if any(t['kind'] != 'deterministic_legal_schedule' or t.get('repairs') for t in graph['transformations']):
                        raise ValueError('Compiler defaults/repairs are forbidden')
                    phase = 'bridge'
                    scheduled = adapt_legacy_graph(graph)
                    write(directory / 'scheduled-graph.json', scheduled)
                    row['scheduled_graph_path'] = str(directory / 'scheduled-graph.json')
                    row['graph_valid'] = True
                    write(directory / 'compiler-actions.json', {
                        'repairs': [], 'architecture_fallback_used': False,
                        'composer_transformations': graph['transformations'], 'bridge': scheduled['bridge_audit']})
                    phase = 'accepted_backend'
                    compiled = compile_graph(scheduled, directory / 'compiled')
                    if compiled['status'] != 'complete' or compiled['repairs'] or compiled['architecture_fallback_used']:
                        raise ValueError('Backend rejected proposal or violated no-repair policy')
                    row.update(rtl=compiled['rtl_path'], compiler_sha256=compiled['compiler_sha256'])
                    phase = 'independent_verification'
                    verification = verify_rtl(compiled['rtl_files'], compiled['top'], 4, directory / 'verification',
                                             **{k:v for k,v in protocol['verification'].items() if k != 'oracle'})
                    row.update(verification=verification,
                        status='correct' if verification['status'] == 'pass' else 'verification_' + verification['status'])
                except Exception as error:
                    row.update(status='rejected', phase=phase, error=f'{type(error).__name__}: {error}')
                row['artifact_sha256'] = _attempt_hashes(directory)
                write(record_path, row)
                journal(root, 'completed', **row)
                print(json.dumps({'method': method, 'attempt': index, 'seed': seed, 'status': row['status']}), flush=True)
            attempts.append(row)
    result = {'version': protocol['version'], 'status': 'complete', 'attempts': attempts,
        'attempted': len(attempts), 'proposals_per_method': protocol['proposals_per_method'],
        'status_counts': {method: dict(Counter(row['status'] for row in attempts if row['method'] == method)) for method in METHODS},
        'new_training_updates': 0, 'architecture_fallback_used': False, 'scope': protocol['scope']}
    write(root / 'campaign-result.json', result)
    receipt = {str(Path(row['directory']).relative_to(root) / 'attempt.json'): sha(Path(row['directory']) / 'attempt.json') for row in attempts}
    receipt.update({name: sha(root / name) for name in ('campaign-result.json', 'attempts.jsonl')})
    write(root / 'campaign-result.sha256.json', receipt)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', default='runs/monolith-decoder-comparison')
    parser.add_argument('--freeze', action='store_true')
    args = parser.parse_args()
    root = Path(args.run_dir).resolve()
    if args.freeze:
        value = freeze_protocol(root)
        print(json.dumps({'protocol': str(root / 'protocol.json'), 'runtime_package': value['runtime_package']}))
        return
    with (root / '.run.lock').open('a+') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        value = run(root)
    print(json.dumps({'status': value['status'], 'attempted': value['attempted'], 'status_counts': value['status_counts']}))


if __name__ == '__main__':
    main()
