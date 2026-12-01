"""One bounded, journaled real-source decoder / accepted-backend integration.

The protocol must exist before this module samples anything. There are no
templates, retries, optimization loops, training updates or source fallbacks.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import architecture_learning as learning
from .architecture_graph import build_architecture, matmul_workload
from .architecture_inspection import structural_distance_surrogate
from .architecture_verification import verify_rtl
from .corpus_scaling_backend import compile_graph
from .decoder_backend_bridge import adapt_legacy_graph


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    temp.replace(path)


def frozen(path, value):
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f'Frozen input changed: {path}')
    else:
        write(path, value)


def journal(root, event, **data):
    import os
    with (root / 'attempts.jsonl').open('a') as stream:
        stream.write(json.dumps({'event': event, 'time_utc': datetime.now(timezone.utc).isoformat(), **data},
                                sort_keys=True, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def audit_inputs(root, protocol):
    if sha(root / 'protocol.json') != (root / 'protocol.sha256').read_text().strip():
        raise ValueError('Frozen protocol checksum changed')
    for path, expected in protocol['fixed_code_sha256'].items():
        if sha(path) != expected:
            raise ValueError(f'Frozen implementation changed: {path}')
    for key in ('checkpoint', 'corpus', 'accepted_backend_evidence'):
        if sha(protocol[key]) != protocol[key + '_sha256']:
            raise ValueError(f'Frozen {key} changed')
    records, excluded = learning._read_corpus(protocol['corpus'])
    metadata = torch.load(protocol['checkpoint'], map_location='cpu', weights_only=False)
    if learning._digest(records) != metadata['dataset_digest'] or excluded:
        raise ValueError('Authentic corpus does not match checkpoint training input')
    if metadata.get('control') != 'trained' or metadata.get('gradient_updates', 0) <= 0:
        raise ValueError('A genuinely trained checkpoint is required')
    for name in ('architecture_learning', 'architecture_model'):
        if sha(Path(__file__).with_name(name + '.py')) != metadata['code_sha256'][name]:
            raise ValueError('Checkpoint training implementation changed')
    training = [r for r in records if r['split'] == 'train']
    audit = {'checkpoint_sha256': sha(protocol['checkpoint']), 'dataset_digest': metadata['dataset_digest'],
             'corpus_reextracted_and_verified': True, 'epochs': metadata['epoch'],
             'gradient_updates': metadata['gradient_updates'], 'new_training_updates': 0,
             'parameter_count': sum(v.numel() for v in metadata['state_dict'].values()),
             'training_observation_ids': sorted(r['observation_id'] for r in training),
             'training_families': sorted({learning._family(r) for r in training}),
             'all_split_counts': dict(Counter(r['split'] for r in records)),
             'limits': ['Four correlated views from two families; no generalization claim.',
                        'Source reconstruction heads, not execution-schedule supervision.']}
    frozen(root / 'training-audit.json', audit)
    frozen(root / 'training-observations.json', training)
    return training


def sample_once(protocol, seed, directory):
    """Capture tensors returned by the actual call used for this proposal."""
    original = learning._proposal_surface
    captured = []

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        metadata, surface, slots, groups, checkpoint = result
        np.savez_compressed(directory / 'raw-decoder-tensors.npz', **surface)
        generator = torch.Generator(device='cpu').manual_seed(learning._namespace_seed(seed, 'shared_prior_latents'))
        config = metadata['model_config']
        latents = {'global_z': torch.randn((1, config['global_latent']), generator=generator).numpy(),
                   'local_z': torch.randn((1, groups, config['local_latent']), generator=generator).numpy()}
        np.savez_compressed(directory / 'prior-latents.npz', **latents)
        write(directory / 'raw-decoder-metadata.json', {
            'seed': seed, 'slots': slots, 'groups': groups, 'checkpoint': checkpoint,
            'checkpoint_sha256': sha(checkpoint), 'tensor_shapes': {k: list(v.shape) for k, v in surface.items()},
            'tensor_sha256': sha(directory / 'raw-decoder-tensors.npz'),
            'latent_sha256': sha(directory / 'prior-latents.npz'),
            'scope': 'Unmodified decoder tensors captured before score-to-grammar selection; latent draws recreated from the exact fixed CPU seed.'})
        captured.append(True)
        return result

    with patch.object(learning, '_proposal_surface', capture):
        sampled = learning.sample_architecture_decisions(4, seed, 'trained', protocol['checkpoint'],
                                                        protocol['constraints'], device=protocol['device'])
    if len(captured) != 1:
        raise ValueError('Proposal must use exactly one decoder invocation')
    write(directory / 'raw-decisions.json', sampled)
    return sampled


def rank_training(graph, training):
    ranked = [{'observation_id': r['observation_id'], 'family': learning._family(r),
               'source_group': r.get('source_group'),
               **structural_distance_surrogate(graph, r)} for r in training]
    return sorted(ranked, key=lambda r: (r['distance'], r['observation_id']))


def run(root):
    root = Path(root).resolve()
    protocol = json.loads((root / 'protocol.json').read_text())
    training = audit_inputs(root, protocol)
    runtime = {str(Path(__file__).resolve()): sha(__file__),
               str(Path(__file__).with_name('decoder_backend_bridge.py').resolve()):
                   sha(Path(__file__).with_name('decoder_backend_bridge.py'))}
    frozen(root / 'integration-code-identity.json', runtime)
    for path, digest in runtime.items():
        target = root / 'audit' / Path(path).name
        if target.exists() and sha(target) != digest:
            raise ValueError('Saved integration code changed')
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.write_bytes(Path(path).read_bytes())
    if (root / 'search-result.json').exists():
        return json.loads((root / 'search-result.json').read_text())
    attempts = []
    first_correct = None
    for index, seed in enumerate(protocol['proposal_seeds'][:protocol['maximum_raw_proposals']], 1):
        directory = root / 'attempts' / f'{index:03d}'
        record_path = directory / 'attempt.json'
        if record_path.exists():
            row = json.loads(record_path.read_text())
            if row['status'] == 'started':
                row.update(status='interrupted', error='Interrupted attempt consumed budget; not regenerated')
                write(record_path, row)
                journal(root, 'completed', **row)
        else:
            directory.mkdir(parents=True, exist_ok=True)
            row = {'attempt': index, 'seed': seed, 'status': 'started', 'directory': str(directory),
                   'architecture_fallback_used': False, 'repairs': []}
            write(record_path, row)
            journal(root, 'started', **row)
            phase = 'decoder'
            try:
                if sha(protocol['checkpoint']) != protocol['checkpoint_sha256']:
                    raise ValueError('Checkpoint changed between proposals')
                sampled = sample_once(protocol, seed, directory)
                phase = 'composer'
                graph = build_architecture(matmul_workload(4), sampled['decisions'], constraints=protocol['constraints'])
                write(directory / 'legacy-graph.json', graph)
                transformations = graph['transformations']
                if any(t['kind'] != 'deterministic_legal_schedule' or t.get('repairs') for t in transformations):
                    raise ValueError('Compiler defaults/repairs are forbidden in this integration')
                phase = 'bridge'
                scheduled = adapt_legacy_graph(graph)
                write(directory / 'scheduled-graph.json', scheduled)
                write(directory / 'compiler-actions.json', {
                    'repairs': [], 'architecture_fallback_used': False,
                    'composer_transformations': transformations, 'bridge': scheduled['bridge_audit'],
                    'fixed_policy': ['Signed8/acc32 4x4 operation coverage and MAC/binary-add grammar',
                        'Two read ports and one write port per bank',
                        'Deterministic within-bank address allocation and dependency-ready list scheduling',
                        'Same-cycle MAC decomposition into signed multiply plus add',
                        'Accepted backend input snapshot/control and output snapshot']})
                phase = 'accepted_backend'
                compiled = compile_graph(scheduled, directory / 'compiled')
                if compiled['status'] != 'complete' or compiled['repairs'] or compiled['architecture_fallback_used']:
                    raise ValueError('Accepted backend rejected proposal or violated no-repair policy')
                row['rtl'] = compiled['rtl_path']
                row['compiler_sha256'] = compiled['compiler_sha256']
                phase = 'independent_verification'
                verification = verify_rtl(compiled['rtl_files'], compiled['top'], 4,
                                          directory / 'verification', **{k:v for k,v in protocol['verification'].items() if k != 'oracle'})
                row['verification'] = verification
                row['status'] = 'correct' if verification['status'] == 'pass' else 'verification_' + verification['status']
            except Exception as error:
                row.update(status='rejected', phase=phase, error=f'{type(error).__name__}: {error}')
            write(record_path, row)
            journal(root, 'completed', **row)
        attempts.append(row)
        if row['status'] == 'correct':
            first_correct = row
            graph = json.loads((directory / 'legacy-graph.json').read_text())
            ranking = rank_training(graph, training)
            write(root / 'nearest-training-ranking.json', ranking)
            neighbor = next(r for r in training if r['observation_id'] == ranking[0]['observation_id'])
            write(root / 'nearest-training-observation.json', neighbor)
            break
    result = {'status': 'correct_candidate' if first_correct else 'budget_exhausted',
              'maximum_raw_proposals': protocol['maximum_raw_proposals'], 'attempted': len(attempts),
              'unspent_proposals': protocol['maximum_raw_proposals'] - len(attempts),
              'first_correct': first_correct, 'attempts': attempts, 'architecture_fallback_used': False,
              'scope': protocol['scope'], 'new_training_updates': 0}
    write(root / 'search-result.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', default='runs/monolith-decoder-integration')
    args = parser.parse_args()
    root = Path(args.run_dir).resolve()
    with (root / '.run.lock').open('a+') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = run(root)
    print(json.dumps({k: result[k] for k in ('status', 'attempted', 'maximum_raw_proposals', 'unspent_proposals')}))


if __name__ == '__main__':
    main()
