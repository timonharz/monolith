"""Matched-budget comparison checks; no actual model proposals or native jobs."""
from collections import Counter
import json

import numpy as np
import pytest

from monolith import decoder_comparison as comparison


def setup_run(tmp_path, monkeypatch):
    trained = tmp_path / 'trained.pt'
    initial = tmp_path / 'initial.pt'
    trained.write_bytes(b'test trained checkpoint')
    initial.write_bytes(b'test paired initialization')
    protocol = {
        'version': 'test-comparison', 'scope': 'mocked integration test',
        'checkpoint': str(trained), 'checkpoint_sha256': comparison.sha(trained),
        'initial_checkpoint': str(initial), 'initial_checkpoint_sha256': comparison.sha(initial),
        'methods': list(comparison.METHODS), 'proposals_per_method': 8,
        'proposal_seeds': list(range(110100, 110108)), 'constraints': {}, 'device': 'cpu',
        'verification': {'seed': 9, 'samples': 2, 'max_cycles': 40,
                         'timeout': 5, 'oracle': 'test independent oracle'}}
    comparison.write(tmp_path / 'protocol.json', protocol)
    monkeypatch.setattr(comparison, '_audit', lambda *_: None)
    monkeypatch.setattr(comparison, 'build_architecture', lambda *_args, **_kw: {
        'transformations': [{'kind': 'deterministic_legal_schedule', 'repairs': []}]})
    monkeypatch.setattr(comparison, 'adapt_legacy_graph', lambda _: {'bridge_audit': {'repairs': []}})

    def compile_mock(_graph, directory):
        directory.mkdir()
        rtl = directory / 'architecture.sv'
        rtl.write_text('module test; endmodule\n')
        return {'status': 'complete', 'repairs': [], 'architecture_fallback_used': False,
                'rtl_path': str(rtl), 'rtl_files': [str(rtl)], 'top': 'test', 'compiler_sha256': 'test'}

    monkeypatch.setattr(comparison, 'compile_graph', compile_mock)
    monkeypatch.setattr(comparison, 'verify_rtl', lambda *_args, **_kw: {'status': 'pass'})
    return protocol


def events(root):
    return [json.loads(line) for line in (root / 'attempts.jsonl').read_text().splitlines()]


def test_all_eight_seed_triplets_run_despite_correct_and_rejected_attempts(tmp_path, monkeypatch):
    protocol = setup_run(tmp_path, monkeypatch)
    calls = []

    def sample(_protocol, method, seed, directory):
        calls.append((method, seed))
        if method == 'untrained' and seed == 110103:
            raise ValueError('raw rejected proposal')
        result = {'decisions': {'seed': seed}}
        comparison.write(directory / 'raw-decisions.json', result)
        return result

    monkeypatch.setattr(comparison, 'sample_once', sample)
    result = comparison.run(tmp_path)
    expected = [(method, seed) for seed in protocol['proposal_seeds'] for method in comparison.METHODS]
    assert calls == expected
    assert result['status'] == 'complete' and result['attempted'] == 24
    assert Counter(row['method'] for row in result['attempts']) == {method: 8 for method in comparison.METHODS}
    assert result['status_counts'] == {'trained': {'correct': 8}, 'untrained': {'correct': 7, 'rejected': 1},
                                      'uniform': {'correct': 8}}
    assert [row['event'] for row in events(tmp_path)] == ['started', 'completed'] * 24
    assert comparison.run(tmp_path) == result
    assert calls == expected and len(events(tmp_path)) == 48


def test_interrupted_attempt_consumes_its_slot_without_redraw(tmp_path, monkeypatch):
    protocol = setup_run(tmp_path, monkeypatch)
    directory = tmp_path / 'attempts' / 'trained' / '001'
    row = {'method': 'trained', 'sampler': 'trained', 'attempt': 1, 'seed': 110100,
           'status': 'started', 'graph_valid': False, 'directory': str(directory),
           'architecture_fallback_used': False, 'repairs': []}
    comparison.write(directory / 'attempt.json', row)
    comparison.journal(tmp_path, 'started', **row)
    calls = []

    def sample(_protocol, method, seed, _directory):
        calls.append((method, seed))
        return {'decisions': {}}

    monkeypatch.setattr(comparison, 'sample_once', sample)
    result = comparison.run(tmp_path)
    expected = [(method, seed) for seed in protocol['proposal_seeds'] for method in comparison.METHODS]
    assert calls == expected[1:]
    assert result['attempted'] == 24 and result['attempts'][0]['status'] == 'interrupted'
    assert len(events(tmp_path)) == 48


@pytest.mark.parametrize('target', ['raw-decisions', 'attempt', 'journal'])
def test_resume_rejects_changed_completed_artifact_without_new_sampling(tmp_path, monkeypatch, target):
    setup_run(tmp_path, monkeypatch)
    calls = []

    def sample(_protocol, method, seed, directory):
        calls.append((method, seed))
        value = {'decisions': {'seed': seed}}
        comparison.write(directory / 'raw-decisions.json', value)
        return value

    monkeypatch.setattr(comparison, 'sample_once', sample)
    comparison.run(tmp_path)
    relative = {'raw-decisions': 'attempts/trained/001/raw-decisions.json',
                'attempt': 'attempts/trained/001/attempt.json', 'journal': 'attempts.jsonl'}[target]
    with (tmp_path / relative).open('a') as stream:
        stream.write(' ')
    with pytest.raises(ValueError, match='changed'):
        comparison.run(tmp_path)
    assert len(calls) == 24


@pytest.mark.parametrize('transformation', [
    {'kind': 'explicit_default', 'field': 'k_orders'},
    {'kind': 'deterministic_legal_schedule', 'repairs': ['added accumulator']},
])
def test_defaults_and_repairs_rejected_without_replacement_attempts(tmp_path, monkeypatch, transformation):
    setup_run(tmp_path, monkeypatch)
    monkeypatch.setattr(comparison, 'sample_once', lambda *_: {'decisions': {}})
    monkeypatch.setattr(comparison, 'build_architecture', lambda *_args, **_kw: {'transformations': [transformation]})
    backend_calls = []
    monkeypatch.setattr(comparison, 'compile_graph', lambda *_: backend_calls.append(True))
    result = comparison.run(tmp_path)
    assert len(result['attempts']) == 24
    assert all(row['status'] == 'rejected' and row['phase'] == 'composer' for row in result['attempts'])
    assert not backend_calls
    assert len(events(tmp_path)) == 48


def capture_setup(tmp_path, monkeypatch, method, *, uniform_score=0., surface_for_uniform=False):
    protocol = setup_run(tmp_path, monkeypatch)
    calls = []
    surface = {'node_logits': np.array([[1., -2.]], dtype=np.float32),
               'log_count_prediction': np.array([.1, .2], dtype=np.float32)}

    def original(checkpoint, workload, constraints, seed, sampler, device):
        calls.append((checkpoint, seed, sampler))
        actual = protocol['initial_checkpoint'] if sampler == 'untrained' else checkpoint
        outputs = None if sampler == 'random' and not surface_for_uniform else surface
        return {'model_config': {'global_latent': 3, 'local_latent': 2}}, outputs, 96, 4, actual

    monkeypatch.setattr(comparison.learning, '_proposal_surface', original)

    def sample(size, seed, sampler, checkpoint, constraints, device):
        returned = comparison.learning._proposal_surface(checkpoint, {'size': size}, constraints,
                                                        seed, sampler, device)
        score = uniform_score if sampler == 'random' else 1.
        return {'decisions': {'sampled': 1}, 'decision_trace': [
            {'scores': [score, score], 'supervised_decoder_heads': [] if sampler == 'random' else ['node_logits']}],
            'provenance': {'checkpoint': returned[4]}}

    monkeypatch.setattr(comparison.learning, 'sample_architecture_decisions', sample)
    return protocol, calls, surface


def test_uniform_capture_has_zero_scores_and_no_neural_tensor_artifacts(tmp_path, monkeypatch):
    protocol, calls, _ = capture_setup(tmp_path, monkeypatch, 'uniform')
    value = comparison.sample_once(protocol, 'uniform', 110100, tmp_path)
    assert calls == [(protocol['checkpoint'], 110100, 'random')]
    assert value['decision_trace'][0]['scores'] == [0., 0.]
    metadata = json.loads((tmp_path / 'sampling-metadata.json').read_text())
    assert metadata['network_forward_passes'] == 0
    assert metadata['checkpoint_for_weights'] is None
    assert not (tmp_path / 'raw-decoder-tensors.npz').exists()
    assert not (tmp_path / 'prior-latents.npz').exists()


@pytest.mark.parametrize('score,surface', [(1., False), (0., True)])
def test_uniform_rejects_nonuniform_scores_or_decoder_output(tmp_path, monkeypatch, score, surface):
    protocol, _, _ = capture_setup(tmp_path, monkeypatch, 'uniform',
                                  uniform_score=score, surface_for_uniform=surface)
    with pytest.raises(ValueError, match='Uniform'):
        comparison.sample_once(protocol, 'uniform', 110100, tmp_path)


def test_untrained_capture_records_actual_initial_checkpoint_and_latents(tmp_path, monkeypatch):
    protocol, calls, surface = capture_setup(tmp_path, monkeypatch, 'untrained')
    comparison.sample_once(protocol, 'untrained', 110100, tmp_path)
    assert calls == [(protocol['checkpoint'], 110100, 'untrained')]
    metadata = json.loads((tmp_path / 'sampling-metadata.json').read_text())
    assert metadata['checkpoint_for_weights'] == protocol['initial_checkpoint']
    assert metadata['checkpoint_for_weights_sha256'] == protocol['initial_checkpoint_sha256']
    assert metadata['network_forward_passes'] == 1
    with np.load(tmp_path / 'raw-decoder-tensors.npz') as arrays:
        for name, expected in surface.items():
            np.testing.assert_array_equal(arrays[name], expected)
    initial_latents = dict(np.load(tmp_path / 'prior-latents.npz'))
    comparison.sample_once(protocol, 'trained', 110100, tmp_path)
    with np.load(tmp_path / 'prior-latents.npz') as trained_latents:
        for name, expected in initial_latents.items():
            np.testing.assert_array_equal(trained_latents[name], expected)


def test_untrained_wrong_checkpoint_is_rejected(tmp_path, monkeypatch):
    protocol, _, _ = capture_setup(tmp_path, monkeypatch, 'untrained')
    protocol['initial_checkpoint_sha256'] = 'wrong hash'
    with pytest.raises(ValueError, match='Wrong neural checkpoint'):
        comparison.sample_once(protocol, 'untrained', 110100, tmp_path)
