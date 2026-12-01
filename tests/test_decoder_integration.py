"""Budget and provenance tests use mocks, never extra model proposals."""
import json

import numpy as np
import pytest
import torch

from monolith import decoder_integration as integration


def setup_run(tmp_path, monkeypatch, maximum=8):
    checkpoint = tmp_path / 'checkpoint.pt'
    checkpoint.write_bytes(b'test checkpoint')
    protocol = {'checkpoint': str(checkpoint), 'checkpoint_sha256': integration.sha(checkpoint),
                'proposal_seeds': list(range(110100, 110108)), 'maximum_raw_proposals': maximum,
                'constraints': {}, 'verification': {'seed': 9, 'samples': 2, 'max_cycles': 40,
                                                  'timeout': 5, 'oracle': 'test independent oracle'},
                'scope': 'test', 'device': 'cpu'}
    integration.write(tmp_path / 'protocol.json', protocol)
    training = [{'observation_id': 'train-a', 'provenance': {'family': 'source-a'}}]
    monkeypatch.setattr(integration, 'audit_inputs', lambda *_: training)
    monkeypatch.setattr(integration, 'rank_training', lambda *_: [{'observation_id': 'train-a', 'distance': .4}])
    monkeypatch.setattr(integration, 'build_architecture', lambda *_args, **_kw: {
        'transformations': [{'kind': 'deterministic_legal_schedule', 'repairs': []}]})
    monkeypatch.setattr(integration, 'adapt_legacy_graph', lambda _: {'bridge_audit': {'repairs': []}})
    monkeypatch.setattr(integration, 'compile_graph', lambda *_: {
        'status': 'complete', 'repairs': [], 'architecture_fallback_used': False,
        'rtl_path': 'test.sv', 'rtl_files': ['test.sv'], 'top': 'test', 'compiler_sha256': 'test'})
    return protocol


def events(root):
    return [json.loads(line) for line in (root / 'attempts.jsonl').read_text().splitlines()]


def test_rejections_consume_frozen_budget_and_resume_does_not_redraw(tmp_path, monkeypatch):
    protocol = setup_run(tmp_path, monkeypatch)
    calls = []

    def reject(_protocol, seed, _directory):
        calls.append(seed)
        raise ValueError('raw proposal rejected')

    monkeypatch.setattr(integration, 'sample_once', reject)
    result = integration.run(tmp_path)
    assert calls == protocol['proposal_seeds']
    assert result['status'] == 'budget_exhausted'
    assert result['attempted'] == 8 and result['unspent_proposals'] == 0
    assert all(row['phase'] == 'decoder' and row['status'] == 'rejected' for row in result['attempts'])
    assert [row['event'] for row in events(tmp_path)] == ['started', 'completed'] * 8
    assert integration.run(tmp_path) == result
    assert len(calls) == 8 and len(events(tmp_path)) == 16


def test_first_correct_stops_without_spending_remaining_budget(tmp_path, monkeypatch):
    setup_run(tmp_path, monkeypatch)
    calls = []

    def sample(_protocol, seed, _directory):
        calls.append(seed)
        return {'decisions': {'sample_seed': seed}}

    monkeypatch.setattr(integration, 'sample_once', sample)
    outcomes = iter(['fail', 'timeout', 'pass'])
    monkeypatch.setattr(integration, 'verify_rtl', lambda *_args, **_kw: {'status': next(outcomes)})
    result = integration.run(tmp_path)
    assert calls == [110100, 110101, 110102]
    assert result['first_correct']['attempt'] == 3
    assert result['attempted'] == 3 and result['unspent_proposals'] == 5
    assert [row['status'] for row in result['attempts']] == ['verification_fail', 'verification_timeout', 'correct']
    assert len(events(tmp_path)) == 6
    assert (tmp_path / 'nearest-training-observation.json').exists()


@pytest.mark.parametrize('transformation', [
    {'kind': 'explicit_default', 'field': 'k_orders'},
    {'kind': 'deterministic_legal_schedule', 'repairs': ['inserted unit']},
])
def test_defaults_or_repairs_are_rejected_before_backend(tmp_path, monkeypatch, transformation):
    setup_run(tmp_path, monkeypatch, maximum=1)
    monkeypatch.setattr(integration, 'sample_once', lambda *_: {'decisions': {}})
    monkeypatch.setattr(integration, 'build_architecture', lambda *_args, **_kw: {'transformations': [transformation]})
    reached = []
    monkeypatch.setattr(integration, 'compile_graph', lambda *_: reached.append(True))
    result = integration.run(tmp_path)
    assert result['status'] == 'budget_exhausted'
    assert result['attempts'][0]['phase'] == 'composer'
    assert 'forbidden' in result['attempts'][0]['error']
    assert not reached


def test_interrupted_attempt_is_consumed_not_silently_retried(tmp_path, monkeypatch):
    setup_run(tmp_path, monkeypatch)
    directory = tmp_path / 'attempts' / '001'
    initial = {'attempt': 1, 'seed': 110100, 'status': 'started', 'directory': str(directory),
               'architecture_fallback_used': False, 'repairs': []}
    integration.write(directory / 'attempt.json', initial)
    integration.journal(tmp_path, 'started', **initial)
    calls = []

    def reject(_protocol, seed, _directory):
        calls.append(seed)
        raise ValueError('reject')

    monkeypatch.setattr(integration, 'sample_once', reject)
    result = integration.run(tmp_path)
    assert calls == list(range(110101, 110108))
    assert result['attempted'] == 8
    assert result['attempts'][0]['status'] == 'interrupted'
    assert len(events(tmp_path)) == 16


def test_raw_surface_capture_is_the_actual_sampler_surface(tmp_path, monkeypatch):
    checkpoint = tmp_path / 'test.pt'
    checkpoint.write_bytes(b'checkpoint')
    surface = {'node_logits': np.array([[1., -2.]], dtype=np.float32),
               'log_count_prediction': np.array([.1, .2], dtype=np.float32)}
    calls = []

    def original(*args, **kwargs):
        calls.append((args, kwargs))
        return {'model_config': {'global_latent': 3, 'local_latent': 2}}, surface, 96, 4, str(checkpoint)

    monkeypatch.setattr(integration.learning, '_proposal_surface', original)

    def sampler(size, seed, method, model, constraints, device):
        returned = integration.learning._proposal_surface(model, {'size': size}, constraints, seed, method, device)
        assert returned[1] is surface
        return {'decisions': {'chosen': float(returned[1]['node_logits'][0, 0])}, 'decision_trace': []}

    monkeypatch.setattr(integration.learning, 'sample_architecture_decisions', sampler)
    protocol = {'checkpoint': str(checkpoint), 'constraints': {}, 'device': 'cpu'}
    sampled = integration.sample_once(protocol, 110100, tmp_path)
    assert len(calls) == 1 and sampled['decisions']['chosen'] == 1.
    with np.load(tmp_path / 'raw-decoder-tensors.npz') as arrays:
        for name, expected in surface.items():
            np.testing.assert_array_equal(arrays[name], expected)
    generator = torch.Generator(device='cpu').manual_seed(integration.learning._namespace_seed(110100, 'shared_prior_latents'))
    expected_global = torch.randn((1, 3), generator=generator).numpy()
    expected_local = torch.randn((1, 4, 2), generator=generator).numpy()
    with np.load(tmp_path / 'prior-latents.npz') as arrays:
        np.testing.assert_array_equal(arrays['global_z'], expected_global)
        np.testing.assert_array_equal(arrays['local_z'], expected_local)
    assert json.loads((tmp_path / 'raw-decisions.json').read_text()) == sampled


def test_nearest_training_tie_break_is_observation_id(monkeypatch):
    training = [{'observation_id': name, 'provenance': {'family': 'real'}} for name in ('c', 'b', 'a')]
    monkeypatch.setattr(integration, 'structural_distance_surrogate', lambda _graph, _record: {'distance': .5})
    assert [row['observation_id'] for row in integration.rank_training({}, training)] == ['a', 'b', 'c']
