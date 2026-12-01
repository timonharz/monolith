"""Pure, generated identity fixtures; never training data or model proposals."""
import copy
import json

import pytest

from monolith.architecture_graph import build_architecture
from monolith.corpus_scaling_identity import active_isomorphic
from monolith.datapath_rewrite import add_unused_unit, rename_graph
from monolith.decoder_backend_bridge import adapt_legacy_graph
from monolith.decoder_comparison_identity import (
    METRICS, analyze_proposals, reduction_shape, reduction_signature,
    schedule_free_fingerprint, schedule_free_isomorphic)


def fixture(partition=(4,), *, macs=1):
    return adapt_legacy_graph(build_architecture(4, {
        'chunk_sizes': [list(partition) for _ in range(16)],
        'unit_counts': {'mul': 0, 'mac': macs, 'add': int(len(partition)>1)},
        'bank_counts': {'A': 1, 'B': 1, 'C': 1, 'temp': 1}}))


def delayed(graph):
    result = copy.deepcopy(graph)
    result['cycles'] = [{'bindings': {}, 'writes': []}] + result['cycles']
    return result


def test_renaming_dead_resources_and_same_slot_addresses_do_not_create_diversity():
    graph = fixture((2, 2))
    renamed = rename_graph(graph)
    changed = add_unused_unit(renamed)
    assert active_isomorphic(graph, changed)
    assert schedule_free_isomorphic(graph, changed)
    assert schedule_free_fingerprint(graph) == schedule_free_fingerprint(changed)
    assert reduction_signature(graph) == reduction_signature(changed)


def test_only_schedule_labels_are_removed_and_source_graph_is_unchanged():
    graph = fixture()
    before = copy.deepcopy(graph)
    shifted = delayed(graph)
    assert not active_isomorphic(graph, shifted)
    assert schedule_free_isomorphic(graph, shifted)
    assert schedule_free_fingerprint(graph) == schedule_free_fingerprint(shifted)
    assert reduction_signature(graph) == reduction_signature(shifted)
    assert graph == before


def test_split_branches_and_one_chain_remain_distinct_at_all_levels():
    chain, split = fixture(), fixture((2, 2))
    assert not active_isomorphic(chain, split)
    assert not schedule_free_isomorphic(chain, split)
    a, b = reduction_signature(chain), reduction_signature(split)
    assert len(a['outputs']) == len(b['outputs']) == 16
    assert a != b
    assert {reduction_shape(expr) for expr in a['outputs']} == {'A(A(A(P,P),P),P)'}
    assert {reduction_shape(expr) for expr in b['outputs']} == {'A(A(P,P),A(P,P))'}


def test_resource_sharing_is_not_erased_with_timing_but_expression_ignores_it():
    shared, distributed = fixture(macs=1), fixture(macs=2)
    assert not schedule_free_isomorphic(shared, distributed)
    assert reduction_signature(shared) == reduction_signature(distributed)


def test_commutative_operand_swap_matches_expression_without_reassociation():
    graph = fixture((2, 2))
    swapped = copy.deepcopy(graph)
    for cycle in swapped['cycles']:
        if 'add0' in cycle['bindings']:
            operands = cycle['bindings']['add0']
            operands['a'], operands['b'] = operands['b'], operands['a']
    assert not active_isomorphic(graph, swapped)
    assert reduction_signature(graph) == reduction_signature(swapped)
    assert reduction_signature(graph) != reduction_signature(fixture())


def test_output_identity_and_input_k_binding_are_retained():
    graph = fixture((2, 2))
    swapped_outputs = copy.deepcopy(graph)
    swapped_outputs['outputs'][0], swapped_outputs['outputs'][1] = swapped_outputs['outputs'][1], swapped_outputs['outputs'][0]
    assert not schedule_free_isomorphic(graph, swapped_outputs)
    assert reduction_signature(graph) != reduction_signature(swapped_outputs)


def test_overwritten_partial_values_use_previous_edge_versions():
    graph = fixture()
    # Rewrite each output's chain to recur at its final result address. The
    # values and reduction tree stay the same; storage aliasing changes.
    source = build_architecture(4, {'chunk_sizes': [[4] for _ in range(16)],
        'unit_counts': {'mul': 0, 'mac': 1, 'add': 0},
        'bank_counts': {'A': 1, 'B': 1, 'C': 1, 'temp': 1}})
    recurrent = copy.deepcopy(graph)
    updates = {}
    for output in range(16):
        operations = source['program'][output*4:(output+1)*4]
        final = operations[-1]['dst']
        for operation in operations:
            step = recurrent['cycles'][operation['cycle']]
            old = operation['dst']
            for write in step['writes']:
                if write['bank'] == old['bank'] and write['addr'] == old['addr']:
                    write.update(final)
            updates[(old['bank'], old['addr'])] = final
            operands = step['bindings']['mac0']
            for port, ref in list(operands.items()):
                if 'bank' in ref and (ref['bank'], ref['addr']) in updates:
                    operands[port] = copy.deepcopy(updates[ref['bank'], ref['addr']])
    assert reduction_signature(graph) == reduction_signature(recurrent)
    assert not schedule_free_isomorphic(graph, recurrent)


def test_analysis_separates_correct_from_structurally_valid_and_logs_all_pairs(tmp_path):
    graph, shifted, split = fixture(), delayed(fixture()), fixture((2, 2))
    def row(method, attempt, seed, item, status):
        path = tmp_path / f'{method}-{attempt}.json'
        if item is not None:
            path.write_text(json.dumps(item))
        return {'method': method, 'attempt': attempt, 'seed': seed, 'status': status,
                'graph_valid': item is not None, 'scheduled_graph_path': str(path)}
    rows = [row('trained', 1, 11, graph, 'correct'), row('trained', 2, 12, split, 'verification_fail'),
            row('untrained', 1, 11, shifted, 'correct'), row('untrained', 2, 12, None, 'rejected')]
    result = analyze_proposals(rows)
    assert result['counts_by_method']['trained']['correct'] == 1
    assert result['counts_by_method']['trained']['structurally_valid'] == 2
    assert result['counts_by_method']['trained']['distinct_correct'] == dict.fromkeys(METRICS, 1)
    assert result['counts_by_method']['trained']['distinct_structurally_valid'] == dict.fromkeys(METRICS, 2)
    assert result['union_distinct_correct'] == {'active_execution': 2, 'schedule_free': 1, 'reduction_expression': 1}
    assert result['counts_by_method']['trained']['correct_reduction_shape_histogram'] == {'A(A(A(P,P),P),P)': 16}
    assert len(result['pairwise']) == 6
    assert result['matched_seed_pairs'][0]['equal'] == {'active_execution': False, 'schedule_free': True, 'reduction_expression': True}
    assert result['matched_seed_pairs'][1]['equal'] == dict.fromkeys(METRICS, None)
    assert result['cross_method_overlap'][0]['shared_correct_class_counts'] == {'active_execution': 0, 'schedule_free': 1, 'reduction_expression': 1}
    assert analyze_proposals(list(reversed(rows))) == result


def test_correct_without_valid_graph_and_duplicate_attempts_fail_closed(tmp_path):
    row = {'method': 'trained', 'attempt': 1, 'seed': 5, 'status': 'correct', 'graph_valid': False}
    with pytest.raises(ValueError, match='cannot lack'):
        analyze_proposals([row])
    with pytest.raises(ValueError, match='identifiers'):
        analyze_proposals([row, row])
