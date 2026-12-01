"""Exact live-datapath identities and explicit coarse reduction descriptors.

``analyze_proposals(rows)`` accepts the comparison runner's saved attempt rows.
It never samples, compiles, simulates or infers numerical correctness. A correct
design is counted only when the runner records ``status == 'correct'``.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import copy
import hashlib
from itertools import combinations
import json
from pathlib import Path
import warnings

import networkx as nx

from .corpus_scaling_backend import validate_graph
from .corpus_scaling_identity import active_execution_graph, active_fingerprint, active_isomorphic


VERSION = 'decoder-comparison-identity-v1'
METRICS = ('active_execution', 'schedule_free', 'reduction_expression')
DEFINITIONS = {
    'active_execution': 'Existing exact active execution graph isomorphism: contributing dependency events, absolute compute/publication cycles, bank and unit sharing, storage aliasing, tensor/output identities, ports and widths. Ignores names, hierarchy cosmetics, unused hardware and existing zero/wire simplifications.',
    'schedule_free': 'Exact isomorphism of the same live incidence graph after removing only cycle and publication_cycle node-label fields. Preserves dependencies, versioned register writes, resource sharing, slot aliasing, tensor/output identities, ports and widths.',
    'reduction_expression': 'All output expressions in output order. Canonical commutative add/mul child order; no reassociation. Preserves input tensor indices and arithmetic result widths. Removes storage, timing and resource identity; propagates constants and removes zero adds, zero products and widening wires. A coarse reduction descriptor, not complete algebraic equivalence or novelty.',
    'reduction_shape': 'Per-output expression shape with tensor/index/width labels omitted; every input pair multiplication is a product leaf. Binary add children are sorted but never reassociated. This is a coarse histogram, not the distinct-datapath criterion.'}


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def schedule_free_execution_graph(graph):
    """Return live incidence graph with time labels removed, nothing else."""
    result = active_execution_graph(graph)
    for _, attributes in result.nodes(data=True):
        label = json.loads(attributes['label'])
        label.pop('cycle', None)
        label.pop('publication_cycle', None)
        attributes['label'] = _json(label)
    return result


def _graph_fingerprint(graph, kind):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        digest = nx.weisfeiler_lehman_graph_hash(graph, node_attr='label', edge_attr='label', iterations=4)
    return _digest([VERSION, kind, graph.number_of_nodes(), graph.number_of_edges(), digest])


def schedule_free_fingerprint(graph):
    """Shortlist only: hash equality is always followed by exact isomorphism."""
    return _graph_fingerprint(schedule_free_execution_graph(graph), 'schedule_free')


def _isomorphic(left, right):
    return nx.is_isomorphic(left, right,
        node_match=nx.algorithms.isomorphism.categorical_node_match('label', None),
        edge_match=nx.algorithms.isomorphism.categorical_edge_match('label', None))


def schedule_free_isomorphic(left, right):
    return _isomorphic(schedule_free_execution_graph(left), schedule_free_execution_graph(right))


def reduction_signature(graph):
    """Symbolically follow pre-edge values; do not calculate a witness trace.

    Each expression includes its arithmetic output width, so finite-width
    intermediate arithmetic is not falsely declared equivalent. Widening
    wires/registers preserve the signed value and are omitted. Constant folding
    is bounded integer arithmetic, not evaluation on any testbench input.
    """
    if graph.get('schema') != 'corpus-scaling-scheduled-v1':
        raise ValueError('Reduction descriptors require scheduled-v1 graphs')
    report = validate_graph(graph)
    if not report['valid']:
        raise ValueError('Invalid scheduled graph: ' + '; '.join(report['errors']))
    banks = {bank['id']: bank for bank in graph['banks']}
    units = {unit['id']: unit for unit in graph['units']}
    state = {}

    def constant(value, width):
        value = (value + (1 << (width-1))) % (1 << width) - (1 << (width-1))
        return {'op': 'const', 'value': value}, value

    for name, bank in banks.items():
        for address in range(bank['depth']):
            if bank.get('tensor'):
                state[name, address] = ({'op': 'input', 'tensor': bank['tensor'],
                    'index': bank['tensor_indices'][str(address)], 'width': bank['width']}, None)
            elif 'init' in bank:
                state[name, address] = constant(bank['init'], bank['width'])

    def read(ref, values):
        if 'bank' in ref:
            return state[ref['bank'], ref['addr']]
        if 'unit' in ref:
            return values[ref['unit']]
        return constant(ref['const'], ref['width'])

    for cycle, step in enumerate(graph['cycles']):
        values = {}
        for name in report['unit_orders'][cycle]:
            unit, binding = units[name], step['bindings'][name]
            a = read(binding['a'], values)
            if unit['kind'] == 'sext':
                values[name] = a
                continue
            b = read(binding['b'], values)
            if a[1] is not None and b[1] is not None:
                values[name] = constant(a[1]*b[1] if unit['kind'] == 'mul' else a[1]+b[1], unit['width'])
            elif unit['kind'] == 'mul' and (a[1] == 0 or b[1] == 0):
                values[name] = constant(0, unit['width'])
            elif unit['kind'] == 'add' and (a[1] == 0 or b[1] == 0):
                values[name] = b if a[1] == 0 else a
            else:
                values[name] = ({'op': unit['kind'], 'width': unit['width'],
                    'args': sorted([a[0], b[0]], key=_json)}, None)
        # Reads above and copies below all see pre-edge state, including when
        # a different same-edge write targets an operand's physical address.
        updates = {(write['bank'], write['addr']): read(write['value'], values)
                   for write in step.get('writes', [])}
        state.update(updates)
    return {'size': graph['size'], 'input_bits': 8, 'output_bits': 32, 'signed': True,
            'outputs': [copy.deepcopy(state[ref['bank'], ref['addr']][0]) for ref in graph['outputs']]}


def reduction_shape(expression):
    """Canonical coarse add tree, collapsing a multiplication to a product leaf."""
    kind = expression['op']
    if kind == 'mul':
        # All generated task products are input*input. Keep compound multiply
        # structure if someone supplies a wider grammar to this helper later.
        if all(child['op'] == 'input' for child in expression['args']):
            return 'P'
        return 'M(' + ','.join(sorted(reduction_shape(child) for child in expression['args'])) + ')'
    if kind == 'add':
        return 'A(' + ','.join(sorted(reduction_shape(child) for child in expression['args'])) + ')'
    if kind == 'input':
        return 'I'
    return 'C'


def analyze_proposals(rows):
    """Analyze saved attempts and compare every available scheduled graph.

    Required row fields: method, attempt, seed, status, graph_valid, and (for
    graph_valid rows) scheduled_graph_path. Paths point to the exact graph
    passed to the backend. All attempts remain in the output; invalid attempts
    never contribute a distinct graph. Correct and merely structural counts are
    reported separately. Pairwise and class decisions use exact comparisons;
    fingerprints are shortlist keys only.
    """
    rows = sorted(copy.deepcopy(rows), key=lambda row: (row['method'], row['attempt']))
    keys = [(row['method'], row['attempt']) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError('Attempt identifiers must be unique within each method')
    seeds = [(row['method'], row['seed']) for row in rows]
    if len(seeds) != len(set(seeds)):
        raise ValueError('Matched-seed comparison requires unique seeds within each method')
    graphs, free_graphs, expressions, descriptors = {}, {}, {}, []
    for row in rows:
        name = f"{row['method']}/{row['attempt']:03d}"
        item = {'id': name, 'method': row['method'], 'attempt': row['attempt'], 'seed': row['seed'],
                'status': row['status'], 'graph_valid': row.get('graph_valid') is True,
                'correct': row['status'] == 'correct'}
        if item['correct'] and not item['graph_valid']:
            raise ValueError('A correct result cannot lack a valid scheduled graph')
        if item['graph_valid']:
            graph = json.loads(Path(row['scheduled_graph_path']).read_text())
            if graph.get('schema') != 'corpus-scaling-scheduled-v1':
                raise ValueError('Comparison requires the accepted backend schema')
            expression = reduction_signature(graph)
            free = schedule_free_execution_graph(graph)
            graphs[name], free_graphs[name], expressions[name] = graph, free, expression
            item['fingerprints'] = {
                'active_execution': active_fingerprint(graph),
                'schedule_free': _graph_fingerprint(free, 'schedule_free'),
                'reduction_expression': _digest(expression)}
            item['reduction_outputs'] = expression['outputs']
            item['reduction_shapes'] = [reduction_shape(expr) for expr in expression['outputs']]
        descriptors.append(item)
    if len({graph['size'] for graph in graphs.values()}) > 1:
        raise ValueError('A matched-task comparison cannot mix matrix sizes')

    def same(metric, left, right):
        if metric == 'active_execution':
            return active_isomorphic(graphs[left], graphs[right])
        if metric == 'schedule_free':
            return _isomorphic(free_graphs[left], free_graphs[right])
        return expressions[left] == expressions[right]

    classes = {}
    for metric in METRICS:
        groups, shortlist = [], defaultdict(list)
        for item in descriptors:
            if not item['graph_valid']:
                continue
            fingerprint = item['fingerprints'][metric]
            group = next((group for group in shortlist[fingerprint]
                          if same(metric, group['representative'], item['id'])), None)
            if group is None:
                group = {'id': f'{metric}/{len(groups)+1:03d}', 'representative': item['id'],
                         'members': [], 'correct_members': []}
                groups.append(group)
                shortlist[fingerprint].append(group)
            group['members'].append(item['id'])
            if item['correct']:
                group['correct_members'].append(item['id'])
            item.setdefault('class_ids', {})[metric] = group['id']
        classes[metric] = groups

    def equality(left, right):
        return {metric: (left['class_ids'][metric] == right['class_ids'][metric]
                         if left['graph_valid'] and right['graph_valid'] else None) for metric in METRICS}

    pairwise = [{'left': left['id'], 'right': right['id'], 'both_correct': left['correct'] and right['correct'],
                 'equal': equality(left, right)} for left, right in combinations(descriptors, 2)]
    methods = sorted({item['method'] for item in descriptors})
    counts, correct_sets = {}, {}
    for method in methods:
        selected = [item for item in descriptors if item['method'] == method]
        valid = [item for item in selected if item['graph_valid']]
        correct = [item for item in selected if item['correct']]
        correct_sets[method] = {metric: {item['class_ids'][metric] for item in correct} for metric in METRICS}
        counts[method] = {'attempted': len(selected), 'structurally_valid': len(valid), 'correct': len(correct),
            'distinct_structurally_valid': {metric: len({item['class_ids'][metric] for item in valid}) for metric in METRICS},
            'distinct_correct': {metric: len(correct_sets[method][metric]) for metric in METRICS},
            'correct_output_count': sum(len(item['reduction_shapes']) for item in correct),
            'correct_reduction_shape_histogram': dict(sorted(Counter(shape for item in correct for shape in item['reduction_shapes']).items()))}
    overlaps, matched = [], []
    for left, right in combinations(methods, 2):
        overlaps.append({'left': left, 'right': right,
            'shared_correct_class_counts': {metric: len(correct_sets[left][metric] & correct_sets[right][metric]) for metric in METRICS},
            'shared_correct_class_ids': {metric: sorted(correct_sets[left][metric] & correct_sets[right][metric]) for metric in METRICS}})
        left_seeds = {item['seed']: item for item in descriptors if item['method'] == left}
        right_seeds = {item['seed']: item for item in descriptors if item['method'] == right}
        for seed in sorted(set(left_seeds) & set(right_seeds)):
            a, b = left_seeds[seed], right_seeds[seed]
            matched.append({'left': a['id'], 'right': b['id'], 'seed': seed,
                            'left_correct': a['correct'], 'right_correct': b['correct'], 'equal': equality(a, b)})
    return {'version': VERSION, 'definitions': DEFINITIONS, 'proposals': descriptors, 'classes': classes,
            'counts_by_method': counts, 'pairwise': pairwise, 'matched_seed_pairs': matched,
            'cross_method_overlap': overlaps,
            'union_distinct_structurally_valid': {metric: len(classes[metric]) for metric in METRICS},
            'union_distinct_correct': {metric: sum(bool(group['correct_members']) for group in classes[metric]) for metric in METRICS},
            'scope': 'Structural identity and coarse symbolic descriptors only. Correctness is inherited solely from independently verified runner status. No novelty, trained advantage or generalization inference.'}
