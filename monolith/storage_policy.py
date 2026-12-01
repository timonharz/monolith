"""Storage-only allocation on a frozen scheduled graph, with versioned liveness.

Reads occur at phase 2*c, writes at phase 2*c+1. A last read in the
overwrite cycle therefore permits reuse; a later read never does.
No scheduler or arithmetic rewrite is invoked by this module.
"""
from __future__ import annotations

from collections import defaultdict
import copy
import hashlib
import json


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def intermediate_banks(graph):
    outputs = {ref['bank'] for ref in graph['outputs']}
    return {b['id'] for b in graph['banks'] if not b.get('tensor') and b['id'] not in outputs}


def references(step):
    for unit, operands in step['bindings'].items():
        for port, ref in operands.items():
            yield ('bindings', unit, port), ref
    for index, write in enumerate(step.get('writes', [])):
        yield ('writes', index, 'value'), write['value']


def lifetimes(graph):
    selected = intermediate_banks(graph)
    state, values, reads = {}, {}, []
    for bank in graph['banks']:
        if bank['id'] not in selected:
            continue
        if 'init' in bank:
            for address in range(bank['depth']):
                name = f"init:{bank['id']}:{address}"
                state[bank['id'], address] = name
                values[name] = dict(id=name, bank=bank['id'], original_address=address,
                    birth_cycle=-1, birth_phase=-1, last_read_cycle=None, end_phase=-1,
                    write_index=None, producer=None, uses=[])
    for cycle, step in enumerate(graph['cycles']):
        for path, ref in references(step):
            if ref.get('bank') not in selected:
                continue
            name = state.get((ref['bank'], ref['addr']))
            if name is None:
                raise ValueError(f'Uninitialized intermediate read: cycle {cycle}, {path}')
            use = dict(cycle=cycle, phase=2*cycle, path=list(path), value_id=name)
            values[name]['uses'].append(use)
            values[name]['last_read_cycle'] = cycle
            values[name]['end_phase'] = 2*cycle
            reads.append(use)
        for index, write in enumerate(step.get('writes', [])):
            if write['bank'] not in selected:
                continue
            name = f'write:{cycle}:{index}'
            values[name] = dict(id=name, bank=write['bank'], original_address=write['addr'],
                birth_cycle=cycle, birth_phase=2*cycle+1, end_phase=2*cycle+1,
                last_read_cycle=None, write_index=index, producer=copy.deepcopy(write['value']), uses=[])
            state[write['bank'], write['addr']] = name
    values = [v for v in values.values() if v['birth_cycle'] >= 0 or v['uses']]
    peaks = {bank:max((sum(v['bank']==bank and v['birth_phase']<=phase<=v['end_phase'] for v in values)
                       for phase in range(-1, 2*len(graph['cycles']))), default=0) for bank in sorted(selected)}
    return dict(values=values, reads=reads, intermediate_banks=sorted(selected), peak_live_per_bank=peaks,
        peak_live_total=max((sum(v['birth_phase']<=phase<=v['end_phase'] for v in values)
            for phase in range(-1, 2*len(graph['cycles']))), default=0),
        phase_semantics='At cycle c all reads are phase 2*c; nonblocking writes are phase 2*c+1.')


def allocate_addresses(values):
    """Deterministic lowest-free-word allocation independently in each bank."""
    ends, assignments = defaultdict(list), {}
    for value in sorted(values, key=lambda v:(v['birth_phase'], v['id'])):
        slots = ends[value['bank']]
        address = next((i for i,end in enumerate(slots) if end < value['birth_phase']), len(slots))
        if address == len(slots):
            slots.append(value['end_phase'])
        else:
            slots[address] = value['end_phase']
        assignments[value['id']] = address
    return assignments, {bank:max(1,len(slots)) for bank,slots in ends.items()}


def allocation_conflicts(values, assignments):
    conflicts = []
    for index, left in enumerate(values):
        for right in values[index+1:]:
            if left['bank'] != right['bank'] or assignments[left['id']] != assignments[right['id']]:
                continue
            start, end = max(left['birth_phase'],right['birth_phase']), min(left['end_phase'],right['end_phase'])
            if start <= end:
                conflicts.append(dict(bank=left['bank'], address=assignments[left['id']],
                    left=left['id'], right=right['id'], overlap_phases=[start,end],
                    left_last_read=left['last_read_cycle'], right_last_read=right['last_read_cycle']))
    return conflicts


def semantic_schedule(graph):
    """Normalize only intermediate addresses to the identities of their writes."""
    selected = intermediate_banks(graph)
    state = {(b['id'],a):f"init:{b['id']}:{a}" for b in graph['banks'] if b['id'] in selected
             and 'init' in b for a in range(b['depth'])}
    schedule = []
    for cycle, original in enumerate(graph['cycles']):
        step = copy.deepcopy(original)
        for path, ref in references(step):
            if ref.get('bank') in selected:
                name = state.get((ref['bank'],ref['addr']))
                if name is None: raise ValueError('Read from an uninitialized physical slot')
                ref.clear(); ref['value_id'] = name
        for index, write in enumerate(step.get('writes', [])):
            if write['bank'] in selected:
                source = original['writes'][index]
                name = f'write:{cycle}:{index}'
                state[source['bank'],source['addr']] = name
                write.pop('addr'); write['value_id'] = name
        schedule.append(step)
    return dict(schema=graph['schema'], size=graph['size'], units=graph['units'],
        fixed_banks=[b for b in graph['banks'] if b['id'] not in selected],
        cycles=schedule, outputs=graph['outputs'])


def apply_policy(graph, policy, *, lane_owners=None):
    if policy not in ('A','B','C'): raise ValueError('Unknown policy')
    result = copy.deepcopy(graph)
    live = lifetimes(graph)
    values = live['values']
    if policy == 'A':
        assignment = {v['id']:v['original_address'] for v in values}
        depths = {b['id']:b['depth'] for b in graph['banks'] if b['id'] in live['intermediate_banks']}
    elif policy == 'B':
        assignment, depths = allocate_addresses(values)
    else:
        if set(lane_owners or {}) != set(live['intermediate_banks']):
            raise ValueError('C needs an explicit owner for every intermediate bank')
        if len(set(lane_owners.values())) != len(lane_owners):
            raise ValueError('Lane-local registers require independent owners')
        for value in values:
            if value['producer'] and value['producer'] != {'unit':lane_owners[value['bank']]}:
                raise ValueError(f"Nonlocal producer for {value['id']}")
            if any(use['path'][:2] != ['bindings',lane_owners[value['bank']]] for use in value['uses']):
                raise ValueError(f"Nonlocal consumer for {value['id']}")
        assignment = {v['id']:0 for v in values}
        depths = {bank:1 for bank in live['intermediate_banks']}
    conflicts = allocation_conflicts(values, assignment)
    audit = dict(policy=policy, liveness=live, assignments=assignment, depths=depths, conflicts=conflicts,
        rescheduled_operations=0, changed_unit_assignments=0, changed_final_stores=0)
    if conflicts:
        return None, {**audit, 'status':'infeasible', 'reason':'Overlapping live values assigned to the same word; schedule is not changed.'}
    for use in live['reads']:
        path = use['path']; ref = result['cycles'][use['cycle']]
        for component in path: ref = ref[component]
        ref['addr'] = assignment[use['value_id']]
    for value in values:
        if value['birth_cycle'] >= 0:
            result['cycles'][value['birth_cycle']]['writes'][value['write_index']]['addr'] = assignment[value['id']]
    for bank in result['banks']:
        if bank['id'] in depths:
            bank['depth'] = depths[bank['id']]
            if policy == 'C':
                bank.update(storage_class='local_register', owner_unit=lane_owners[bank['id']])
    before, after = semantic_schedule(graph), semantic_schedule(result)
    if before != after:
        raise ValueError('Storage mapping changed a value dependency, operation, unit, final store, or I/O binding')
    audit.update(status='complete', schedule_before_sha256=digest(before), schedule_after_sha256=digest(after),
        invariant='All value dependencies, cycle bindings, units, final stores, input banks and output bindings are identical.')
    return result, audit
