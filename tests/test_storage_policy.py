import copy
import json
from pathlib import Path
import unittest

from monolith.storage_policy import allocate_addresses, allocation_conflicts, apply_policy, lifetimes, semantic_schedule
from monolith import corpus_scaling_backend as original_backend
from monolith import storage_policy_backend as backend


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'inputs/frozen-scheduled-graph.json'
if not SOURCE.is_file():
    SOURCE = ROOT/'runs/monolith-decoder-expressibility/generated/manual_two_lane/scheduled-graph.json'


class StoragePolicyTests(unittest.TestCase):
    def test_frozen_schedule_and_original_emission(self):
        graph = json.loads(SOURCE.read_text())
        for policy in 'ABC':
            result, audit = apply_policy(graph, policy, lane_owners={'temp0':'mac0','temp1':'mac1'})
            self.assertEqual(audit['conflicts'], [])
            self.assertEqual(audit['liveness']['peak_live_total'], 2)
            self.assertEqual(semantic_schedule(result), semantic_schedule(graph))
            self.assertTrue(backend.validate_graph(result)['valid'])
            expected = 48 if policy == 'A' else 2
            self.assertEqual(sum(b['depth'] for b in result['banks'] if b['id'].startswith('temp')), expected)
            if policy == 'A':
                self.assertEqual(result, graph)
            if policy in ('A','B'):
                self.assertEqual(backend._lower(result, backend.validate_graph(result))[0],
                                 original_backend._lower(result, original_backend.validate_graph(result))[0])

    def test_last_read_on_overwrite_cycle_is_safe(self):
        values = [dict(id='old',bank='t',birth_phase=1,end_phase=2,last_read_cycle=1),
                  dict(id='new',bank='t',birth_phase=3,end_phase=4,last_read_cycle=2)]
        assignment, depths = allocate_addresses(values)
        self.assertEqual(depths, {'t':1})
        self.assertEqual(allocation_conflicts(values, assignment), [])

    def test_overlapping_live_values_and_simultaneous_writes_do_not_alias(self):
        for new_birth in (1,3):
            values = [dict(id='old',bank='t',birth_phase=1,end_phase=4,last_read_cycle=2),
                      dict(id='new',bank='t',birth_phase=new_birth,end_phase=6,last_read_cycle=3)]
            assignment, depths = allocate_addresses(values)
            self.assertEqual(depths, {'t':2})
            conflict = allocation_conflicts(values, {'old':0,'new':0})
            self.assertEqual((conflict[0]['left'],conflict[0]['right']), ('old','new'))

    def test_c_rejects_live_overlap_without_rescheduling(self):
        graph = json.loads(SOURCE.read_text())
        # Keep the first partial live past the second partial's birth.
        graph['cycles'][2]['bindings']['mac0']['b']['addr'] = 0
        before = copy.deepcopy(graph)
        result, audit = apply_policy(graph, 'C', lane_owners={'temp0':'mac0','temp1':'mac1'})
        self.assertIsNone(result)
        self.assertEqual(audit['status'], 'infeasible')
        self.assertEqual(audit['conflicts'][0]['left'], 'write:0:0')
        self.assertEqual(audit['conflicts'][0]['right'], 'write:1:0')
        self.assertEqual(graph, before)

    def test_wrong_address_changes_version_dependency(self):
        graph = json.loads(SOURCE.read_text())
        damaged = copy.deepcopy(graph)
        damaged['cycles'][2]['bindings']['mac0']['b']['addr'] = 0
        self.assertNotEqual(semantic_schedule(graph), semantic_schedule(damaged))

    def test_scalar_storage_rejects_non_scalar_or_input(self):
        graph = json.loads(SOURCE.read_text())
        graph['banks'][-1]['storage_class'] = 'local_register'
        self.assertFalse(backend.validate_graph(graph)['valid'])
        graph = json.loads(SOURCE.read_text())
        graph['banks'][0]['storage_class'] = 'local_register'
        self.assertFalse(backend.validate_graph(graph)['valid'])


if __name__ == '__main__': unittest.main()
