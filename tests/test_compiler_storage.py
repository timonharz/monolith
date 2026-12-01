import copy
import json
from pathlib import Path
import tempfile
import unittest

from monolith.compiler_storage import compile_with_storage_policy, port_usage
from monolith.corpus_scaling_backend import validate_graph
from monolith.storage_policy import apply_policy, semantic_schedule

ROOT=Path(__file__).resolve().parents[1]
INPUTS=ROOT/'inputs/candidates'
if not INPUTS.exists():INPUTS=ROOT/'runs/monolith-decoder-physical/inputs'


class CompilerStorageTests(unittest.TestCase):
    def test_all_24_preserve_dependencies_units_banks_and_ports(self):
        count=0
        for method in ('trained','untrained','uniform'):
            for number in range(1,9):
                original=json.loads((INPUTS/method/f'{number:03d}/scheduled-graph.json').read_text())
                before=copy.deepcopy(original);result,audit=apply_policy(original,'B')
                self.assertEqual(original,before)
                self.assertEqual(audit['conflicts'],[])
                self.assertEqual(semantic_schedule(original),semantic_schedule(result))
                self.assertEqual(port_usage(original),port_usage(result))
                self.assertTrue(validate_graph(result)['valid'])
                self.assertEqual([{k:v for k,v in b.items() if k!='depth'} for b in original['banks']],
                                 [{k:v for k,v in b.items() if k!='depth'} for b in result['banks']])
                count+=1
        self.assertEqual(count,24)

    def test_compiler_defaults_to_reuse_and_resumes_exact_artifact(self):
        path=INPUTS/'untrained/008/scheduled-graph.json'
        with tempfile.TemporaryDirectory() as d:
            first=compile_with_storage_policy(path,d)
            self.assertEqual(first['storage_policy'],'B')
            graph=json.loads((Path(d)/'scheduled-graph.json').read_text())
            self.assertEqual(sum(b['depth'] for b in graph['banks'] if b['id'].startswith('temp')),13)
            before=(Path(d)/'artifact.json').read_bytes()
            second=compile_with_storage_policy(path,d)
            self.assertEqual(first,second)
            self.assertEqual((Path(d)/'artifact.json').read_bytes(),before)

    def test_reuse_cannot_authorize_a_second_write_port(self):
        graph=json.loads((INPUTS/'untrained/008/scheduled-graph.json').read_text())
        bank=next(b for b in graph['banks'] if b['id']=='temp0')
        step=next(s for s in graph['cycles'] if any(w['bank']=='temp0' for w in s['writes']))
        duplicate=copy.deepcopy(next(w for w in step['writes'] if w['bank']=='temp0'))
        duplicate['addr']=bank['depth'];bank['depth']+=1;step['writes'].append(duplicate)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,'Declared write ports exceeded'):
                compile_with_storage_policy(graph,d)


if __name__=='__main__':unittest.main()
