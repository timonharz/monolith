"""Three storage policies on one frozen schedule; no sampling or rescheduling."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path

from .architecture_eda import synthesize_architecture
from .architecture_verification import verify_rtl
from .decoder_fixed_timing import run_fixed_timing
from .decoder_integration import journal, sha, write
from .decoder_physical_evaluation import _audit, _cell_models, _copy, summarize_design
from .storage_policy import apply_policy
from .storage_policy_backend import compile_graph


def freeze(root):
    root = Path(root).resolve()
    if root.exists(): raise ValueError('Use a new experiment directory')
    prior = Path('runs/monolith-decoder-expressibility').resolve()
    for name, expected in json.loads((prior/'artifact-manifest.json').read_text())['files'].items():
        if sha(prior/name) != expected: raise ValueError(f'Prior artifact changed: {name}')
    old = json.loads((prior/'protocol.json').read_text())
    if sha(old['original_model_checkpoint']) != old['model_checkpoint_sha256']:
        raise ValueError('Original model checkpoint changed')
    root.mkdir(parents=True)
    for source, target in [
        (prior/'protocol.json','prior-protocol.json'),
        (prior/'artifact-manifest.json','prior-artifact-manifest.json'),
        (prior/'generated/manual_two_lane/scheduled-graph.json','frozen-scheduled-graph.json'),
        (prior/'generated/manual_two_lane/compiled/architecture.sv','frozen-architecture.sv'),
        (prior/'generated/manual_two_lane/compiled/compile.json','frozen-compile.json'),
        (prior/'designs/manual_two_lane/evaluation.json','prior-evaluation.json'),
        (prior/'inputs/manual-decisions.json','manual-decisions.json'),
        (Path(old['model_checkpoint']),'frozen-model.pt')]:
        _copy(source, root/'inputs'/target)
    choices = dict(policy_order=['A','B','C'], implementation_budget_per_policy=1,
        policies={'A':'Original fresh address for every intermediate.',
                  'B':'Automatic per-bank lowest-free-address allocation after the last read.',
                  'C':'One explicit lane-local scalar register per owner, updated in place.'},
        lane_owners={'temp0':'mac0','temp1':'mac1'},
        invariant='Frozen operations, cycles, unit assignments, final stores, input/output behavior.',
        conflict_policy='Report overlapping live versions; do not reschedule or add registers.',
        no_post_measurement_tuning=True, model_calls=0, training_updates=0)
    write(root/'inputs/storage-choices.json',choices)
    package = root/'audit/runtime/monolith';package.mkdir(parents=True)
    for source in sorted((prior/'audit/runtime/monolith').glob('*.py')):
        _copy(source,package/source.name)
    for name in ('storage_policy.py','storage_policy_backend.py','storage_policy_trace.py','storage_policy_evaluation.py'):
        _copy(Path(__file__).with_name(name),package/name)
    _copy(Path('tests/test_storage_policy.py'),root/'audit/test_storage_policy.py')
    write(root/'audit/runtime-manifest.json',{str(p):sha(p) for p in sorted(package.glob('*.py'))})
    write(root/'input-manifest.json',{str(p.relative_to(root)):sha(p) for p in sorted((root/'inputs').rglob('*')) if p.is_file()})
    library = root/'technology/NangateOpenCellLibrary_typical.lib';_copy(old['liberty'],library)
    designs = [dict(id=key,method='storage_'+key,attempt=1,seed=None,
        artifact_path=str(root/'generated'/key/'artifact.json'),
        graph_path=str(root/'generated'/key/'scheduled-graph.json')) for key in choices['policy_order']]
    protocol = {**old, 'version':'frozen-schedule-storage-policy-v1',
        'frozen_at_utc':datetime.now(timezone.utc).isoformat(), 'designs':designs,
        'runtime_package':str(package), 'runtime_manifest_sha256':sha(root/'audit/runtime-manifest.json'),
        'input_manifest_sha256':sha(root/'input-manifest.json'),
        'candidate_source':str(prior), 'candidate_manifest_sha256':sha(prior/'artifact-manifest.json'),
        'model_checkpoint':str(root/'inputs/frozen-model.pt'),
        'liberty':str(library), 'liberty_sha256':sha(library),
        'scope':'Three storage policies only, frozen 33-cycle manual schedule. Separate from all proposal campaigns.',
        'storage_policy_choices':choices, 'manual_specification_budget':0,
        'attribution':{'model':'Frozen; no calls or updates.',
            'manual':'Previously frozen two-output-lane operation schedule and unit assignments; explicit C lane ownership.',
            'compiler':'B allocates addresses from lifetimes; C validates explicit register bindings. Generic storage-class lowering only.'}}
    write(root/'protocol.json',protocol)
    (root/'protocol.sha256').write_text(sha(root/'protocol.json')+'\n')
    return protocol


def evaluate(design, root, protocol, cells):
    directory=root/'designs'/design['id'];path=directory/'evaluation.json'
    if path.exists():
        record=json.loads(path.read_text())
        for name,digest in record['artifact_sha256'].items():
            if sha(directory/name)!=digest:raise ValueError('Saved evaluation changed')
        return record
    directory.mkdir(parents=True,exist_ok=True)
    record={**design,'record_path':str(path),'status':'running'}
    artifact=json.loads(Path(design['artifact_path']).read_text());files=artifact['rtl_files']
    if len(files)!=1 or sha(files[0])!=design['rtl_sha256']:raise ValueError('Frozen RTL changed')
    journal(root,'evaluation_started',id=design['id'])
    def stage(name, action):
        try:record[name]=action()
        except Exception as error:record.setdefault('stage_errors',{})[name]=f'{type(error).__name__}: {error}'
    stage('verification',lambda:verify_rtl(files,artifact['top'],4,directory/'verification',
        **protocol['verification'],timeout=protocol['timeouts_seconds']['verification'],tool_root=protocol['toolchain']['root']))
    stage('synthesis',lambda:synthesize_architecture(files,artifact['top'],directory/'synthesis',
        liberty=protocol['liberty'],**protocol['mapping'],timeout=protocol['timeouts_seconds']['synthesis'],tool_root=protocol['toolchain']['root']))
    journal(root,'mapping_completed',id=design['id'],status=record.get('synthesis',{}).get('status','error'))
    if record.get('synthesis',{}).get('status')=='complete':
        stage('timing',lambda:run_fixed_timing(record['synthesis']['mapped_verilog'],artifact['top'],protocol['liberty'],
            directory/'timing',constraints=protocol['timing'],executable=protocol['opensta']['executable'],timeout=protocol['timeouts_seconds']['timing']))
        journal(root,'timing_completed',id=design['id'],outcome=record.get('timing',{}).get('outcome','error'))
        stage('mapped_verification',lambda:verify_rtl([record['synthesis']['mapped_verilog'],str(cells)],artifact['top'],4,
            directory/'mapped-verification',**protocol['verification'],timeout=protocol['timeouts_seconds']['verification'],tool_root=protocol['toolchain']['root']))
    from .storage_policy_trace import run_parallel_witness
    stage('trace',lambda:run_parallel_witness(json.loads(Path(design['graph_path']).read_text()),artifact,
        directory/'trace',tool_root=protocol['toolchain']['root']))
    record['status']='error' if record.get('stage_errors') else 'complete'
    if record.get('stage_errors'):record['error']=str(record['stage_errors'])
    record['summary']=summarize_design(record,protocol)
    record['artifact_sha256']={str(p.relative_to(directory)):sha(p) for p in sorted(directory.rglob('*')) if p.is_file() and p.name!='evaluation.json'}
    write(path,record);journal(root,'evaluation_completed',id=design['id'],summary=record['summary'])
    print(json.dumps(record['summary']),flush=True)
    return record


def run(root):
    root=Path(root).resolve();protocol=json.loads((root/'protocol.json').read_text());_audit(root,protocol)
    choices=protocol['storage_policy_choices']
    source=json.loads((root/'inputs/frozen-scheduled-graph.json').read_text())
    resolved=[]
    for design in protocol['designs']:
        key=design['id'];directory=root/'generated'/key
        graph,audit=apply_policy(source,key,lane_owners=choices['lane_owners'])
        write(directory/'storage-allocation.json',audit)
        journal(root,'storage_policy_compiled',id=key,status=audit['status'],conflicts=audit['conflicts'])
        if graph is None: continue
        write(directory/'scheduled-graph.json',graph)
        compiled=compile_graph(graph,directory/'compiled')
        if compiled['status']!='complete':raise ValueError(compiled['analysis'])
        if key=='A' and sha(compiled['rtl_path'])!=sha(root/'inputs/frozen-architecture.sv'):
            raise ValueError('A no longer emits the exact frozen RTL')
        write(directory/'artifact.json',compiled)
        resolved.append({**design,'rtl_sha256':sha(compiled['rtl_path'])})
    write(root/'resolved-designs.json',resolved)
    write(root/'generated-manifest.json',{str(p.relative_to(root)):sha(p) for p in sorted((root/'generated').rglob('*')) if p.is_file()})
    journal(root,'all_storage_candidates_frozen',count=len(resolved),manifest_sha256=sha(root/'generated-manifest.json'))
    _audit(root,protocol)
    cells,export=_cell_models(root,protocol)
    records=[evaluate(design,root,protocol,cells) for design in resolved]
    if sha(protocol['model_checkpoint'])!=protocol['model_checkpoint_sha256'] or sha(protocol['original_model_checkpoint'])!=protocol['model_checkpoint_sha256']:
        raise ValueError('Frozen model identity changed')
    write(root/'summary.json',dict(status='complete',design_count=len(records),results=[r['summary'] for r in records],
        cell_model_export=export,model_calls=0,training_updates=0,rescheduled_operations=0))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',default='runs/monolith-storage-policy')
    parser.add_argument('--freeze',action='store_true');args=parser.parse_args();root=Path(args.run_dir).resolve()
    if args.freeze:
        freeze(root);print(json.dumps({'frozen':str(root),'policies':3}))
    else:
        with (root/'.run.lock').open('a+') as lock:
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(root)
