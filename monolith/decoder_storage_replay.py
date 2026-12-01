"""Replay 24 frozen decoder candidates under compiler storage policies A and B."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path

from .compiler_storage import compile_with_storage_policy
from .decoder_integration import journal, sha, write
from .decoder_physical_evaluation import _audit, _cell_models, _copy, evaluate_design

CAPS=(40000.0,30334.374)
METHODS=('trained','untrained','uniform')


def qualification(record, cap):
    s=record['summary'];area=s.get('mapped_area')
    return bool(s['functional_pass'] and s['timing_pass'] is True and s['cycle_measurements_agree']
        and area is not None and area<=cap)


def scores(records):
    result=[]
    for cap in CAPS:
        for policy in ('A','B'):
            for method in METHODS:
                selected=[r for r in records if r['policy']==policy and r['method']==method]
                qualified=[r for r in selected if qualification(r,cap)]
                best=min(qualified,key=lambda r:(r['summary']['estimated_execution_time_ns'],r['summary']['mapped_area'])) if qualified else None
                result.append(dict(area_cap=cap,policy=policy,method=method,planned=8,evaluated=len(selected),
                    qualified=len(qualified),qualification_fraction_of_all_eight=len(qualified)/8,
                    functional_passes=sum(r['summary']['functional_pass'] for r in selected),
                    timing_passes=sum(r['summary']['timing_pass'] is True for r in selected),
                    area_passes=sum(r['summary']['mapped_area'] is not None and r['summary']['mapped_area']<=cap for r in selected),
                    qualified_attempts=[r['attempt'] for r in qualified],
                    best_qualified_candidate=best['candidate_id'] if best else None,
                    best_qualified_execution_ns=best['summary']['estimated_execution_time_ns'] if best else None))
    return result


def freeze(root):
    root=Path(root).resolve()
    if root.exists():raise ValueError('Use a new experiment directory')
    source=Path('runs/monolith-decoder-physical').resolve()
    storage=Path('runs/monolith-storage-policy').resolve()
    for prior in (source,storage):
        for name,expected in json.loads((prior/'artifact-manifest.json').read_text())['files'].items():
            if sha(prior/name)!=expected:raise ValueError(f'Prior frozen artifact changed: {prior/name}')
    old=json.loads((source/'protocol.json').read_text())
    originals=[d for d in old['designs'] if d['method']!='sequential']
    if Counter(d['method'] for d in originals)!={m:8 for m in METHODS}:raise ValueError('Expected all 24 original candidates')
    proposals=Path('runs/monolith-decoder-comparison').resolve()
    model=json.loads((proposals/'protocol.json').read_text())
    root.mkdir(parents=True)
    for path,name in [(source/'protocol.json','prior-physical-protocol.json'),
        (source/'artifact-manifest.json','prior-physical-manifest.json'),
        (storage/'protocol.json','prior-storage-protocol.json'),
        (storage/'artifact-manifest.json','prior-storage-manifest.json'),
        (proposals/'protocol.json','original-sampling-protocol.json')]:
        _copy(path,root/'inputs/lineage'/name)
    checkpoints=[]
    for field in ('checkpoint','initial_checkpoint'):
        path=Path(model[field]);expected=model[field+'_sha256']
        if sha(path)!=expected:raise ValueError(f'Frozen sampler checkpoint changed: {field}')
        target=root/'inputs/models'/path.name;_copy(path,target)
        checkpoints.append(dict(original_path=str(path),path=str(target),sha256=expected))
    designs=[]
    for original in originals:
        ident=original['id'];target=root/'inputs/candidates'/ident
        for path in sorted((source/'inputs'/ident).rglob('*')):
            if path.is_file():_copy(path,target/path.relative_to(source/'inputs'/ident))
        _copy(source/'designs'/ident/'evaluation.json',target/'prior-evaluation.json')
        for policy in ('A','B'):
            key=f'{policy}/{ident}';generated=root/'generated'/key
            designs.append(dict(id=key,candidate_id=ident,policy=policy,method=original['method'],
                attempt=original['attempt'],seed=original['seed'],
                source_graph_path=str(target/'scheduled-graph.json'),
                frozen_rtl_sha256=original['rtl_sha256'],
                artifact_path=str(generated/'artifact.json'),graph_path=str(generated/'scheduled-graph.json')))
    package=root/'audit/runtime/monolith';package.mkdir(parents=True)
    for path in sorted((source/'audit/runtime/monolith').glob('*.py')):_copy(path,package/path.name)
    # Policy B is the exact allocator measured on the manual schedule.
    _copy(storage/'audit/runtime/monolith/storage_policy.py',package/'storage_policy.py')
    for name in ('compiler_storage.py','decoder_storage_replay.py'):
        _copy(Path(__file__).with_name(name),package/name)
    write(root/'audit/runtime-manifest.json',{str(p):sha(p) for p in sorted(package.glob('*.py'))})
    write(root/'input-manifest.json',{str(p.relative_to(root)):sha(p) for p in sorted((root/'inputs').rglob('*')) if p.is_file()})
    library=root/'technology/NangateOpenCellLibrary_typical.lib';_copy(old['liberty'],library)
    protocol={**old,'version':'frozen-decoder-storage-replay-v1',
        'frozen_at_utc':datetime.now(timezone.utc).isoformat(),'designs':designs,
        'candidate_source':str(source),'candidate_manifest_sha256':sha(source/'artifact-manifest.json'),
        'allocator_source':str(storage),'allocator_manifest_sha256':sha(storage/'artifact-manifest.json'),
        'runtime_package':str(package),'runtime_manifest_sha256':sha(root/'audit/runtime-manifest.json'),
        'input_manifest_sha256':sha(root/'input-manifest.json'),'liberty':str(library),'liberty_sha256':sha(library),
        'sampler_checkpoints':checkpoints,'area_caps':list(CAPS),'mapped_area_cap':CAPS[0],
        'original_candidates':24,'storage_policies':['A','B'],'native_implementations':48,
        'model_calls':0,'training_updates':0,'decoder_address_decisions':0,'new_proposals':0,
        'hardware_repairs':[],'rescheduled_operations':0,'changed_bank_ports':0,'main_campaign_modified':False,
        'execution_order':'Original seed-major trained/untrained/uniform order, A then B for each; native jobs sequential.',
        'stopping_rule':'Compile and freeze all 48 implementations before native evaluation. Evaluate all; retain failures/unknowns. No post-measurement repair, substitution, schedule change or clock relaxation.',
        'scope':'Separate replay of all 24 frozen decoder candidates under compiler-owned A/B storage allocation. No new model sampling or training.',
        'qualification':'Source and mapped correctness, source/mapped cycle agreement, all common fixed-target timing/electrical checks, and mapped area <= the stated cap; denominator is all eight proposals per sampler.',
        'allocator_scope':'Per-bank last-read reuse of intermediate addresses only. All banks, ports, widths, operations, unit bindings, final stores and I/O are preserved.',
        'predeclared_spotlight':'untrained/008: previously 33 cycles with 13 capacitance violations. No assumption of improvement.',
        'attribution':'Schedules and bank movement come from original frozen decoder/composer decisions. Reuse comes from the compiler. Manual-control results are contextual, not neural training gains.'}
    write(root/'protocol.json',protocol);(root/'protocol.sha256').write_text(sha(root/'protocol.json')+'\n')
    return protocol


def run(root):
    root=Path(root).resolve();protocol=json.loads((root/'protocol.json').read_text());_audit(root,protocol)
    resolved_path=root/'resolved-designs.json'
    if resolved_path.exists():
        resolved=json.loads(resolved_path.read_text())
        for filename,expected in json.loads((root/'generated-manifest.json').read_text()).items():
            if sha(root/filename)!=expected:raise ValueError('Previously frozen generated artifact changed')
    else:
        resolved=[]
        for design in protocol['designs']:
            artifact=compile_with_storage_policy(design['source_graph_path'],root/'generated'/design['id'],policy=design['policy'])
            digest=sha(artifact['rtl_path'])
            if design['policy']=='A' and digest!=design['frozen_rtl_sha256']:raise ValueError('Policy A differs from original frozen RTL')
            resolved.append({**design,'rtl_sha256':digest})
            journal(root,'storage_policy_compiled',id=design['id'],rtl_sha256=digest,
                rescheduled_operations=0,changed_bank_ports=0)
        write(resolved_path,resolved)
        write(root/'generated-manifest.json',{str(p.relative_to(root)):sha(p) for p in sorted((root/'generated').rglob('*')) if p.is_file()})
        journal(root,'all_replay_candidates_frozen',count=len(resolved),manifest_sha256=sha(root/'generated-manifest.json'))
    _audit(root,protocol)
    cells,export=_cell_models(root,protocol);records=[]
    for design in resolved:
        records.append(evaluate_design(design,root,protocol,cells))
        write(root/'progress.json',dict(completed=len(records),total=len(resolved),last_id=design['id'],
            last_summary=records[-1]['summary'],scores=scores(records)))
    for checkpoint in protocol['sampler_checkpoints']:
        if sha(checkpoint['path'])!=checkpoint['sha256']:raise ValueError('Frozen model snapshot changed')
    write(root/'summary.json',dict(status='complete',version=protocol['version'],design_count=len(records),
        results=[{**r['summary'],'policy':r['policy'],'candidate_id':r['candidate_id']} for r in records],
        scores=scores(records),cell_model_export=export,model_calls=0,training_updates=0,new_proposals=0,
        rescheduled_operations=0,changed_bank_ports=0))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',default='runs/monolith-decoder-storage-replay')
    parser.add_argument('--freeze',action='store_true');args=parser.parse_args();root=Path(args.run_dir).resolve()
    if args.freeze:
        freeze(root);print(json.dumps({'frozen':str(root),'candidates':24,'implementations':48}))
    else:
        with (root/'.run.lock').open('a+') as lock:
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(root)
