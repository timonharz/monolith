"""One frozen non-learned two-multiplier control against frozen Trained002."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import shutil

from .architecture_eda import synthesize_architecture
from .architecture_verification import verify_rtl
from .decoder_fixed_timing import run_fixed_timing
from .decoder_integration import journal, sha, write
from .decoder_physical_evaluation import _audit, _cell_models, _copy, summarize_design


def freeze(root):
    root=Path(root).resolve()
    if root.exists():raise ValueError('Use a new experiment directory')
    prior=Path('runs/monolith-decoder-physical').resolve()
    for name,digest in json.loads((prior/'artifact-manifest.json').read_text())['files'].items():
        if sha(prior/name)!=digest:raise ValueError(f'Prior frozen artifact changed: {name}')
    old=json.loads((prior/'protocol.json').read_text())
    original=json.loads((prior/'designs/trained/002/evaluation.json').read_text())
    if original['summary']['mapped_area']!=30334.374 or original['summary']['timing_pass'] is not True:
        raise ValueError('Unexpected frozen Trained002 identity or result')
    root.mkdir(parents=True)
    for source,name in [(prior/'protocol.json','prior-protocol.json'),
        (prior/'artifact-manifest.json','prior-artifact-manifest.json'),
        (prior/'designs/trained/002/evaluation.json','prior-trained002.json'),
        (Path('docs/superpowers/specs/2026-11-01-two-multiplier-reference-design.md'),'design.md')]:
        _copy(source,root/'inputs/lineage'/name)
    trained=root/'inputs/trained002'
    for path in sorted((prior/'inputs/trained/002').rglob('*')):
        if path.is_file():_copy(path,trained/path.relative_to(prior/'inputs/trained/002'))
    artifact=json.loads((trained/'artifact.json').read_text())
    artifact.update(rtl_files=[str(trained/'compiled/architecture.sv')],rtl_path=str(trained/'compiled/architecture.sv'))
    write(trained/'artifact.json',artifact)

    ref=root/'inputs/two_multiplier';ref.mkdir(parents=True)
    _copy(prior/'inputs/sequential/UPSTREAM_LICENSE',ref/'UPSTREAM_LICENSE')
    _copy(prior/'inputs/sequential/adapter.sv',ref/'original-adapter.sv')
    _copy(Path(__file__).parent/'rtl/two_multiplier_reference.sv',ref/'core.sv')
    adapter=(ref/'original-adapter.sv').read_text()
    adapter=adapter.replace('Original sequential_matmul arithmetic and scheduling are unchanged.',
        'Adapter logic retained for the non-learned two-output-lane control.')
    adapter=adapter.replace('Original core has','Two-lane core has').replace('Both originals snapshot operands','The core snapshots operands')
    adapter=adapter.replace('sequential_matmul #(', 'two_multiplier_matmul #(').replace(')) original (',')) core (')
    if 'two_multiplier_matmul #(' not in adapter or ')) core (' not in adapter:
        raise ValueError('Adapter instance transformation failed')
    (ref/'adapter.sv').write_text(adapter)
    license_text='\n'.join('// '+line for line in (ref/'UPSTREAM_LICENSE').read_text().splitlines())
    rtl=license_text+'\n\n'+(ref/'core.sv').read_text()+'\n'+adapter
    (ref/'design.sv').write_text(rtl)
    write(ref/'artifact.json',{'status':'complete','top':'monolith_matmul','size':4,
        'rtl_files':[str(ref/'design.sv')],'rtl_path':str(ref/'design.sv'),
        'rtl_sha256':sha(ref/'design.sv'),'training_eligible':False,
        'reference_class':'non_learned_two_output_lanes','allocated_multipliers':2,
        'expected_latency_cycles':42,'post_freeze_repairs':[],
        'provenance':'New control requested by user; extends sequential MAC with a second output lane. Original MIT notice retained.'})
    designs=[{'id':'two_multiplier','method':'two_multiplier','attempt':1,'seed':None,
        'artifact_path':str(ref/'artifact.json'),'graph_path':None,'rtl_sha256':sha(ref/'design.sv')},
        {'id':'trained002','method':'trained','attempt':2,'seed':110101,
        'artifact_path':str(trained/'artifact.json'),'graph_path':str(trained/'scheduled-graph.json'),
        'rtl_sha256':sha(trained/'compiled/architecture.sv')}]
    package=root/'audit/runtime/monolith';package.mkdir(parents=True)
    # Reuse the completed experiment's exact native policy/verification code.
    for path in sorted((prior/'audit/runtime/monolith').glob('*.py')):_copy(path,package/path.name)
    for name in ('two_multiplier_evaluation.py','two_multiplier_trace.py'):
        _copy(Path(__file__).with_name(name),package/name)
    runtime={str(p):sha(p) for p in sorted(package.glob('*.py'))}
    write(root/'audit/runtime-manifest.json',runtime)
    inputs={str(p.relative_to(root)):sha(p) for p in sorted((root/'inputs').rglob('*')) if p.is_file()}
    write(root/'input-manifest.json',inputs)
    lib=root/'technology/NangateOpenCellLibrary_typical.lib';_copy(old['liberty'],lib)
    protocol={**old,'version':'non-learned-two-multiplier-control-v1',
        'frozen_at_utc':datetime.now(timezone.utc).isoformat(),'designs':designs,
        'runtime_package':str(package),'runtime_manifest_sha256':sha(root/'audit/runtime-manifest.json'),
        'input_manifest_sha256':sha(root/'input-manifest.json'),'mapped_area_cap':30334.374,
        'liberty':str(lib),'liberty_sha256':sha(lib),'candidate_source':str(prior),
        'scope':'One fixed non-learned two-output-lane control versus byte-frozen Trained002. Separate from both earlier campaigns.',
        'candidate_manifest_sha256':sha(prior/'artifact-manifest.json'),
        'reference_budget':1,'learned_proposals_added':0,'new_proposals':0,'hardware_repairs':[],
        'measurement':{**old['measurement'],'area_policy':'Exact cap30334.374 applies equally; run STA even if area exceeds cap. Cap is an eligibility threshold, not a per-design synthesis optimization target.'},
        'attribution':{'reference_architecture':'Explicit non-learned two-output-lane choice, not decoded or searched.',
            'reference_compiler':'Same frozen frontend, Yosys/ABC mapping and library; no custom buffering or retiming.',
            'trained_architecture':'Original model decisions and prior compiler actions are frozen, with no new sampling or RTL change.'}}
    write(root/'protocol.json',protocol);(root/'protocol.sha256').write_text(sha(root/'protocol.json')+'\n')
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
    def trace():
        if design['graph_path']:
            from .decoder_parallel_trace import run_parallel_witness
            return run_parallel_witness(json.loads(Path(design['graph_path']).read_text()),artifact,directory/'trace',tool_root=protocol['toolchain']['root'])
        from .two_multiplier_trace import run_two_multiplier_witness
        return run_two_multiplier_witness(artifact,directory/'trace',tool_root=protocol['toolchain']['root'])
    stage('trace',trace)
    record['status']='error' if record.get('stage_errors') else 'complete'
    if record.get('stage_errors'):record['error']=str(record['stage_errors'])
    record['summary']=summarize_design(record,protocol)
    record['artifact_sha256']={str(p.relative_to(directory)):sha(p) for p in sorted(directory.rglob('*')) if p.is_file() and p.name!='evaluation.json'}
    write(path,record);journal(root,'evaluation_completed',id=design['id'],summary=record['summary'])
    print(json.dumps(record['summary']),flush=True)
    return record


def run(root):
    root=Path(root).resolve();protocol=json.loads((root/'protocol.json').read_text());_audit(root,protocol)
    cells,export=_cell_models(root,protocol)
    records=[evaluate(d,root,protocol,cells) for d in protocol['designs']]
    result={'status':'complete','version':protocol['version'],'design_count':2,
        'results':[r['summary'] for r in records],'cell_model_export':export,
        'new_learned_proposals':0,'new_non_learned_implementations':1,'hardware_repairs':[]}
    write(root/'summary.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',default='runs/monolith-two-multiplier-control')
    parser.add_argument('--freeze',action='store_true');args=parser.parse_args();root=Path(args.run_dir).resolve()
    if args.freeze:
        p=freeze(root);print(json.dumps({'frozen':str(root),'designs':len(p['designs'])}))
    else:
        with (root/'.run.lock').open('a+') as lock:
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            print(json.dumps({'status':run(root)['status']}))
