"""Compiler-owned storage allocation before the unchanged scheduled RTL backend.

The default policy reuses addresses. The decoder supplies no address-allocation
decision; bank membership, ports, operations and their schedule remain fixed.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from .corpus_scaling_backend import compile_graph, validate_graph
from .storage_policy import apply_policy, digest, references

VERSION = 'compiler-storage-allocation-v1'


def _freeze(path, value):
    text=json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n'
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and path.read_text()!=text:
        raise ValueError(f'Existing storage-compiler artifact differs: {path}')
    path.write_text(text)


def port_usage(graph):
    result=[]
    for cycle,step in enumerate(graph['cycles']):
        reads=defaultdict(set)
        for _,ref in references(step):
            if 'bank' in ref:reads[ref['bank']].add(ref['addr'])
        result.append(dict(cycle=cycle,reads={b:len(a) for b,a in sorted(reads.items())},
            writes=dict(sorted(Counter(w['bank'] for w in step['writes']).items()))))
    return result


def compile_with_storage_policy(graph, directory, *, policy='B', resume=True):
    """Compile A/B only. No scheduling, bank reassignment, port change or fallback."""
    if policy not in ('A','B'):raise ValueError('This compiler entry point supports A and B bank storage')
    source=json.loads(Path(graph).read_text()) if isinstance(graph,(str,Path)) else json.loads(json.dumps(graph))
    valid=validate_graph(source)
    if not valid['valid']:raise ValueError(valid['errors'])
    allocated,audit=apply_policy(source,policy)
    if allocated is None:raise ValueError(audit)
    before=[{k:v for k,v in b.items() if k!='depth'} for b in source['banks']]
    after=[{k:v for k,v in b.items() if k!='depth'} for b in allocated['banks']]
    if before!=after:raise ValueError('Allocation changed bank membership or a bank property other than depth')
    old_ports,new_ports=port_usage(source),port_usage(allocated)
    if old_ports!=new_ports:raise ValueError('Allocation changed per-cycle bank port usage')
    audit.update(compiler_pass=VERSION,bank_membership_unchanged=True,bank_port_counts_unchanged=True,
        per_cycle_port_usage_unchanged=True,per_cycle_port_usage=new_ports,decoder_allocation_decisions=0,
        source_graph_sha256=digest(source),allocated_graph_sha256=digest(allocated))
    directory=Path(directory).resolve()
    _freeze(directory/'scheduled-graph.json',allocated)
    _freeze(directory/'storage-allocation.json',audit)
    compiled=compile_graph(allocated,directory/'compiled',resume=resume)
    if compiled['status']!='complete':raise ValueError(compiled['analysis'])
    # The accepted backend and its cache identity remain unchanged; the wrapper
    # and allocator have their own explicit, independently frozen identities.
    artifact={**compiled,'storage_policy':policy,'storage_compiler_version':VERSION,
        'storage_compiler_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'storage_allocation_path':str(directory/'storage-allocation.json'),
        'source_graph_sha256':digest(source),'rescheduled_operations':0,'changed_bank_ports':0}
    artifact['reused']=False  # Operational cache reuse is not a hardware artifact difference.
    _freeze(directory/'artifact.json',artifact)
    return artifact
