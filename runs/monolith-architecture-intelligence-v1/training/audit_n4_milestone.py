#!/usr/bin/env python3
"""Reconcile both additions, replay historical auditors read-only and run relevant regression suites."""

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from build_n4_verified_v18 import ROOT, RUN, PAIR, counts, rows
from close_contract import read, ref
from run import checked, digest, save
from validate_verified_architecture_comparisons_v17 import leakage_components


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    data=RUN/"dataset";training=RUN/"training"
    versions=[data/f"verified-architecture-comparisons-v{v}" for v in (17,18,19)]
    for parent,d in zip(versions,versions[1:]):
        assert (d/"comparisons.jsonl").read_bytes().startswith((parent/"comparisons.jsonl").read_bytes())
        assert read(d/"quality-audit.json")["status"]=="passed"
        m=read(d/"manifest.json");checked(m["new_qualification"])
        for r in m["parent_artifacts"]:checked(r)
    q=[{r["comparison_id"] for r in rows(d/"quarantined-comparisons.jsonl")} for d in versions]
    assert q[0]-q[1]=={PAIR} and q[1]==q[2] and not q[1]-q[0]
    focused={}
    for d in versions[1:]:
        r=rows(d/"comparisons.jsonl");s=read(d/"summary.json");m=read(d/"manifest.json")
        for k in ("records","summary","quarantine"):checked({"path":m[k+"_path"],"sha256":m[k+"_sha256"]})
        stats=counts(r)
        assert all(stats[k]==s[k] for k in stats)
        real=[x for x in r if x["provenance_tier"].startswith("A_")]
        canon=[dict(x,source_family_identity=sorted({c["repository"].lower().rstrip("/") for c in x["candidates"]})) for x in real]
        assert leakage_components(canon)==stats["leakage_components"]
        if d==versions[2]:
            conservative=[dict(x,source_family_identity=["alexforencich_shared_author" if "alexforencich" in f else f for f in x["source_family_identity"]]) for x in canon]
            assert len(leakage_components(conservative))==3
        x={"status":"passed","dataset":ref(d/"manifest.json"),"generic_audit":ref(d/"quality-audit.json"),
           "frozen_parent_records_preserved":True,"quarantine_transition_checked":True,"recomputed_counts":stats,
           "canonical_repository_url_count":len({f for x in canon for f in x["source_family_identity"]}),
           "alias_normalized_components":leakage_components(canon),"optimizer_updates":0}
        if d==versions[1]:x["historical_count_reconciliation"]={"v17_reported_distinct_authentic_architectures":14,
            "v17_unique_candidate_ids":counts(rows(versions[0]/"comparisons.jsonl"))["distinct_authentic_architectures"],"newly_qualified_N4_candidates":2}
        save(out/(d.name+"-focused.json"),x);focused[d.name]=ref(out/(d.name+"-focused.json"))
    # These scripts know their own frozen cohorts and some write their audit
    # even when identical. Compare proposed bytes in-process, including child
    # validators, instead of touching historical report files.
    guard="""from pathlib import Path
import os
base=Path(os.environ['MONOLITH_FROZEN_DATA']).resolve()
original=Path.write_text
def checked_write(path,data,*args,**kwargs):
    p=path.resolve()
    if p.is_relative_to(base):
        if p.is_file() and p.read_text()==data:return len(data)
        raise RuntimeError('Historical audit would change '+str(p))
    return original(path,data,*args,**kwargs)
Path.write_text=checked_write
"""
    results={}
    def run_job(name,cmd,env,limit):
        log=out/(name+".log");start=time.monotonic()
        with log.open("wb") as stream:
            try:ret=subprocess.run(cmd,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,timeout=limit).returncode
            except subprocess.TimeoutExpired:ret=None
        results[name]={"status":"passed" if ret==0 else "timeout" if ret is None else "failed",
             "exit_code":ret,"command":[str(x) for x in cmd],"elapsed_seconds":round(time.monotonic()-start,3),"log":ref(log)}
        print(name,results[name]["status"],flush=True)
        save(out/"replay-progress.json",results)
    new_env=os.environ.copy()
    new_env["PYTHONDONTWRITEBYTECODE"]="1"
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp)/"sitecustomize.py").write_text(guard)
        env=dict(new_env,MONOLITH_FROZEN_DATA=str(data),PYTHONPATH=tmp+os.pathsep+str(ROOT))
        validators=sorted(training.glob("validate_verified_*comparisons_v*.py"))
        for v in validators:run_job(v.stem,[sys.executable,v],env,90)
        for d in versions[1:]:
            run_job("generic-"+d.name,[sys.executable,training/"validate_verified_architecture_comparisons_v1.py","--dataset",d],env,90)
    tests=["tests/test_architecture_timing.py","tests/test_architecture_eda.py","tests/test_architecture_extraction.py",
           "tests/test_phase_safe_multitransaction_formal.py","runs/monolith-architecture-intelligence-v1/tests"]
    # Project tests exercise real EDA and model code; PyTorch tests here use
    # their existing unit fixtures, independent of production ranker fitting.
    run_job("regression",[sys.executable,"-m","pytest","-q",*tests],new_env,240)
    report={"focused":focused,"historical_and_current_auditors":results,"driver":ref(Path(__file__)),
        "status":"passed" if all(v["status"]=="passed" for v in results.values()) else "completed_with_failures"}
    save(out/"result.json",report)


if __name__=="__main__":
    main()
