#!/usr/bin/env python3
"""Verify the frozen milestone, including the intentional rejection of provisional v9."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from build_n4_verified_v18 import ROOT, RUN, rows
from close_contract import read, ref
from run import checked, digest, execute, save


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    replay=RUN/"regression/n4-independent-outcomes-v1"
    first=read(replay/"result.json")
    failed={k:v for k,v in first["historical_and_current_auditors"].items() if v["status"]!="passed"}
    assert set(failed)=={"validate_verified_architecture_comparisons_v3"}
    log=checked(next(iter(failed.values()))["log"])
    assert log.read_text().strip().endswith("ValueError: Fast PicoRV32 multiplier proof cannot reach its response")
    data=RUN/"dataset";training=RUN/"training";exp=RUN/"source-expansion"
    picorow="picorv32__pcpi_shared_vs_fast_multiplier"
    assert picorow in {r["comparison_id"] for r in rows(data/"verified-architecture-comparisons-v19/quarantined-comparisons.jsonl")}
    assert picorow not in {r["comparison_id"] for r in rows(data/"verified-architecture-comparisons-v19/comparisons.jsonl")}
    runs={}
    # Redirect historical reports into this fresh audit directory. Retained
    # versions predate this milestone and must not be rewritten during replay.
    guard="""from pathlib import Path
import os
base=Path(os.environ['MONOLITH_AUDIT_ROOT']).resolve()
out=Path(os.environ['MONOLITH_AUDIT_COPY']).resolve()
original=Path.write_text
def capture(p,data,*args,**kwargs):
    p=p.resolve()
    if p.is_relative_to(base) and not p.is_relative_to(out.parent):
        target=out/p.relative_to(base)
        target.parent.mkdir(parents=True,exist_ok=True)
        return original(target,data,*args,**kwargs)
    return original(p,data,*args,**kwargs)
Path.write_text=capture
"""
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp)/"sitecustomize.py").write_text(guard)
        env=dict(os.environ,PYTHONPATH=tmp+os.pathsep+str(ROOT),PYTHONDONTWRITEBYTECODE="1",
                 MONOLITH_AUDIT_ROOT=str(RUN),MONOLITH_AUDIT_COPY=str(out/"replayed"))
        def replay_one(name,cmd):
            lg=out/(name+".log")
            with lg.open("wb") as s:
                code=subprocess.run([sys.executable,*map(str,cmd)],cwd=ROOT,env=env,stdout=s,stderr=subprocess.STDOUT,timeout=100).returncode
            runs[name]={"exit_code":code,"log":ref(lg)}
            save(out/"replay-progress.json",runs)
        for i in range(1,20):
            # v14 is a deliberately different provisional source-repair tier.
            # Its own focused auditor guards it rather than admitting it here.
            cohort=data/f"verified-architecture-comparisons-v{i}"
            replay_one("generic-v"+str(i),[training/"validate_verified_architecture_comparisons_v1.py","--dataset",cohort])
        audits=[training/f for f in ("audit_source_to_map_response_depth_v1.py","audit_v9_restoration_failure_v1.py",
            "audit_verified_real_source_outcome_catalog_v4.py","audit_verified_real_source_outcome_catalog_v5.py")]
        audits += [exp/n for n in ("audit_matrix_formal_frontier_v1.py","build_bgordeev_matrix_comparison_requalification_v1.py",
                                   "qualify_bgordeev_mapped_workloads_v2.py")]
        for script in audits:replay_one(script.stem,[script])
        replay_one("cva6-source-closure",[exp/"audit_cva6_ppa_source_closure.py","--verify","--observed-pre-sed-list",
            exp/"cva6-v5.3.0-pd-makefile-pre-sed-source-list-2026-11-22.txt","--output",out/"cva6-closure.json",
            "--source-list-output",out/"cva6-source-list.txt"])
    # Preserve the generic validator's real failure before assigning a meaning
    # to it. Only the exact historical repaired-source mismatch is expected.
    historical={}
    for k,item in runs.items():
        if item["exit_code"]==0:continue
        last=checked(item["log"]).read_text().strip().splitlines()[-1]
        historical[k]=last
    mps=RUN/"training/ppa-ranker-v19-no-update-v2/result.json";mr=read(mps)
    assert mr["device"]["type"]=="mps" and mr["output_shape"]==[10,5] and mr["optimizer_updates"]==0
    for c in mr["unchanged_checkpoints"]:checked(c)
    result={"driver":ref(Path(__file__)),"additional_replays":runs,"historical_generic_rejections":historical,
        "historical_v9_rejection":ref(log),"preserved_v9_failure_audit":ref(data/"verified-architecture-comparisons-v9/qualification-failure-v1.json"),
        "milestone_audits":ref(replay/"result.json"),"mps_preflight":ref(mps),
        "active_qualified_generic_audits":[ref(data/f"verified-architecture-comparisons-v{v}/quality-audit.json") for v in (18,19)]}
    save(out/"result.json",result);print("Additional audit jobs",len(runs),"historical rejections",historical)


if __name__=="__main__":
    main()
