#!/usr/bin/env python3
"""Screen bit-exact transaction equivalence of the two released ZipCPU rotation engines."""
import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"matrix-transition-equivalence"))
from run import EDA, ROOT, digest, execute, save

PIN="8ede08a1865d87a357a3a2c188206e843dd9bde6"


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    src=HERE.parent/"upstream/zipcpu-cordic-8ede08a"
    git=["git","-C",str(src)]
    assert subprocess.check_output(git+["rev-parse","HEAD"],text=True).strip()==PIN
    paths=[src/"rtl"/(n+".v") for n in ("cordic","seqcordic")]
    for path in paths:
        contents=subprocess.check_output(git+["show",PIN+":rtl/"+path.name])
        assert hashlib.sha256(contents).hexdigest()==digest(path)
    tb=HERE/"rotation_tb.sv"
    build=execute([EDA/"iverilog","-g2012","-s","rotation_tb","-o","sim.vvp",*paths,tb],out,"compile.log",45)
    if build["status"]!="finished": raise RuntimeError(build)
    sim=execute([EDA/"vvp","sim.vvp"],out,"oracle.log",30)
    text=(out/"oracle.log").read_text()
    m=re.search(r"^RESULT total=(\d+) different=(\d+) pipeline_latency=(\d+) iterative_latency=(\d+)$",text,re.M)
    if not m or sim["status"]!="finished": raise RuntimeError(sim)
    total,diff,lp,ls=map(int,m.groups())
    rec={"status":"bit_exact_transaction_counterexample" if diff else "finite_agreement_only",
         "repository":"https://github.com/ZipCPU/cordic","commit":PIN,"trial_count":total,"mismatch_count":diff,
         "latencies_cycles":{"pipelined":lp,"iterative":ls},"seed":0x5f7c09a1,"label_eligible":False,
         "source_files":[{"path":str(f.relative_to(ROOT)),"sha256":digest(f)} for f in paths],
         "harness_sha256":digest(tb),"driver_sha256":digest(Path(__file__)),"build":build,"simulation":sim,
         "first_counterexamples":[l for l in text.splitlines() if l.startswith("COUNTEREXAMPLE")]}
    save(out/"result.json",rec);print(rec["status"],total,diff,lp,ls)


if __name__=="__main__":
    main()
