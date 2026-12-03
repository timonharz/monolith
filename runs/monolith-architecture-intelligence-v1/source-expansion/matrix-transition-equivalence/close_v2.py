#!/usr/bin/env python3
"""Close the N=4 proof using the independently certified word-level reference MAC."""
import argparse
from pathlib import Path
from close_contract import characterize, models_check, read, ref
from reference_mac import prove
from run import HERE, PARENT, PARENT_SHA, TOPS, digest, save


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    assert digest(PARENT)==PARENT_SHA
    models,proofs=models_check(HERE.parent)
    proofs.append(prove(models,out))
    parent=read(PARENT)
    candidates={arch:characterize(out/arch,arch,top,parent) for arch,top in TOPS.items()}
    save(out/"result.json",{"status":"qualified","schema":"monolith-n4-compositional-qualification-v2",
         "contract":ref(HERE/"contract.md"),"parent_measurements":ref(PARENT),"proofs":proofs,
         "drivers":[ref(HERE/n) for n in ("run.py","transition.py","obligations.py","assurance.py","ff_audit.py",
                    "transaction.py","mac_partition.py","mac_complete.py","close_contract.py","reference_mac.py","close_v2.py")],
         "candidates":candidates,"pareto_relation":"tradeoff","training_eligible":False,
         "verification_scope":"all 512 response bits for arbitrary ordered transactions and sampled reset; independent initial data",
         "timing_scope":"Nangate45 typical pre-layout, ideal clock; reset deasserted for steady-state STA"})
    print("qualified",len(proofs),list(candidates))


if __name__=="__main__":
    main()
