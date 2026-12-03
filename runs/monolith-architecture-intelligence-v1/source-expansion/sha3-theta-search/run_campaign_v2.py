"""Charge identical raw proposal budgets and isolate each adaptive search arm's observations."""
import argparse
import datetime
import random
import sys
from pathlib import Path
from prepare_sources import checked,execute,read,ref,save,HERE,RUN

ARMS=("uniform","evolutionary","old_transformer","source_transformer","source_edit_conditioned","gnn_and_counts","operators","logic_cost")
SEEDS=(11,23,37,53,71)


def evolutionary(seed,round_index,initial,history,parent):
    if round_index<2:return initial[round_index]
    eligible=[(0,parent)]+[(r["mask"],r["evaluation"]) for r in history if r["evaluation"]["status"]=="qualified"]
    elite=min(eligible,key=lambda v:(v[1]["metrics"]["area"]*v[1]["metrics"]["operating_period_ns"],v[0]))[0]
    bit=random.Random(seed*1009+round_index).randrange(5)
    # STOP/parent and duplicates are legal but still consume their raw slot.
    return elite^(1<<bit)


def main(out,seal_path,parent_path,resume_unstarted=False):
    seal=read(seal_path);parent=read(parent_path)
    if seal["status"]!="sealed_before_physical_evaluation" or parent["status"]!="qualified" or not parent.get("simulation"):
        raise ValueError("Policies or common-parent verification gate incomplete")
    if read(out/"policy-replay.json")["status"]!="passed":raise ValueError("Policy replay incomplete")
    if (out/"result.json").exists():raise FileExistsError("Refusing to overwrite a completed campaign")
    if resume_unstarted:
        failure=read(out/"runner-startup-failure-v1.json")
        if failure["status"]!="evaluator_not_started" or failure["candidate_physical_calls"]!=0 or (out/"progress.json").exists() or list((out/"evaluations").iterdir()):
            raise ValueError("Only the documented pre-evaluator startup failure can resume here")
    elif (out/"campaign.json").exists():
        raise FileExistsError("Refusing to overwrite an existing campaign")
    (out/"evaluations").mkdir(exist_ok=resume_unstarted);(out/"charged-requests").mkdir(exist_ok=resume_unstarted)
    protocol={"status":"started_after_parent_qualification","driver":ref(Path(__file__)),"evaluator":ref(HERE/"measure_v4.py"),
        "sealed_policies":ref(seal_path),"parent":ref(parent_path),"arms":list(ARMS),"seeds":list(SEEDS),"raw_slots_per_arm_seed":4,
        "total_raw_slots":160,"evolution_rule":"Two sealed seeded initial choices; then lowest measured area-delay product among own prior outcomes and common parent, ties by mask. Flip bit Random(seed*1009+round).randrange(5). Parent and duplicates consume slots.",
        "created_at":datetime.datetime.now(datetime.timezone.utc).isoformat(),"candidate_timeout_seconds":900}
    if resume_unstarted:
        prior=read(out/"campaign.json")
        for k in protocol:
            if k not in {"driver","created_at"} and protocol[k]!=prior[k]:raise ValueError("Resume altered the sealed campaign")
        save(out/"runner-resume-v2.json",{"status":"resumed_same_unstarted_request","original_campaign":ref(out/"campaign.json"),
            "startup_failure":ref(out/"runner-startup-failure-v1.json"),"driver":ref(Path(__file__)),"additional_raw_proposals":0,"prior_candidate_physical_calls":0})
    else:
        save(out/"campaign.json",protocol)
    cache={0:{"receipt":ref(parent_path),"evaluation":parent}};ledger=[];private={(s,a):[] for s in SEEDS for a in ARMS}
    for round_index in range(4):
        for seed in SEEDS:
            for arm in ARMS:
                initial=seal["initial_choices"][str(seed)]
                own=private[seed,arm]
                mask=evolutionary(seed,round_index,initial["evolutionary_initial"],own,parent) if arm=="evolutionary" else initial[arm][round_index]
                identity=f"round-{round_index+1}-seed-{seed}-{arm}"
                request=out/"charged-requests"/(identity+".json")
                payload={"id":identity,"mask":mask,"arm":arm,"seed":seed,"round":round_index+1,"raw_slot":round_index+1,
                    "sealed_policies":ref(seal_path),"campaign":ref(out/"campaign.json"),"common_parent":ref(parent_path),
                    "own_prior_results":[r["receipt"] for r in own],"created_at":datetime.datetime.now(datetime.timezone.utc).isoformat()}
                if request.exists():
                    existing=read(request)
                    if not resume_unstarted or {k:v for k,v in existing.items() if k!="created_at"}!={k:v for k,v in payload.items() if k!="created_at"}:
                        raise ValueError("Previously sealed request differs")
                else:
                    save(request,payload)
                reused=mask in cache
                if not reused:
                    folder=out/"evaluations"/f"mask-{mask:02d}"
                    job=execute([sys.executable,HERE/"measure_v4.py","--mask",str(mask),"--out",folder,
                                 "--seal",seal_path,"--request",request],out,f"evaluate-mask-{mask:02d}.log",900)
                    if (folder/"result.json").exists():
                        receipt=ref(folder/"result.json");evaluation=read(checked(receipt))
                    else:
                        evaluation={"status":"evaluation_process_failed","mask":mask,"job":job,"functional_pass":False,"timing_qualified":False}
                        failure=out/f"mask-{mask:02d}-failure.json";save(failure,evaluation);receipt=ref(failure)
                    cache[mask]={"evaluation":evaluation,"receipt":receipt,"job":job}
                    print("physical",mask,evaluation["status"],evaluation.get("metrics",{}).get("area"),evaluation.get("metrics",{}).get("operating_period_ns"),flush=True)
                entry={"request":ref(request),"mask":mask,"arm":arm,"seed":seed,"round":round_index+1,
                       "receipt":cache[mask]["receipt"],"cache_hit":reused,"raw_slot_charged":True,"evaluation":cache[mask]["evaluation"]}
                ledger.append(entry);own.append(entry)
                save(out/"progress.json",{"charged_raw_slots":len(ledger),"distinct_candidate_physical_calls":len(cache)-1,
                                         "ledger":ledger,"evaluations":{str(k):v for k,v in cache.items()}})
        print("completed matched round",round_index+1,"charged slots",len(ledger),flush=True)
    save(out/"result.json",{"status":"completed_matched_budget_search","driver":ref(Path(__file__)),"campaign":ref(out/"campaign.json"),
        "sealed_policies":ref(seal_path),"parent":ref(parent_path),"raw_slots":len(ledger),"distinct_candidate_physical_calls":len(cache)-1,
        "evaluations":{str(k):v for k,v in cache.items()},"ledger":ledger,"all_slots_charged":all(r["raw_slot_charged"] for r in ledger)})
    print("Completed",len(ledger),"charged proposals and",len(cache)-1,"distinct candidate evaluations",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ["out","seal","parent"]:p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--resume-unstarted",action="store_true")
    a=p.parse_args();main(a.out.resolve(),a.seal.resolve(),a.parent.resolve(),a.resume_unstarted)
