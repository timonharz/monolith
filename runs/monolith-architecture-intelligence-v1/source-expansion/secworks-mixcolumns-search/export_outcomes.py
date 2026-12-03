"""Export and audit the complete physical edit menus separately from the authentic v22 source comparisons."""
import argparse
import copy
import json
import math
import sys
from collections import Counter
from pathlib import Path

from prepare_menu import HERE, checked, read, ref, save
from aes_models import LIB
from encipher_protocol import certificate
from qualify_dividers import job_log, outputs, require, timing_facts, verify_refs
from qualify_encipher import formal, waveform

RUN = HERE.parents[1]
sys.path.insert(0,str(RUN/"training"))
from audit_verified_search_outcomes import verify_row
from build_verified_search_outcomes import against, metrics
from validate_verified_v22 import audit

TASKS = {"uart":"uart_transmit_fixed_8n1","crc":"crc32_iso_hdlc_byte_stream","aes":"aes128_encipher_external_round_keys"}


def audit_aes(case, row, pair, source, contract):
    p = case["design"]
    m = row["metrics"]
    ancestor = next(c for c in pair["candidates"] if c["candidate_id"].endswith("_rom"))
    require(row["training_eligible"] is False and row["authentic_source"] is False and row["independent_family_increment"]==0
            and row["family_task_component"]==pair["source_family_task_connected_component"] and
            row["split_group"]==pair["study_group"] and row["functional_contract"]==pair["functional_contract"],"False provenance or split")
    require(row["upstream_commit"]==ancestor["source_commit"] and row["upstream_repository"]==ancestor["repository"]
            and row["source_manifest"]==ancestor["source_manifest"] and row["technology"]==pair["technology"],"Wrong source or library")
    require(case["correct"] and case["qualified"] and case["legal"] and case["status"]=="qualified", "Unverified AES")
    require(case["controller"]==json.loads(json.dumps(certificate()))==contract["controller"],"Wrong sequential contract")
    require(case["program"]==row["program"]==source["program"] and case["elapsed_seconds"]==row["evaluation_runtime_seconds"]
            and source["proof"]==p["mixcolumns_proof"] and read(checked(source["proof"]))["status"]=="proved","Wrong source program")
    g = read(checked(row["graph"]))
    require(g["provenance"]["authentic_source"] is False and g["independent_architecture"] is False and
            g["training_eligible"] is False and g["provenance"]["hierarchical_json_sha256"]==p["hierarchy"]["sha256"] and
            sorted(s["sha256"] for s in g["provenance"]["source_files"])==sorted(s["sha256"] for s in row["sources"]),
            "Graph/source mismatch")
    require(row["final_netlist"]==p["netlist"] and row["timing"]==p["timing"] and row["synthesis"]==p["synthesis"] and
            row["hierarchy"]==p["hierarchy"] and row["sources"]==p["source_files"]==[source[k] for k in ("emitted_rtl","sbox","adapter")],
            "Label provenance differs")
    verify_refs(p)
    for k in ("elaboration","synthesis"):
        e = read(checked(p[k]))
        deps = p["source_files"]+([ref(LIB)] if k=="synthesis" else [])
        require(e["specification"]["source"]["dependency_sha256"]=={str(checked(f)):f["sha256"] for f in deps},
                "Different source closure")
        outputs(e)
    net = p["raw"]
    for step in p["repairs"]:
        eq, fix = read(checked(step["equivalence"])), read(checked(step["repair"]))
        require(step["input"]==net and fix["input_netlist_sha256"]==net["sha256"] and fix["output_netlist_sha256"]==step["output"]["sha256"]
                and step["status"]==eq["status"]=="pass" and fix["timing_constraints_modified"] is False, "Unproved mapping change")
        net = step["output"]
    area = read(checked(p["area"]))
    require(net==p["netlist"]==area["final_netlist"] and area["liberty"]==ref(LIB) and area["area"]==m["area"]
            and read(checked(area["statistics"]))["modules"]["\\"+p["top"]]["area"]==m["area"],"Wrong final-mapped area")
    simulation = read(checked(contract["evidence"]["source_sim"]))
    indexes = {}
    for side in ("source","mapped"):
        where = checked(p[side+"_model"]).parent
        job_log(where,read(where/"build.json"))
        formal("rom",side,{"blocks":case[side+"_proofs"]},p)
        indexes[side] = {"cases":case[side+"_simulations"],"inputs":simulation["inputs"],"vectors":simulation["vectors"]}
    sims, _, trace = waveform("rom", p, indexes["source"], indexes["mapped"])
    require(sims==row["functional_workloads"] and trace==case["verified_waveform"],"Missing complete gate transactions")
    tm, policy = timing_facts(p,p["timing"],True)
    require(policy==contract["designs"]["rom"]["timing_policy"] and tm["operating_period_ns"]==m["operating_period_ns"]
            and tm["verified_hold_slack_ns"]==m["hold_slack_ns"] and tm["verified_setup_slack_ns"]==m["setup_slack_ns"]
            and tm["estimated_min_period_ns"]==m["estimated_min_period_ns"],"Wrong clock or electrical scenario")
    require(m["latency_cycles"]==m["initiation_interval_cycles"]==52 and m["latency_ns"]==52*m["operating_period_ns"]
            and math.isclose(m["blocks_per_second"],1e9/m["latency_ns"],rel_tol=1e-12)
            and m["cells"]==area["cells"] and m["flip_flops"]==area["flip_flops"] and m["power_watts"] is None, "Invalid physical or service label")
    require(case["metrics"]==m and row["source_and_final_proofs"]=={s+"_"+k:v for s in ("source","mapped")
            for k,v in case[s+"_proofs"].items()}, "Incomplete proof references")


def export(analysis, out):
    aes = read(analysis)
    data = RUN/"dataset/verified-architecture-comparisons-v22"
    gate = audit(data)
    require(gate==read(data/"quality-audit.json") and gate["status"]=="passed","Changed authentic release")
    cases = [json.loads(s) for s in (data/"comparisons.jsonl").read_text().splitlines()]
    pairs = {row["functional_task_group"]:row for row in cases if row["training_eligible"]}
    census_file = RUN/"search/two-family-complete-menu-v1/result.json"
    older = read(census_file)
    prev_audit = RUN/"search/two-family-complete-menu-replay-v1/comparison.json"
    historical = read(prev_audit)
    require(historical["status"]=="passed" and historical["matched_outcomes"]==48 and ref(census_file) in historical["physical_campaigns"],
            "Missing independent UART and CRC replay")
    inputs = read(checked(read(checked(aes["campaign"]))["inputs"]))
    menu = read(checked(inputs["source_menu"]))
    contract = read(checked(menu["parent"]))
    result, failures = [], []
    for family,task in TASKS.items():
        pair = pairs[task]
        parents = [c for c in pair["candidates"] if family=="crc" or c["candidate_id"].endswith(("_lite_8n1_div8","_rom")) or
                   (family=="uart" and c["candidate_id"]=="zipcpu_wbuart32__lite_8n1_div8")]
        require(len(parents)==(2 if family=="crc" else 1),"Wrong authentic parents")
        parent = parents[0]
        choices = older["families"][family]["cases"] if family!="aes" else aes["candidates"]
        for key,z in choices.items():
            uart = family=="uart"
            pointer = z["physical_receipt"] if family!="aes" else aes["physical_results"][key]
            obj = read(checked(pointer))
            if obj["status"]!="qualified":
                failures.append({"family":family,"key":key,"status":obj["status"],"evidence":pointer})
                continue
            d = obj["design"] if family=="aes" else obj
            if family=="aes":
                sources,graph,net = d["source_files"],obj["graph"],d["netlist"]
                proofs = {s+"_"+k:v for s in ("source","mapped") for k,v in obj[s+"_proofs"].items()}
                workload, metric = obj["simulations"], obj["metrics"]
                collected = "post_search_census" if int(key) in aes["post_search_masks"] else "prospective_search"
                for_compare = {**metric,"bytes_per_second":metric["blocks_per_second"]}
            else:
                sources = [d["source"],d["wrapper"]] if uart else d["sources"]
                graph, net = z["graph"],d["netlist" if uart else "mapped_netlist"]
                proofs = d["proofs"] if uart else {k:d[k] for k in ("source_certificate","source_native","final_algebra","final-native","mutated-native")}
                workload = d["waveforms"] if uart else {"workload_and_negative_control":d["workloads"]}
                metric, collected = metrics(d,uart), z["collected"]
                for_compare = metric
            require(metric==z["metrics"],"Census metric substitution")
            relations = [against(for_compare,c) for c in parents]
            if family=="aes":
                for relation in relations:
                    prefs = relation["objective_preferences"]
                    prefs["blocks_per_second"] = prefs.pop("bytes_per_second")
            row = {"id":family+"-"+key, "menu":family, "task":task, "provenance_tier":"generated_verified_held_out_search",
                "authentic_source":False,"training_eligible":False,"independent_family_increment":0,
                "collection":collected, "source_family":parent["source_family"],"upstream_repository":parent["repository"],
                "upstream_commit":parent["source_commit"],"license_spdx":parent["license_spdx"],"source_manifest":parent["source_manifest"],
                "authentic_comparison_id":pair["comparison_id"],"authentic_support":parent["outcome_artifact"],
                "functional_contract":pair["functional_contract"],"split_group":pair["study_group"],
                "family_task_component":pair["source_family_task_connected_component"],"program":obj["program"],"sources":sources,
                "graph":graph,"hierarchy":d["hierarchy"],"source_and_final_proofs":proofs,"functional_workloads":workload,
                "final_netlist":net,"synthesis":d["synthesis"],"timing":d["timing"],"technology":pair["technology"],
                "verification_passed":True,"operating_point_qualified":True,"metrics":metric,"throughput_unit":"AES blocks/s" if family=="aes" else "bytes/s",
                "evaluation_runtime_seconds":obj["elapsed_seconds"],"physical_receipt":pointer,"incumbent_comparisons":relations}
            if family=="aes":
                audit_aes(obj,row,pair,menu["programs"][key],contract)
            else:
                verify_row(row,pair)
            result.append(row)
    require(len({r["id"] for r in result})==len(result) and sum(r["independent_family_increment"] for r in result)==0, "Invalid row grain")
    require(len(result)+len(failures)==63 and all(r["evaluation_runtime_seconds"]>0 for r in result),"Menu coverage or runtime missing")
    controls = []
    for field in ("upstream_commit","split_group","authentic_source","metrics","final_netlist","hierarchy"):
        refrow = next(r for r in result if r["menu"]=="aes")
        bad = copy.deepcopy(refrow)
        if field=="metrics":
            bad[field]["area"]+=1
        elif field=="authentic_source":
            bad[field] = True
        elif field in ("final_netlist","hierarchy"):
            bad[field] = bad["graph"]
        else:
            bad[field] = "incorrect"
        try:
            audit_aes(read(checked(bad["physical_receipt"])),bad,pairs[TASKS["aes"]],menu["programs"][bad["id"].split("-")[1]],contract)
        except ValueError:
            controls.append(field)
        else:
            raise ValueError(f"Accepted corrupt dataset field {field}")
    out.mkdir(parents=True,exist_ok=False)
    rows = out/"outcomes.jsonl"
    rows.write_text("".join(json.dumps(r,sort_keys=True,allow_nan=False)+"\n" for r in sorted(result,key=lambda r:r["id"])))
    save(out/"quarantine.json",failures)
    save(out/"summary.json",{"status":"verified","driver":ref(Path(__file__)), "outcomes":ref(rows),"authentic_dataset":ref(data/"comparisons.jsonl"),
        "authentic_gate":ref(data/"quality-audit.json"),"old_census":ref(census_file),"old_replay":ref(prev_audit),"aes_study":ref(analysis),
        "records":len(result),"by_menu":dict(Counter(r["menu"] for r in result)),"by_collection":dict(Counter(r["collection"] for r in result)),
        "additional_authentic_pairs":0,"additional_independent_components":0,"unqualified":ref(out/"quarantine.json"),
        "prohibited_for_fitting_current_benchmarks":True,"scope":"Generated edits of real RTL, each with a qualified source and final-map physical outcome"})
    save(out/"quality-audit.json",{"status":"passed","dataset":ref(out/"summary.json"),"source_proof_timing_service_rows":len(result),
        "rejected_negative_controls":controls,"authentic_comparisons":gate["authentic_pair_count"],"authentic_components":len(gate["components"])})
    print("qualified generated outcomes",len(result),"quarantined",len(failures),"negative controls",len(controls),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--analysis",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    export(a.analysis.resolve(),a.out.resolve())
