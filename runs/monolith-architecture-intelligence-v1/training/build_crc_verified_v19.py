#!/usr/bin/env python3
"""Extend v18 with verified original CRC implementations and audit the new component."""

import argparse
import json
import sys
from pathlib import Path
from build_n4_verified_v18 import OBJECTIVES, RUN, counts, line, preference, rows
from validate_verified_architecture_comparisons_v1 import canonical_sha, expected_front
from run import ROOT, checked, digest, save
from close_contract import read, ref

CRC=RUN/"source-expansion/crc32-qualification-v4"
NATIVE=RUN/"source-expansion/crc32-native-check-v1"
PARENT=RUN/"dataset/verified-architecture-comparisons-v18"
FAMILY="alexforencich_verilog_lfsr"
TASK="crc32_iso_hdlc_byte_stream"
PAIR=FAMILY+"__loop_vs_reduction__crc32_byte"
TIER="A_authentic_open_source_same_spec_architecture_pair"
sys.path.insert(0,str(RUN/"source-expansion/crc32-source-comparison"))
from campaign import affine_check


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,default=RUN/"dataset/verified-architecture-comparisons-v19")
    a=p.parse_args();out=a.out.resolve();data=read(CRC/"result.json");pins=read(checked(data["source_pins"]))
    native=read(NATIVE/"result.json")
    assert len(native["cases"])==8 and all(c["status"]=="proved" for c in native["cases"].values())
    assert read(PARENT/"quality-audit.json")["status"]=="passed"
    prior=rows(PARENT/"comparisons.jsonl")
    parent_sha={f["sha256"] for r in prior for c in r["candidates"] for f in c.get("rtl_source_hashes",[])}
    assert all(f["sha256"] not in parent_sha for f in pins["source_files"])
    assert all(c["repository"]!=pins["repository"] for r in prior if r["provenance_tier"]==TIER for c in r["candidates"])
    assert all(r["functional_task_group"]!=TASK for r in prior)
    contract={"operation":"CRC-32/ISO-HDLC stream prefix, one byte, LSB-first, reflected polynomial 0xedb88320",
              "state":"initial and final XOR 0xffffffff; initial visible CRC zero",
              "reset":"active-high synchronous, clears the prefix with priority over a valid byte",
              "acceptance":"one byte on each rising edge with data_in_valid and no reset; always ready",
              "observation":"registered prefix CRC after each edge; hold over invalid bubbles",
              "latency_convention":"one register stage from preceding launch to post-capture output; acceptance and update share a capture edge",
              "sustained_workload":"continuous bytes, one update per rising edge; rate unit bytes per second"}
    ident="crc32-iso-hdlc-byte-prefix-v1";cs=canonical_sha(contract)
    candidates=[];policy=None
    for style in ("LOOP","REDUCTION"):
        d=CRC/style.lower();c=data["candidates"][style];proof=read(checked(c["final_checks"]));sim=proof["final_map_simulation"]
        for side,key in (("source","source_proof"),("mapped","final_map_proof")):
            path=d/side/"binary.json";m=read(path)["modules"]["crc_"+style.lower()]
            affine=affine_check(m)
            assert all(proof[key][k]==v for k,v in affine.items()) and len(affine["modes"])==4
            assert all(v["proved_next_state_bits"]==affine["all_q_covered"] for v in affine["modes"])
        assert proof["source_simulation"]["checks"]==sim["checks"]==1024
        assert proof["transition_mutation"]=="rejected" and proof["mutation"]["status"]=="counterexample"
        for item,logdir in ((proof["source_simulation"],d/"source"),(sim,d/"mapped"),(proof["mutation"],d/"mapped")):
            for name in ("build","simulation"):assert digest(logdir/item[name]["log"])==item[name]["log_sha256"]
        t=read(checked(c["timing"]));sy=read(checked(c["synthesis"]));v=t["verification"];tm=t["metrics"]
        assert t["measurement_status"]=="measured" and v["status"]=="complete" and sy["status"]=="complete"
        net=checked(c["mapped_netlist"]);assert v["specification"]["mapped_verilog_sha256"]==digest(net)==sy["output_sha256"]["mapped.v"]
        assert v["specification"]["liberty_sha256"]==c["library"]["sha256"]
        checked(c["library"]);checked(c["hierarchy"]);checked(c["source_wrapper"])
        el=read(d/"elaboration/result.json"); assert el["output_sha256"]["hierarchy.json"]==c["hierarchy"]["sha256"]
        assert el["status"]=="complete" and t["constraints"]["reset_port"] is None
        frozen=t["constraints"];assert policy in (None,frozen);policy=frozen
        assert v["timing_data"]["status"]=="characterized" and tm["verified_setup_slack_ns"]>0 and tm["verified_hold_slack_ns"]>0
        electrical={n+"_violation_count":int(v["timing_data"][n+"_violation_count"]) for n in ("max_slew","max_capacitance","max_fanout")}
        assert not any(electrical.values())
        td=Path(v["run_dir"])/"timing-data.txt";assert digest(td)==v["output_sha256"]["timing-data.txt"]
        period=tm["operating_period_ns"];tech={"name":"Nangate45 typical","library_artifact":c["library"],"library_sha256":c["library"]["sha256"]}
        ff=sy["metrics"]["ff_count"];assert ff==proof["final_map_proof"]["all_q_covered"]
        cand={"candidate_id":FAMILY+"__crc32_"+style.lower(),"architecture_name":style,"source_family":FAMILY,
              "architecture_fingerprint":c["hierarchy"]["sha256"],"functional_contract_id":ident,"functional_contract_sha256":cs,
              "source_commit":pins["commit"],"repository":pins["repository"],"license_spdx":"MIT",
              "rtl_source_hashes":pins["source_files"],"transparent_parameter_wrapper":c["source_wrapper"],
              "source_manifest":data["source_pins"],"outcome_artifact":ref(CRC/"result.json"),
              "graph_reference":{"kind":"yosys_hierarchical_graph",**c["hierarchy"]},"technology":tech,
              "provenance_tier":TIER,"pair_result_eligible":True,"mapped_netlist":c["mapped_netlist"],
              "synthesis_receipt":c["synthesis"],"source_elaboration":ref(d/"elaboration/result.json"),
              "timing":{"qualification_status":"qualified","timing_receipt":c["timing"],"timing_policy":policy,
                  "timing_policy_sha256":t["constraints_digest"],"reference_clock_period_ns":policy["clock_period_ns"],
                  "physical_parasitics":False,"electrical_violations":electrical,"setup_slack_ns":tm["verified_setup_slack_ns"],
                  "hold_slack_ns":tm["verified_hold_slack_ns"],"minimum_period_ns":tm["estimated_min_period_ns"],
                  "operating_period_ns":period,"period_role":"reference_clock_used_to_derive_candidate_minimum_period"},
              "verification":{"source_to_mapped":{"status":"pass","receipt":c["final_checks"],
                   "scope":"original RTL and exact final map prove identical CRC recurrence for all inputs and arbitrary reset/stall sequences"},
                   "functional_simulation":{"status":"passed","receipt":c["final_checks"]},"native_sat_crosscheck":ref(NATIVE/"result.json"),
                   "physical_output_mutation":proof["mutation"],"source_proof_ir":ref(d/"source/binary.json"),"mapped_proof_ir":ref(d/"mapped/binary.json")},
              "performance":{"mapped_area_library_units_after_buffer_repair":sy["metrics"]["cell_area_library_units"],
                   "minimum_period_ns":tm["estimated_min_period_ns"],"operating_period_ns":period,"mean_latency_cycles":1,
                   "mean_latency_ns":period,"mean_initiation_interval_cycles":1,"mean_sustained_operations_per_second":1e9/period,
                   "power_watts":None},
              "evaluation_runtime_seconds":{"elaboration":el["elapsed_seconds"],"synthesis":sy["elapsed_seconds"],
                   "timing":t["elapsed_seconds"],"mapped_simulation":sim["simulation"]["elapsed_seconds"]}}
        candidates.append(cand)
    assert candidates[0]["architecture_fingerprint"]!=candidates[1]["architecture_fingerprint"]
    row={"schema_version":prior[-1]["schema_version"],"comparison_id":PAIR,"comparison_status":"qualified_same_spec_comparison",
        "provenance_tier":TIER,"source_family_identity":[FAMILY],"functional_task_group":TASK,"family_split_group":FAMILY,
        "source_family_task_connected_component":"source_family_task_component_4","technology":tech,
        "functional_contract":{"contract_id":ident,"definition":contract,"sha256":cs},
        "timing_comparison_policy":{"policy_sha256":canonical_sha(policy),"reference_clock_period_ns":100.0,"candidate_operating_periods_are_derived_separately":True},
        "pair_formal_equivalence":{"status":"pass","receipt":ref(CRC/"result.json"),"scope":"both complete clocked datapaths implement the same reference recurrence"},
        "candidates":candidates,"scope":"Two upstream XOR network descriptions in a common one-stage byte-wide update architecture",
        "objective_preferences":{k:preference(candidates,v,"higher_is_better" if "operations_per_second" in v else "lower_is_better") for k,v in OBJECTIVES.items()},
        "pareto_front_area_period_latency_throughput":expected_front(candidates),"performance_is_not_scalarized":True,
        "label_eligible":True,"data_split":"deferred_family_holdout","training_eligible":False,
        "training_exclusion_reason":"The repository/task split contains four components; five are targeted for an exploratory pilot."}
    stats=counts(prior+[row]);assert (stats["authentic_pair_count"],stats["source_family_task_connected_component_count"])==(10,4)
    summary=read(PARENT/"summary.json");summary.update(stats);summary["source_family_task_connected_components"][row["source_family_task_connected_component"]]=[PAIR]
    assert sorted(summary["source_family_task_connected_components"].values())==stats["leakage_components"]
    summary.update(dataset_id=out.name,status="complete_with_verified_byte_parallel_crc",
        addition={"qualification":ref(CRC/"result.json"),"native_crosscheck":ref(NATIVE/"result.json")},
        shared_author_sensitivity={"repositories":["alexforencich/verilog-dsp","alexforencich/verilog-lfsr"],
            "shared_RTL_source_hashes":0,"components_if_grouped_by_author":3},
        qualification_note="CRC adds one disjoint repository/task component; its upstream author also maintains the DSP repository.",
        training_readiness_reason="Ten authentic pairs meet the count threshold. Four independent repository/task components fall short of the five-component development target.",
        reproduction_command="./.venv/bin/python "+str(Path(__file__).relative_to(ROOT)))
    out.mkdir(parents=True,exist_ok=False)
    (out/"comparisons.jsonl").write_bytes((PARENT/"comparisons.jsonl").read_bytes()+line(row).encode())
    (out/"quarantined-comparisons.jsonl").write_bytes((PARENT/"quarantined-comparisons.jsonl").read_bytes())
    save(out/"summary.json",summary)
    m={"schema_version":read(PARENT/"manifest.json")["schema_version"],"dataset_id":out.name,"record_count":len(prior)+1,
       "parent_artifacts":[ref(PARENT/n) for n in ("manifest.json","summary.json","comparisons.jsonl","quarantined-comparisons.jsonl","quality-audit.json")],
       "new_qualification":ref(CRC/"result.json"),"builder_path":ref(Path(__file__))["path"],"builder_sha256":digest(Path(__file__))}
    for k,n in (("records","comparisons.jsonl"),("quarantine","quarantined-comparisons.jsonl"),("summary","summary.json")):
        f=ref(out/n);m[k+"_path"]=f["path"];m[k+"_sha256"]=f["sha256"]
    save(out/"manifest.json",m);print("qualified",PAIR,stats["authentic_pair_count"],4)


if __name__=="__main__":
    main()
