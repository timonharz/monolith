"""Reporting fixtures are not architecture-training or research records."""
import base64
import io
import hashlib
import json
from pathlib import Path
import re

from PIL import Image

from monolith.architecture_report import (budget_audit, build_architecture_report,
    build_interim_architecture_report, candidate_identity_counts, evaluation_row, inspection_rows, learning_assessment, paired_statistics,
    sensitivity_rows, source_table_rows, training_rows, _cohort_inspection,
    implementation_outcome_rows, primary_engineering_milestone)


def _evaluation(*, timing="measured", resource=True, cycles=6, period=2., execution=12.):
    return {"status":"complete","functional_passed":True,"synthesized":True,
            "mapped_resource_budget_passed":resource,"size":2,
            "verification":{"status":"pass","formal_proof":False,"metrics":{"latency_cycles_max":cycles}},
            "timing":{"measurement_status":timing,"metrics":{"operating_period_ns":period}},"metrics":{"latency_cycles":cycles,
                "operating_period_ns":period,"estimated_execution_time_ns":execution,
                "cell_area_library_units":123.,"cell_count":50,"ff_count":10}}


def _run(method="trained", seed=11, raw=2, cap=1):
    return {"status":"complete","config":{"method":method,"seed":seed,"workload":{"size":2},
             "proposal_budget":raw,"synthesis_budget":cap,"constraints":{"max_compute_units":4},"samples":8},
            "counts":{"raw_proposals":2,"valid_proposals":1,"invalid_proposals":1,"duplicate_proposals":0,
                "evaluation_requests":1,"verified_candidates":1,"synthesized_candidates":1,"timing_closed_candidates":1},
            "unique_verified_whole_graphs":1,"unique_verified_active_graphs":1}


def test_failed_hold_or_drc_never_supplies_execution_time():
    for status in ("timing_violations","design_rule_violations","failed"):
        row=evaluation_row(_evaluation(timing=status))
        assert row["functional_passed"] and row["synthesized"]
        assert not row["performance_eligible"] and row["estimated_execution_time_ns"] is None
        assert row["operating_period_ns"] is None


def test_resource_rejection_and_inconsistent_cycle_products_are_not_feasible_winners():
    assert evaluation_row(_evaluation(resource=False))["performance_eligible"] is False
    assert evaluation_row(_evaluation(resource=None))["feasible_mapped"] is False
    assert evaluation_row(_evaluation(execution=5.))["performance_eligible"] is False
    valid=evaluation_row(_evaluation())
    assert valid["performance_eligible"] and valid["estimated_execution_time_ns"]==12
    assert valid["formal_proof"] is False
    contradicted=_evaluation(cycles=12,period=2,execution=1)
    contradicted["metrics"].update(latency_cycles=1,operating_period_ns=1)
    row=evaluation_row(contradicted)
    assert row["observed_latency_cycles"]==12 and not row["performance_eligible"]
    unsupported=_evaluation();unsupported["timing"].pop("metrics")
    assert not evaluation_row(unsupported)["performance_eligible"]


def test_throughput_uses_observed_interval_not_latency_and_requires_timing():
    evaluation=_evaluation()
    assert evaluation_row(evaluation)["estimated_matrices_per_second"] is None
    evaluation["verification"]["metrics"]["steady_state_output_interval_cycles"]=9.0
    evaluation["metrics"]["initiation_interval_cycles"]=9
    row=evaluation_row(evaluation)
    assert row["observed_initiation_interval_cycles"]==9
    assert row["estimated_matrices_per_second"]==1e9/18 and row["area_times_initiation_ns"]==123*18
    evaluation["metrics"]["initiation_interval_cycles"]=3
    assert evaluation_row(evaluation)["estimated_matrices_per_second"] is None
    evaluation["metrics"]["initiation_interval_cycles"]=9
    evaluation["timing"]["measurement_status"]="design_rule_violations"
    assert evaluation_row(evaluation)["area_times_initiation_ns"] is None


def test_budget_audit_detects_unmatched_caps_and_constraints():
    assert budget_audit([_run(),_run("random")])["passed"] is True
    result=budget_audit([_run(),_run("random",cap=2)])
    assert result["passed"] is False and result["violations"][0]["field"]=="synthesis_budget"
    assert budget_audit([])["passed"] is None


def test_incomplete_seed_comparisons_do_not_award_wins_or_impute_failed_seeds():
    runs=[_run(),_run("random"),_run(seed=23),_run("random",seed=23)]
    candidates=[]
    for index,execution in ((0,12.),(1,15.),(2,None)):
        row=evaluation_row(_evaluation(execution=execution,period=(execution/6 if execution else 2.)))
        row.update(run_index=index)
        candidates.append(row)
    per_run,aggregate,pairs=paired_statistics(runs,candidates)
    assert pairs[0]["complete_comparison"] and pairs[0]["winning_methods"]==["trained"]
    assert pairs[1]["winning_methods"]==[] and pairs[1]["trained_improvement_fraction_vs_best_conventional"] is None
    trained=next(row for row in aggregate if row["method"]=="trained")
    assert trained["search_seeds"]==2 and trained["eligible_seeds"]==1
    assert trained["mean_best_execution_ns"]==12 and trained["std_best_execution_ns"] is None
    _,_,missing_method=paired_statistics(runs[:2],candidates[:2],expected_methods=["trained","random","empirical"])
    assert missing_method[0]["complete_comparison"] is False and missing_method[0]["winning_methods"]==[]
    unequal=[_run(),_run("random",cap=2)]
    _,_,unfair=paired_statistics(unequal,candidates[:2])
    assert unfair[0]["paired_budget_audit_passed"] is False and unfair[0]["winning_methods"]==[]


def test_source_admission_and_reconstruction_are_kept_distinct():
    sources={"sources":[{"source_id":"one","family":"one","training_eligible":True},
                        {"source_id":"reference","family":"reference","training_eligible":False}]}
    assert [row["training_admitted"] for row in source_table_rows(sources)]==[True,False]
    metrics=training_rows({"controls":{"trained":{"by_split":{"test":{"nodes":10,"unknown_nodes":2,
        "node_accuracy":.3,"known_node_accuracy":.375}}}}})[0]
    assert metrics["node_accuracy"]==.3 and metrics["unknown_nodes"]==2
    assert metrics["edge_balanced_accuracy"] is None


def test_majority_only_reconstruction_does_not_establish_transfer():
    controls={"trained":{"by_split":{"test":{"node_accuracy":.375,"frequency_node_accuracy":.375,"edge_balanced_accuracy":.5}}},
              "untrained":{"by_split":{"test":{"node_accuracy":.04,"edge_balanced_accuracy":.5}}}}
    result=learning_assessment({"controls":controls})
    assert result["node_accuracy_minus_frequency"]==0 and result["edge_accuracy_minus_untrained"]==0
    assert "do not establish" in result["interpretation"]
    assert "missing controls" in learning_assessment({})["interpretation"]


def test_sensitivity_requires_closed_nested_measurements_and_strict_case_gate():
    base={"matrix_size":2,"method":"trained","output_load_ff":10.,"rank":1,
          "measured":{"timing_closed":True},"evaluation":_evaluation()}
    assert sensitivity_rows({"records":[base]})[0]["estimated_execution_time_ns"]==12
    base["evaluation"]=_evaluation(timing="design_rule_violations")
    row=sensitivity_rows({"records":[base]})[0]
    assert row["estimated_execution_time_ns"] is None and row["rank"] is None
    base["evaluation"]=_evaluation();base["measured"]["timing_closed"]=False
    assert sensitivity_rows({"records":[base]})[0]["estimated_execution_time_ns"] is None


def test_inspection_does_not_promote_unmatched_or_unaudited_comparisons(tmp_path):
    path=tmp_path/"inspection.json"
    path.write_text(json.dumps({"strongest_conventional_comparison":{
        "comparison_conditions_equal":False,"execution_improvement_fraction":.5}}))
    rows,_=inspection_rows({"winners":[{"inspection_path":str(path),"meaningful_active_difference":{
        "status":"supported_relative_to_audited_training_sources","explicit_program_witnesses":[{}]}}]},tmp_path,source_audited=False)
    assert rows[0]["improvement_fraction_vs_conventional"] is None
    assert rows[0]["witnessed_output_count"] is None and rows[0]["meaningful_difference_status"].startswith("unknown")
    # A structural-only selection cannot inherit a stale winner flag/percentage.
    path.write_text(json.dumps({"strongest_conventional_comparison":{
        "comparison_conditions_equal":True,"execution_improvement_fraction":.5}}))
    rows,_=inspection_rows({"winners":[{"selection_kind":"structural_example","inspection_path":str(path),
        "candidate":{"performance":{"eligible":True,"execution_ns":1}}}]},tmp_path)
    assert rows[0]["execution_ns"] is None and rows[0]["improvement_fraction_vs_conventional"] is None


def test_partial_report_does_not_manufacture_model_or_performance_results(tmp_path):
    (tmp_path/"architecture_index.json").write_text(json.dumps({"status":"complete"}))
    summary=build_architecture_report(tmp_path)
    assert summary["status"]=="partial"
    assert set(summary["missing_stages"])=={"sources","extraction","training","benchmark"}
    assert summary["meaningful_active_novelty"] is None
    assert summary["candidate_evaluations"]==[] and summary["physical_measurements"]==[]
    assert "Missing measurements are not zeros" in (tmp_path/"report.html").read_text()


def test_missing_observation_ledger_is_not_a_completed_audit(tmp_path):
    run=_run();run["generated_observations"]=str(tmp_path/"missing.jsonl")
    (tmp_path/"architecture_index.json").write_text(json.dumps({"status":"complete",
        "sources":{"status":"complete"},"extraction":{"status":"complete"},
        "training":{"status":"complete"},"benchmark":{"status":"complete","runs":[run]}}))
    report=build_architecture_report(tmp_path)
    assert report["status"]=="partial" and report["missing_observation_ledgers"]==[0]


def test_interim_snapshot_never_writes_active_campaign_or_counts_unfinished_workloads(tmp_path):
    corpus=tmp_path/"corpus.jsonl";corpus.write_text(json.dumps({"mode":"observed","nodes":[],"edges":[]})+'\n')
    graph=tmp_path/"candidate.json";graph.write_text('{"nodes":[]}')
    proposal=tmp_path/"saved-proposal.json";proposal.write_text('{"body_digest":"original"}')
    inspection=tmp_path/"inspection.json"
    selected={"candidate":{"body_digest":"original","record_path":str(proposal)},"artifacts":{"full_architecture":str(graph)}}
    inspection.write_text(json.dumps(selected))
    index=tmp_path/"architecture_index.json";index.write_text(json.dumps({"status":"running",
        "extraction":{"status":"complete","records_path":str(corpus),"records_sha256":hashlib.sha256(corpus.read_bytes()).hexdigest(),"unique_correlated_views":1},
        "training":{"history":str(tmp_path/"future-history.json")},
        "diagnostics":{"inspection":{"winners":[{**selected,"inspection_path":str(inspection)}]}}}))
    campaign=tmp_path/"architecture-benchmarks/main";campaign.mkdir(parents=True)
    spec={"matrix_sizes":[2,4],"seeds":[11],"methods":["trained","random"],
          "proposal_budget_per_method_seed_size":2,"synthesis_budget_per_method_seed_size":1}
    (campaign/"campaign.json").write_text(json.dumps(spec))
    progress=campaign/"progress.json";progress.write_text('{"completed_runs":2}')
    for method in spec["methods"]:
        directory=campaign/"N2/seed11"/method;directory.mkdir(parents=True)
        records=directory/"observations.jsonl"
        records.write_text(json.dumps({"proposal_index":0,"evaluation_requested":True,"evaluation":_evaluation()})+'\n'+json.dumps({"proposal_index":1,"outcome":"invalid"})+'\n')
        run=_run(method);run["generated_observations"]=str(records)
        (directory/"summary.json").write_text(json.dumps(run))
    before={str(path):path.read_bytes() for path in [index,*campaign.rglob('*')] if path.is_file()}
    report=build_interim_architecture_report(tmp_path,output_dir=tmp_path/"interim")
    assert report["status"]=="partial"
    assert report["interim_snapshot"]["included_matrix_sizes"]==[2]
    assert report["interim_snapshot"]["not_fully_completed_matrix_sizes"]==[4]
    assert len(report["search_runs"])==2
    assert not (campaign/"summary.json").exists()
    assert before=={path:Path(path).read_bytes() for path in before}
    frozen_index=json.loads((tmp_path/"interim/architecture_index.json").read_text())
    frozen=frozen_index["diagnostics"]["inspection"]["winners"][0]
    assert Path(frozen["inspection_path"]).is_relative_to(tmp_path/"interim")
    assert Path(frozen["candidate"]["record_path"]).read_bytes()==proposal.read_bytes()
    assert Path(frozen["artifacts"]["full_architecture"]).read_bytes()==graph.read_bytes()
    corpus.write_text('');graph.write_text('{"changed":true}');inspection.write_text('{}');proposal.write_text('{}')
    (tmp_path/"future-history.json").write_text('[{"epoch":1,"training":{"loss":123}}]')
    repeated=build_architecture_report(tmp_path/"interim")
    assert repeated["corpus_record_audit"]["passed"] is True
    assert Path(frozen["artifacts"]["full_architecture"]).read_text()=='{"nodes":[]}'
    assert not list((tmp_path/"interim").rglob('result.json'))
    assert not list((tmp_path/"interim").rglob('reservation.json'))
    assert Path(frozen_index["training"]["history"]).is_relative_to(tmp_path/"interim/missing-inputs")
    assert not Path(frozen_index["training"]["history"]).exists()
    assert not (tmp_path/"interim/architecture-report-assets/training.png").exists()


def test_incomplete_workload_inspection_cannot_supply_visible_winners_or_zero_rows():
    inspection={"winners":[{"matrix_size":n,"candidate":{"body_digest":str(n)},
                "meaningful_active_difference":{"status":"supported_relative_to_audited_training_sources"}} for n in (2,8)],
                "structural_examples":[{"matrix_size":8}],
                "meaningful_active_novelty":{"witnessed_winner_count":2},
                "structural_analysis":{"witnessed_candidates":3,"witnessed_distinct_candidate_bodies":3,
                "by_matrix_size":[{"matrix_size":2,"witnessed_candidates":1,"witnessed_distinct_candidate_bodies":1},
                                  {"matrix_size":8,"witnessed_candidates":2,"witnessed_distinct_candidate_bodies":2}]}}
    scoped=_cohort_inspection(inspection,[2,4])
    assert [row["matrix_size"] for row in scoped["winners"]]==[2]
    assert not scoped["structural_examples"]
    assert scoped["meaningful_active_novelty"]["witnessed_winner_count"]==1
    assert scoped["structural_analysis"]["witnessed_candidates"]==1
    assert scoped["structural_analysis"]["witnessed_distinct_candidate_bodies"] is None
    assert [row["matrix_size"] for row in scoped["structural_analysis"]["by_matrix_size"]]==[2]
    assert len(inspection["winners"])==2


def test_repeated_evaluated_designs_are_not_independent_discoveries():
    rows=[{"matrix_size":4,"method":method,"body_digest":"same-body","hardware_id":"same-cache",
           "evaluation_requested":True,"synthesized":True,"performance_eligible":False}
          for method in ("random","evolutionary")]
    rows.append({"matrix_size":4,"method":"trained","body_digest":"other-body","hardware_id":"other-cache",
                 "evaluation_requested":True,"synthesized":True,"performance_eligible":True})
    counts=candidate_identity_counts(rows)
    assert counts["total"]["evaluation_records"]==3
    assert counts["total"]["distinct_evaluated_bodies"]==2
    assert counts["total"]["distinct_evaluated_hardware_cache_ids"]==2
    assert counts["total"]["bodies_evaluated_by_multiple_methods"]==1
    assert counts["total"]["distinct_eligible_bodies"]==1


def test_primary_milestone_requires_functional_mapping_and_witness_but_not_closed_timing(tmp_path):
    path=tmp_path/"structural-analysis.json"
    difference={"status":"supported_relative_to_audited_training_sources","inactive_components_excluded":True,
                "parameter_only_difference_excluded":True,"strategy_class_absent_from_audited_train_sources":True,
                "explicit_program_witnesses":[{"temporal_mac_chunks":[{}]}]}
    inspected=[];saved=[]
    for seed in (11,23):
        candidate={"matrix_size":4,"method":"trained","search_seed":seed,"proposal_index":0,"body_digest":"same-test-body"}
        inspected.append({"candidate":candidate,"structural_eligibility":{"eligible":True},"meaningful_active_difference":difference})
        row=evaluation_row(_evaluation(timing="design_rule_violations"),size=4,method="trained",seed=seed,proposal=0)
        row["body_digest"]="same-test-body"
        saved.append({"row":row,"record":{"validation":{"valid":True,"symbolic_correct":True}}})
    path.write_text(json.dumps({"candidates":inspected}))
    inspection={"source_class_audit_complete":True,"input_artifact_sha256":{"test-corpus.jsonl":"test-sha"},
                "structural_analysis":{"candidate_analysis_path":str(path)}}
    audit={"passed":True,"observed_sha256":"test-sha"}
    result=primary_engineering_milestone(inspection,saved,tmp_path,corpus_audit=audit)
    assert result["status"]=="supported_relative_to_audited_training_observations"
    assert result["verified_mapped_trained_records"]==result["witnessed_records"]==2
    assert result["distinct_witnessed_bodies"]==1 and result["witnessed_timing_closed_records"]==0
    assert result["representatives"][0]["estimated_execution_time_ns"] is None
    assert result["establishes_learned_advantage"] is False and result["establishes_global_novelty"] is False
    saved[0]["row"]["body_digest"]="different-body";saved[1]["row"]["feasible_mapped"]=False
    rejected=primary_engineering_milestone(inspection,saved,tmp_path,corpus_audit=audit)
    assert rejected["witnessed_records"]==0 and rejected["excluded_inspection_records"]
    unbound=primary_engineering_milestone(inspection,saved,tmp_path,corpus_audit={"passed":True,"observed_sha256":"other-corpus"})
    assert unbound["witnessed_records"] is None and not unbound["source_audit_passed"]


def test_synthesis_timeouts_are_functional_passes_without_any_performance_score():
    evaluation=_evaluation();evaluation.update(status="synthesis_failed",synthesized=False,
                                               mapped_resource_budget_passed=None,synthesis={"status":"timeout"})
    evaluation.pop("timing")
    rows=[]
    for proposal in (0,1):
        row=evaluation_row(evaluation,size=8,method="random",seed=11,proposal=proposal)
        row.update(evaluation_requested=True,body_digest="reused-body")
        rows.append(row)
        assert row["functional_passed"] and not row["performance_eligible"]
        for key in ("cell_area_library_units","cell_count","operating_period_ns","estimated_execution_time_ns","estimated_matrices_per_second","area_times_initiation_ns"):
            assert row[key] is None
    counts=implementation_outcome_rows(rows)[0]
    assert counts["functional_passes"]==counts["synthesis_timeout_records"]==2
    assert counts["mapped_records"]==counts["eligible_execution_records"]==0
    assert counts["distinct_timeout_bodies"]==1


def test_complete_fixture_embeds_assets_and_labels_estimates_and_novelty(tmp_path):
    run=_run(); observations=tmp_path/"observations.jsonl"
    record={"proposal_index":0,"outcome":"evaluated","evaluation_requested":True,
            "validation":{"valid":True},"evaluation":_evaluation(),"architecture":{}}
    observations.write_text(json.dumps(record)+"\n"+json.dumps({"proposal_index":1,"outcome":"invalid"})+"\n")
    run["generated_observations"]=str(observations)
    training_dir=tmp_path/"architecture-training";training_dir.mkdir()
    (training_dir/"history.json").write_text(json.dumps([{"epoch":1,"training":{"loss":2.}}]))
    corpus=tmp_path/"test-only-observed-records.jsonl"
    corpus.write_text(json.dumps({"mode":"observed","nodes":[],"edges":[],"provenance":{"family":"test-only"}})+"\n")
    index={"status":"complete","sources":{"status":"complete","sources":[{
        "family":"source<script>","source_id":"source","training_eligible":True,"authentic_source":True,"augmentation":False}]},
        "extraction":{"status":"complete","records_path":str(corpus),"unique_correlated_views":1,
                      "records_sha256":hashlib.sha256(corpus.read_bytes()).hexdigest()},"training":{"status":"complete","parameter_count":123,"epochs":1,
            "families_by_split":{"train":["source"]},"split_counts":{"train":1}},
        "benchmark":{"status":"complete","runs":[run],"total_raw_proposals":2},
        "backend_validation":{"status":"complete","positive":True},
        "baselines":[{"name":"source baseline","evaluation":_evaluation(timing="design_rule_violations")} ]}
    (tmp_path/"architecture_index.json").write_text(json.dumps(index))
    summary=build_architecture_report(tmp_path)
    assert summary["status"]=="complete" and summary["corpus"]["admitted_independent_families"]==1
    assert summary["candidate_evaluations"][0]["estimated_execution_time_ns"]==12
    assert summary["external_baselines"][0]["estimated_execution_time_ns"] is None
    text=(tmp_path/"report.html").read_text()
    assert "source&lt;script&gt;" in text and "<script>" not in text
    assert "posterior" in text and "not novelty" in text
    images=re.findall(r'data:image/png;base64,([^\"]+)',text)
    assert len(images)>=3
    for encoded in images:Image.open(io.BytesIO(base64.b64decode(encoded))).verify()
    assert 'src="http' not in text and "<script" not in text
    assert (tmp_path/"candidate_evaluations.csv").is_file()
    assert (tmp_path/"search_comparison.csv").is_file()
    corpus.unlink()
    missing=build_architecture_report(tmp_path)
    assert missing["status"]=="partial" and missing["corpus_record_audit"]["passed"] is False
    assert missing["organization_descriptors"]==[]
