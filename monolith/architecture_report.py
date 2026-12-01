"""Saved-evidence reporting for the v0.3 architecture experiment.

The report performs no training, candidate generation or EDA evaluation. It
independently gates performance values and keeps source, simulated, mapped,
timing and novelty evidence separate.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import copy
from datetime import datetime, timezone
import hashlib
import html
import json
import math
from pathlib import Path
import statistics

from .real_report import (_csv, _details, _finite, _image, _markdown_table,
                          _num, _path, _read, _records, _stage, _table,
                          _write_json, CSS)
from .reporting import _plotting


REPORT_VERSION = "monolith-architecture-report-v1"
METHODS = ("random", "evolutionary", "empirical", "untrained", "trained")
COLORS = dict(zip(METHODS, ("#a37635", "#7b719f", "#697a84", "#b5819e", "#167559")))
BOUNDARIES = (
    "Authentic source families, source configurations, module views and generated candidates are different counting units. Correlated variants do not create independent families.",
    "Training admits source-derived observed architecture records only. Generated graphs, compiled integration adapters and verification stimuli are not authentic pretraining examples.",
    "Posterior graph reconstruction, prior generation, functional correctness, active organization and engineering performance are separate outcomes. The shared constrained composer supplies mathematical structure; reconstruction does not prove learned execution semantics.",
    "Functional verification here is finite transaction-level RTL simulation unless a separate formal result explicitly states its proof scope. Symbolic schedule validation is not a full RTL or protocol proof.",
    "Execution estimates require observed transaction cycles and independently closed sequential timing, including setup, hold and electrical checks. Clock assumptions, mapping library and interface cost must match for comparisons.",
    "Mapped cell area and pre-layout OpenSTA timing are technology-dependent estimates. No routed-chip, silicon, power or energy result is inferred.",
    "Component presence and utilization refer to declared IR and instantiated RTL/program resources before synthesis. Mapping may simplify constant arithmetic or merge logic; high-level unit provenance is not reconstructed from the mapped gate netlist.",
    "Within-search active-graph uniqueness is not novelty relative to authentic training designs. Node renaming and inactive hardware do not establish meaningful computational reorganization; parameter-only and schedule differences require separate analysis.",
)


def _rows(value, root):
    if isinstance(value, list):
        return [_stage(row, root) if isinstance(row, (str, Path)) else row for row in value if isinstance(row, (dict, str, Path))]
    if isinstance(value, dict):
        for key in ("records", "results", "entries", "baselines", "designs"):
            if isinstance(value.get(key), list):
                return _rows(value[key], root)
        return []
    return _records(value, root)


def source_table_rows(sources):
    return [{"family": row.get("family", row.get("source_id")),
             "parent_design": row.get("parent_design", row.get("source_id")),
             "repository": row.get("repository_url", row.get("repo_url")),
             "commit": row.get("commit"), "license": row.get("license_spdx", row.get("license")),
             "training_admitted": row.get("training_admitted", row.get("training_eligible")),
             "authentic_source": row.get("authentic_source"), "augmentation": row.get("augmentation"),
             "admission_reason": row.get("admission_reason"), "scope": row.get("scope")}
            for row in sources.get("sources", [])]


def training_rows(training):
    rows = []
    for control, results in training.get("controls", {}).items():
        for scope in ("by_split", "by_family"):
            for group, metrics in results.get(scope, {}).items():
                rows.append({"control": control, "scope": scope, "group": group,
                             **{key: metrics.get(key) for key in ("observations", "nodes", "known_nodes", "unknown_nodes",
                                 "node_accuracy", "known_node_accuracy", "frequency_node_accuracy", "parent_accuracy", "edge_balanced_accuracy")}})
    return rows


def learning_assessment(training):
    """Describe held-out reconstruction against saved simple controls."""
    controls=training.get("controls",{})
    trained=controls.get("trained",{}).get("by_split",{}).get("test",{})
    untrained=controls.get("untrained",{}).get("by_split",{}).get("test",{})
    node,frequency=trained.get("node_accuracy"),trained.get("frequency_node_accuracy")
    edge,untrained_edge=trained.get("edge_balanced_accuracy"),untrained.get("edge_balanced_accuracy")
    result={"scope":"Descriptive held-out posterior reconstruction; no generation or independent-family significance claim.",
            "node_accuracy_minus_frequency":node-frequency if _finite(node) and _finite(frequency) else None,
            "edge_accuracy_minus_untrained":edge-untrained_edge if _finite(edge) and _finite(untrained_edge) else None,
            "observations":trained.get("observations"),"nodes":trained.get("nodes")}
    if all(_finite(value) for value in (node,frequency,edge,untrained_edge)):
        result["observation"]=(f"Held-out node accuracy is {node:.1%}, versus {frequency:.1%} for the frequency control. "
                               f"Edge balanced accuracy is {edge:.1%}, versus {untrained_edge:.1%} for the untrained control.")
        if node<=frequency+1e-12 and edge<=untrained_edge+1e-12:
            result["interpretation"]="These fixed-decision node and edge metrics do not establish useful transfer beyond the simple controls. Ranking information requires separate analysis."
        else:
            result["interpretation"]="Any advantage on these reconstruction metrics is descriptive; the few held-out source families and shared composition grammar limit claims of transfer or search advantage."
    else:
        result["observation"]="Complete held-out reconstruction controls are not available."
        result["interpretation"]="No representation-transfer conclusion is inferred from missing controls."
    return result


def evaluation_row(evaluation, *, size=None, method=None, seed=None, proposal=None):
    """Do not accept a numeric speed from an unclosed or rejected implementation."""
    metrics, verification = evaluation.get("metrics") or {}, evaluation.get("verification") or {}
    synthesis=evaluation.get("synthesis") or {}
    timing = evaluation.get("timing") or {}
    observed = verification.get("metrics") or {}
    cycles = observed.get("latency_cycles_max")
    period = (timing.get("metrics") or {}).get("operating_period_ns")
    execution = metrics.get("estimated_execution_time_ns")
    functional = evaluation.get("functional_passed") is True and verification.get("status")=="pass"
    mapped = evaluation.get("synthesized") is True
    resource = evaluation.get("mapped_resource_budget_passed")
    feasible = functional and mapped and resource is True
    closed = timing.get("measurement_status") == "measured" and _finite(period) and period > 0
    aggregate_consistent = all(key not in metrics or (_finite(metrics[key]) and _finite(value) and
                                math.isclose(metrics[key],value,rel_tol=1e-8,abs_tol=1e-8))
                               for key,value in (("latency_cycles",cycles),("operating_period_ns",period)))
    consistent = (isinstance(cycles,int) and not isinstance(cycles,bool) and cycles > 0 and closed and aggregate_consistent
                  and _finite(execution) and math.isclose(execution, cycles * period, rel_tol=1e-8, abs_tol=1e-8))
    eligible = feasible and closed and consistent and evaluation.get("status")=="complete"
    interval=observed.get("steady_state_output_interval_cycles")
    interval_valid=_finite(interval) and interval>0 and float(interval).is_integer()
    interval_consistent=all(key not in metrics or (_finite(metrics[key]) and interval_valid and
                            math.isclose(metrics[key],interval,rel_tol=1e-8,abs_tol=1e-8))
                           for key in ("initiation_interval_cycles","observed_initiation_interval_cycles"))
    throughput=1e9/(interval*period) if eligible and interval_valid and interval_consistent else None
    if throughput is not None and metrics.get("estimated_matrices_per_second") is not None:
        recorded=metrics["estimated_matrices_per_second"]
        if not _finite(recorded) or not math.isclose(recorded,throughput,rel_tol=1e-8,abs_tol=1e-8):throughput=None
    area=metrics.get("cell_area_library_units") if mapped else None
    area_time=area*interval*period if throughput is not None and _finite(area) and area>=0 else None
    reasons = []
    if not functional: reasons.append("functional verification not passed")
    if not mapped: reasons.append("mapping not complete")
    if resource is not True: reasons.append("mapped resource budget failed or unverified")
    if not closed: reasons.append("timing not closed")
    if closed and not consistent: reasons.append("cycles × period missing or inconsistent")
    if evaluation.get("status")!="complete":reasons.append("evaluation is not complete")
    return {"matrix_size": size if size is not None else evaluation.get("size"), "method": method,
            "search_seed": seed, "proposal_index": proposal, "status": evaluation.get("status"),
            "functional_passed": functional, "verification_status": verification.get("status"),
            "formal_proof": verification.get("formal_proof"), "synthesized": mapped,
            "synthesis_status":synthesis.get("status"),
            "mapped_resource_budget_passed": resource, "feasible_mapped": feasible,
            "timing_status": timing.get("measurement_status"), "timing_closed": closed,
            "performance_eligible": eligible, "performance_exclusions": reasons,
            "cell_area_library_units": area,
            "cell_count": metrics.get("cell_count") if mapped else None,
            "flip_flop_cell_count": metrics.get("ff_count", metrics.get("flip_flop_cell_count")) if mapped else None,
            "observed_latency_cycles": cycles if functional and _finite(cycles) else None,
            "observed_initiation_interval_cycles": int(interval) if functional and interval_valid else None,
            "estimated_matrices_per_second":throughput,"area_times_initiation_ns":area_time,
            "operating_period_ns": period if closed and _finite(period) else None,
            "estimated_execution_time_ns": execution if eligible else None,
            "evaluation_id": evaluation.get("evaluation_id"), "hardware_id": evaluation.get("hardware_id"),
            "evaluation_artifact": evaluation.get("artifacts", {}).get("evaluation"),
            "failure": verification.get("failure", evaluation.get("error"))}


def candidate_rows(runs, root):
    rows, saved = [], []
    for run_index, run in enumerate(runs):
        config = run.get("config") or {}
        records = _records(run.get("generated_observations"), root)
        for record in records:
            row = evaluation_row(record.get("evaluation") or {}, size=config.get("workload", {}).get("size"),
                                 method=config.get("method"), seed=config.get("seed"), proposal=record.get("proposal_index"))
            validation = record.get("validation") or {}
            activity = validation.get("activity") or {}
            row.update(run_index=run_index, outcome=record.get("outcome"), phase=record.get("phase"),
                       valid=validation.get("valid"), body_digest=record.get("body_digest"),
                       evaluation_requested=record.get("evaluation_requested"),
                       declared_storage_bits=validation.get("storage_bits"),
                       declared_ir_nodes=len(activity) if activity else None,
                       connected_nodes=sum(x.get("structurally_connected") is True for x in activity.values()) if activity else None,
                       used_nodes=sum(x.get("used") is True for x in activity.values()) if activity else None,
                       contributing_nodes=sum(x.get("contributing") is True for x in activity.values()) if activity else None,
                       symbolic_schedule_correct=validation.get("symbolic_correct"),
                       observed_records=str(run.get("generated_observations")))
            rows.append(row)
            saved.append({"row": row, "record": record, "run": run})
    return rows, saved


def candidate_identity_counts(candidates):
    """Count records and exact identities separately, including cross-method reuse."""
    def counts(rows):
        evaluated=[row for row in rows if row.get("evaluation_requested")]
        def distinct(selected,key):return len({row[key] for row in selected if row.get(key)})
        mapped=[row for row in rows if row.get("synthesized")]
        eligible=[row for row in rows if row.get("performance_eligible")]
        methods=defaultdict(set)
        for row in evaluated:
            if row.get("body_digest"):methods[row["body_digest"]].add(row.get("method"))
        return {"proposal_records":len(rows),"evaluation_records":len(evaluated),
                "distinct_evaluated_bodies":distinct(evaluated,"body_digest"),
                "distinct_evaluated_hardware_cache_ids":distinct(evaluated,"hardware_id"),
                "mapped_records":len(mapped),"distinct_mapped_bodies":distinct(mapped,"body_digest"),
                "eligible_records":len(eligible),"distinct_eligible_bodies":distinct(eligible,"body_digest"),
                "bodies_evaluated_by_multiple_methods":sum(len(value)>1 for value in methods.values()),
                "evaluated_records_without_body_digest":sum(not row.get("body_digest") for row in evaluated),
                "evaluated_records_without_hardware_cache_id":sum(not row.get("hardware_id") for row in evaluated)}
    by_size=[];by_method=[]
    for size in sorted({row.get("matrix_size") for row in candidates},key=str):
        rows=[row for row in candidates if row.get("matrix_size")==size]
        by_size.append({"matrix_size":size,**counts(rows)})
        for method in METHODS:
            selected=[row for row in rows if row.get("method")==method]
            if selected:by_method.append({"matrix_size":size,"method":method,**counts(selected)})
    return {"total":counts(candidates),"by_matrix_size":by_size,"by_method_and_matrix_size":by_method,
            "scope":"Exact candidate-body and hardware-cache identities are deduplicated globally within each displayed population. They are not graph-isomorphism classes, guaranteed distinct mapped circuits, independent discoveries or silicon implementations. Per-method counts must not be summed to obtain global uniqueness."}


def implementation_outcome_rows(candidates):
    """Describe final saved tool outcomes without promoting intermediate counts."""
    groups=defaultdict(list)
    for row in candidates:
        if row.get("evaluation_requested"):groups[row.get("matrix_size"),row.get("method")].append(row)
    rows=[]
    for (size,method),values in sorted(groups.items(),key=lambda item:(str(item[0][0]),str(item[0][1]))):
        timeouts=[row for row in values if row.get("synthesis_status")=="timeout"]
        rows.append({"matrix_size":size,"method":method,"evaluation_records":len(values),
                     "functional_passes":sum(row.get("functional_passed") is True for row in values),
                     "mapped_records":sum(row.get("synthesized") is True for row in values),
                     "synthesis_timeout_records":len(timeouts),
                     "distinct_timeout_bodies":len({row["body_digest"] for row in timeouts if row.get("body_digest")}),
                     "synthesis_status_counts":dict(Counter(str(row.get("synthesis_status") or "not_recorded") for row in values)),
                     "timing_status_counts":dict(Counter(str(row.get("timing_status") or "not_measured") for row in values)),
                     "eligible_execution_records":sum(row.get("performance_eligible") is True for row in values)})
    return rows


def primary_engineering_milestone(inspection, saved, root, *, corpus_audit):
    """The primary functional/mapped milestone does not require timing closure."""
    census=inspection.get("structural_analysis",{})
    analysis=_stage(census.get("candidate_analysis_path"),root)
    corpus_sha=corpus_audit.get("observed_sha256")
    source_bound=bool(corpus_sha and corpus_sha in inspection.get("input_artifact_sha256",{}).values())
    source_ok=corpus_audit.get("passed") is True and inspection.get("source_class_audit_complete") is True and source_bound
    def identity(candidate):
        return (candidate.get("matrix_size"),candidate.get("search_seed"),candidate.get("method"),candidate.get("proposal_index"))
    current={identity(item["row"]):item for item in saved if item["row"].get("method")=="trained"}
    mapped={key:item for key,item in current.items() if item["row"].get("feasible_mapped") and
            item["record"].get("validation",{}).get("valid") is True and item["record"].get("validation",{}).get("symbolic_correct") is True}
    witnessed=[];matched=set();excluded=[]
    for item in analysis.get("candidates",[]):
        candidate=item.get("candidate",{});key=identity(candidate);record=mapped.get(key)
        if not record:continue
        if not candidate.get("body_digest") or candidate["body_digest"]!=record["row"].get("body_digest"):
            excluded.append({"identity":list(key),"reason":"Inspection/candidate body identity mismatch"});continue
        matched.add(key)
        difference=item.get("meaningful_active_difference",{})
        if not (source_ok and item.get("structural_eligibility",{}).get("eligible") is True and
                difference.get("status")=="supported_relative_to_audited_training_sources" and
                difference.get("inactive_components_excluded") is True and difference.get("parameter_only_difference_excluded") is True and
                difference.get("strategy_class_absent_from_audited_train_sources") is True and difference.get("explicit_program_witnesses")):
            continue
        row=record["row"]
        witnessed.append({key:row.get(key) for key in ("matrix_size","search_seed","method","proposal_index","body_digest",
            "cell_area_library_units","cell_count","flip_flop_cell_count","observed_latency_cycles","timing_status","timing_closed",
            "performance_eligible","estimated_execution_time_ns")}|{"witnessed_outputs":len(difference["explicit_program_witnesses"])})
    available=source_ok and "candidates" in analysis
    preferred={identity(row.get("candidate",{})) for row in [*inspection.get("structural_examples",[]),*inspection.get("winners",[])]}
    representatives=[row for row in witnessed if identity(row) in preferred]
    if not representatives and witnessed:representatives=[witnessed[0]]
    bodies={row["body_digest"] for row in witnessed}
    return {"status":"supported_relative_to_audited_training_observations" if witnessed else "not_established_in_loaded_records" if available else "unavailable_or_unverified_evidence",
            "verified_mapped_trained_records":len(mapped),"inspected_verified_mapped_records":len(matched),
            "uninspected_verified_mapped_records":len(set(mapped)-matched),
            "witnessed_records":len(witnessed) if available else None,"distinct_witnessed_bodies":len(bodies) if available else None,
            "witnessed_timing_closed_records":sum(row["timing_closed"] is True for row in witnessed) if available else None,
            "representatives":representatives,"witnesses":witnessed,"excluded_inspection_records":excluded,
            "source_corpus_identity_bound":source_bound,"source_audit_passed":source_ok,
            "establishes_learned_advantage":False,"establishes_global_novelty":False,
            "scope":"Functionally verified, mapped and resource-admissible trained candidates with result-contributing temporal MAC chunks feeding separate reduction, absent from audited training observations. Timing closure is a separate stronger gate, not a requirement for this bounded primary milestone. Distinct body IDs are not independent isomorphism classes. Shared-grammar controls, unknown source execution and the tiny corpus prevent learned-attribution or global-novelty claims."}


def organization_rows(observed, saved, reference_records=()):
    """Describe coarse motifs without comparing unknown and known execution."""
    from .architecture_graph import algorithmic_signature
    rows=[]
    for record in [*observed,*reference_records]:
        try: signature=algorithmic_signature(record)
        except (ValueError,KeyError,TypeError): continue
        provenance=record.get("provenance") or {}
        rows.append({"origin":"external_reference_observed" if record.get("training_admitted") is False else "authentic_observed","family":provenance.get("family"),
                     "split":record.get("split"),"view_id":record.get("view_id"),
                     "method":None,"matrix_size":None,"search_seed":None,"proposal_index":None,
                     **signature})
    for item in saved:
        row,record=item["row"],item["record"]
        if not row["functional_passed"] or not record.get("architecture"): continue
        try: signature=algorithmic_signature(record["architecture"])
        except (ValueError,KeyError,TypeError): continue
        rows.append({"origin":"generated_verified","family":None,"split":None,"view_id":None,
                     **{key:row[key] for key in ("method","matrix_size","search_seed","proposal_index")},**signature})
    train_classes={tuple(row.get("computation_strategies",[])) for row in rows if row.get("split")=="train"}
    reference_classes={tuple(row.get("computation_strategies",[])) for row in rows if row["origin"]!="generated_verified"}
    for row in rows:
        if row["origin"]=="generated_verified":
            classes=tuple(row.get("computation_strategies",[]))
            row["strategy_class_set_unseen_in_training"]=classes not in train_classes if train_classes else None
            row["strategy_class_set_unseen_in_reference_graphs"]=classes not in reference_classes if reference_classes else None
    return rows


def paired_statistics(runs, candidates, expected_methods=None):
    """Aggregate only the saved eligible candidates; missing seeds stay missing."""
    per_run = []
    for index, run in enumerate(runs):
        config = run.get("config", {})
        group = [row for row in candidates if row["run_index"] == index]
        values = [row["estimated_execution_time_ns"] for row in group if row["performance_eligible"]]
        per_run.append({"matrix_size": config.get("workload", {}).get("size"), "search_seed": config.get("seed"),
                        "method": config.get("method"), "raw_cap": config.get("proposal_budget"),
                        "evaluation_cap": config.get("synthesis_budget"), "eligible_candidates": len(values),
                        "best_execution_ns": min(values) if values else None,
                        "observations_loaded": len(group), **run.get("counts", {})})
    groups = defaultdict(list)
    for row in per_run: groups[row["matrix_size"], row["method"]].append(row)
    aggregates = []
    for (size, method), rows in sorted(groups.items(), key=lambda item: (str(item[0][0]), str(item[0][1]))):
        values = [row["best_execution_ns"] for row in rows if _finite(row["best_execution_ns"])]
        aggregates.append({"matrix_size": size, "method": method, "search_seeds": len(rows), "eligible_seeds": len(values),
                           "mean_best_execution_ns": statistics.mean(values) if values else None,
                           "median_best_execution_ns": statistics.median(values) if values else None,
                           "std_best_execution_ns": statistics.stdev(values) if len(values) > 1 else None,
                           "best_execution_ns": min(values) if values else None,
                           "worst_execution_ns": max(values) if values else None})
    pairs = []
    expected=set(expected_methods or [row["method"] for row in per_run])
    by_pair = defaultdict(list)
    for row in per_run: by_pair[row["matrix_size"], row["search_seed"]].append(row)
    for (size, seed), rows in sorted(by_pair.items(), key=lambda item: (str(item[0][0]), str(item[0][1]))):
        values = {row["method"]: row["best_execution_ns"] for row in rows}
        known = {key: value for key, value in values.items() if _finite(value)}
        pair_runs=[run for run in runs if run.get("config",{}).get("workload",{}).get("size")==size
                   and run.get("config",{}).get("seed")==seed]
        pair_budget_passed=budget_audit(pair_runs)["passed"] is True
        complete = set(known) == expected and set(values) == expected and len(values) > 1 and pair_budget_passed
        conventional = [value for method, value in known.items() if method in {"random", "evolutionary", "empirical"}]
        trained = known.get("trained")
        pairs.append({"matrix_size": size, "search_seed": seed, "best_execution_ns": values,
                      "complete_comparison": complete,
                      "paired_budget_audit_passed": pair_budget_passed,
                      "winning_methods": [method for method, value in known.items() if value == min(known.values())] if complete else [],
                      "trained_improvement_fraction_vs_best_conventional": (min(conventional)-trained)/min(conventional)
                          if complete and conventional and trained is not None and min(conventional) > 0 else None})
    return per_run, aggregates, pairs


def budget_audit(runs):
    groups = defaultdict(list)
    for run in runs:
        config = run.get("config", {})
        groups[config.get("workload", {}).get("size"), config.get("seed")].append(config)
    violations = []
    for group, configs in groups.items():
        for key in ("proposal_budget", "synthesis_budget", "constraints", "samples", "objective"):
            values = {json.dumps(config.get(key), sort_keys=True) for config in configs}
            if len(values) > 1: violations.append({"matrix_size": group[0], "seed": group[1], "field": key})
    return {"passed": not violations if groups else None, "paired_groups": len(groups), "violations": violations,
            "scope": "Equal saved raw/evaluation caps, resource constraints and verification samples within each paired search seed and workload. This does not establish identical realized expensive-job counts."}


def _source_records(extraction, root):
    for key in ("records_path", "architectures_path", "corpus_path", "records", "architectures"):
        rows = _records(extraction.get(key), root)
        if rows: return rows
    return _records(root / "corpus/architectures.jsonl", root)


def _corpus_audit(extraction, observed, root, load_error=None):
    path = next((_path(extraction[key],root) for key in ("records_path","architectures_path","corpus_path")
                 if isinstance(extraction.get(key),(str,Path))),root/"corpus/architectures.jsonl")
    issues=[]
    if load_error:issues.append("Unreadable corpus records: "+load_error)
    if extraction and not observed:issues.append("No observed corpus records were loaded")
    expected_count=extraction.get("unique_correlated_views")
    if isinstance(expected_count,int) and len(observed)!=expected_count:
        issues.append("Observed record count differs from the extraction summary")
    expected_sha=extraction.get("records_sha256")
    measured_sha=hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    if expected_sha and expected_sha!=measured_sha:issues.append("Corpus file checksum is missing or changed")
    for graph in extraction.get("graphs",[]):
        if not graph.get("path"):continue
        graph_path=_path(graph["path"],root)
        if not graph_path.is_file() or (graph.get("sha256") and hashlib.sha256(graph_path.read_bytes()).hexdigest()!=graph["sha256"]):
            issues.append("Observed reference graph is missing or changed: "+str(graph_path))
    return {"passed":not issues if extraction else None,"issues":issues,"loaded_records":len(observed),
            "expected_records":expected_count,"records_path":str(path),"expected_sha256":expected_sha,
            "observed_sha256":measured_sha,"checksum_verified":expected_sha==measured_sha if expected_sha else None,
            "scope":"Saved corpus presence/count/checksum; source-lineage and leakage audits remain separately recorded."}


def _baselines(value, root):
    rows, originals = [], []
    for record in _rows(value, root):
        evaluation = _stage(record.get("evaluation", record.get("result", {})), root)
        if not evaluation and "functional_passed" in record: evaluation = record
        label = record.get("name", record.get("method", record.get("architecture", record.get("label", "external reference"))))
        row = evaluation_row(evaluation, size=record.get("matrix_size", record.get("size")), method=str(label))
        row["training_eligible"] = record.get("training_eligible", False)
        rows.append(row)
        originals.append(record)
    return rows, originals


def inspection_rows(inspection, root, *, source_audited=True):
    rows, details=[],[]
    for winner in inspection.get("winners",[]):
        item=_stage(winner.get("inspection_path"),root)
        candidate=winner.get("candidate",{});performance=candidate.get("performance",{})
        facts=item.get("program_and_resource_facts",{});nearest=item.get("nearest_training_sources",[])
        conventional=item.get("strongest_conventional_comparison",{})
        difference=winner.get("meaningful_active_difference",{})
        structural_only=winner.get("selection_kind")=="structural_example" or winner.get("selection")=="structural_example"
        original=_stage(candidate.get("record_path"),root)
        checked=evaluation_row(original.get("evaluation",{})) if original else {}
        rows.append({"matrix_size":winner.get("matrix_size"),"selection":winner.get("selection"),
            "selection_kind":"structural_example" if structural_only else "timing_closed_winner",
            "timing_status":candidate.get("timing_measurement_status"),
            "search_seed":candidate.get("search_seed"),"proposal_index":candidate.get("proposal_index"),
            "execution_ns":performance.get("execution_ns") if performance.get("eligible") is True and not structural_only else None,
            "area_library_units":performance.get("mapped_cell_area_library_units"),
            "observed_cycles":performance.get("latency_cycles"),"operating_period_ns":performance.get("operating_period_ns"),
            "observed_initiation_interval_cycles":checked.get("observed_initiation_interval_cycles"),
            "estimated_matrices_per_second":checked.get("estimated_matrices_per_second") if not structural_only else None,
            "area_times_initiation_ns":checked.get("area_times_initiation_ns") if not structural_only else None,
            "scheduled_cycles":facts.get("scheduled_cycles"),"dependency_depth":facts.get("critical_dependency_depth"),
            "peak_parallel_operations":facts.get("peak_parallel_operations"),
            "nearest_source_family":nearest[0].get("source",{}).get("provenance",{}).get("family") if nearest else None,
            "nearest_source_distance_surrogate":nearest[0].get("distance",{}).get("distance") if nearest else None,
            "conventional_method":conventional.get("candidate",{}).get("method"),
            "improvement_fraction_vs_conventional":conventional.get("execution_improvement_fraction") if conventional.get("comparison_conditions_equal") is True and not structural_only else None,
            "meaningful_difference_status":difference.get("status") if source_audited else "unknown: current corpus unverified",
            "witnessed_output_count":len(difference.get("explicit_program_witnesses",[])) if source_audited else None,
            "inspection_path":winner.get("inspection_path"),"artifacts":winner.get("artifacts",{})})
        details.append(item)
    return rows,details


def _cohort_inspection(inspection, sizes):
    """Restrict visible selections/counts; preserve broader audits separately."""
    if sizes is None:return inspection
    scoped=copy.deepcopy(inspection);sizes=set(sizes)
    for key in ("winners","structural_examples"):
        scoped[key]=[row for row in scoped.get(key,[]) if row.get("matrix_size") in sizes]
    census=scoped.get("structural_analysis",{})
    all_rows=census.get("by_matrix_size",[])
    kept=[row for row in all_rows if row.get("matrix_size") in sizes]
    excluded=[row for row in all_rows if row.get("matrix_size") not in sizes]
    for key,value in list(census.items()):
        if isinstance(value,int) and not isinstance(value,bool):
            if "distinct" in key:
                # No inferred global uniqueness from a sum of per-workload identities.
                if any(row.get(key,0) for row in excluded):census[key]=None
            else:
                census[key]=sum(row[key] for row in kept) if all_rows and all(isinstance(row.get(key),int) for row in kept) else None
    census["by_matrix_size"]=kept
    census["cohort_scope"]="Only completed workload sizes "+str(sorted(sizes))+"; broader saved inspection is supplementary."
    witnessed=[row for row in scoped.get("winners",[]) if row.get("meaningful_active_difference",{}).get("status")=="supported_relative_to_audited_training_sources"]
    if scoped.get("meaningful_active_novelty"):
        meaningful=scoped["meaningful_active_novelty"]
        meaningful["witnessed_selection_count"]=len(witnessed)
        bodies={row.get("candidate",{}).get("body_digest") for row in witnessed}
        meaningful["witnessed_winner_count"]=len(bodies) if None not in bodies else None
        meaningful["status"]="supported_relative_to_audited_training_sources" if witnessed else "unknown"
        meaningful["cohort_scope"]=census["cohort_scope"]
    scoped["cohort_matrix_sizes"]=sorted(sizes)
    return scoped


def sensitivity_rows(sensitivity):
    rows=[]
    for case in sensitivity.get("records",[]):
        row=evaluation_row(case.get("evaluation",{}),size=case.get("matrix_size"),method=case.get("method"))
        strict_closed=case.get("measured",{}).get("timing_closed") is True
        if not strict_closed:
            row.update(performance_eligible=False,timing_closed=False,estimated_execution_time_ns=None,operating_period_ns=None,
                       estimated_matrices_per_second=None,area_times_initiation_ns=None)
        row.update(output_load_ff=case.get("output_load_ff"),mapping_output_load_ff=case.get("mapping_output_load_ff"),
                   case_status=case.get("status"),candidate_id=case.get("candidate_id"),variant=case.get("variant"),
                   rank=case.get("rank") if row["performance_eligible"] else None,
                   execution_ratio_to_default=case.get("execution_ratio_to_default") if row["performance_eligible"] else None)
        rows.append(row)
    return rows


def _sensitivity_plot(rows, assets):
    sizes=sorted({row["matrix_size"] for row in rows if isinstance(row.get("matrix_size"),int)})
    if not sizes or not any(row["performance_eligible"] for row in rows):return None
    plt=_plotting();fig,axes=plt.subplots(1,len(sizes),figsize=(5*len(sizes),4),squeeze=False)
    for size,ax in zip(sizes,axes[0]):
        methods=sorted({row["method"] for row in rows if row["matrix_size"]==size})
        for method in methods:
            cases=sorted((row for row in rows if row["matrix_size"]==size and row["method"]==method),key=lambda row:row["output_load_ff"])
            if not any(row["performance_eligible"] for row in cases):continue
            ax.plot([row["output_load_ff"] for row in cases],
                    [row["estimated_execution_time_ns"] if row["performance_eligible"] else float("nan") for row in cases],
                    marker="o",label=method,color=COLORS.get(method,"#31464d"))
        ax.set(title=f"N = {size}",xlabel="Operational output load (fF)",ylabel="Execution estimate (ns)")
        ax.grid(alpha=.2)
        if ax.lines:ax.legend(fontsize=8)
    fig.tight_layout();path=assets/"output_load_sensitivity.png";fig.savefig(path,dpi=140);plt.close(fig)
    return path,"Frozen selected architectures and original 5 fF mapping. Only STA output loading varies; missing closure has no point or execution score. This is post-selection sensitivity, not independent search or silicon measurement."


def _training_plot(training, root, assets):
    records = _records(training.get("history", root / "architecture-training/history.json"), root)
    points = [(r.get("epoch"), r.get("training", {}).get("loss")) for r in records]
    points = [(x, y) for x, y in points if _finite(x) and _finite(y)]
    if not points: return None
    plt = _plotting(); fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(*zip(*points), color=COLORS["trained"], marker="o" if len(points) < 4 else None)
    ax.set(xlabel="Epoch", ylabel="Recorded VAE training loss", title="Authentic-source architecture reconstruction training")
    ax.grid(alpha=.2); fig.tight_layout(); path = assets / "training.png"
    fig.savefig(path, dpi=140); plt.close(fig)
    return path, "Saved training loss. This is posterior reconstruction training, not a generation or hardware-performance score."


def _curve_plot(runs, candidates, assets, *, evaluator_axis=False):
    sizes = sorted({row["matrix_size"] for row in candidates if isinstance(row.get("matrix_size"), int)})
    if not sizes: return None
    plt = _plotting(); fig, axes = plt.subplots(1, len(sizes), figsize=(5*len(sizes), 4), squeeze=False)
    from matplotlib.ticker import MaxNLocator
    any_points = False
    for size, ax in zip(sizes, axes[0]):
        labels = set()
        for index, run in enumerate(runs):
            rows = sorted((r for r in candidates if r["run_index"] == index and r["matrix_size"] == size), key=lambda r:r["proposal_index"])
            points, best, requests = [], None, 0
            for row in rows:
                requests+=int(row.get("evaluation_requested") is True)
                value = row["estimated_execution_time_ns"]
                if row["performance_eligible"]: best = value if best is None else min(best, value)
                if best is not None: points.append((requests if evaluator_axis else row["proposal_index"]+1, best))
            if points:
                method = run["config"]["method"]
                ax.step(*zip(*points), where="post", color=COLORS.get(method), alpha=.7,marker=".",
                        label=method if method not in labels else None)
                labels.add(method); any_points=True
        ax.set(title=f"Signed INT8 matmul {size}×{size}", xlabel="Online evaluation requests" if evaluator_axis else "Raw architecture proposals", ylabel="Best eligible execution estimate (ns)")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=.2)
        if labels: ax.legend(fontsize=8)
    if not any_points: plt.close(fig); return None
    fig.tight_layout(); path=assets/("discovery_evaluator_requests.png" if evaluator_axis else "discovery_curves.png"); fig.savefig(path,dpi=140); plt.close(fig)
    scope="These curves count reserved online evaluation requests, including cache reuse, not physical tool processes." if evaluator_axis else "These curves count all raw proposals, including invalid and duplicate proposals."
    return path,"One line per search seed; equal curves can overlap. Missing timing closure produces no speed score. "+scope


def _area_plot(candidates, baselines, assets):
    selected = [row for row in candidates if row["performance_eligible"] and _finite(row["cell_area_library_units"])]
    if not selected: return None
    sizes=sorted({row["matrix_size"] for row in selected}); plt=_plotting()
    fig,axes=plt.subplots(1,len(sizes),figsize=(5*len(sizes),4),squeeze=False)
    for size,ax in zip(sizes,axes[0]):
        for method in METHODS:
            rows=[r for r in selected if r["matrix_size"]==size and r["method"]==method]
            if rows: ax.scatter([r["cell_area_library_units"] for r in rows],[r["estimated_execution_time_ns"] for r in rows],label=method,color=COLORS[method],s=25,alpha=.65)
        for row in baselines:
            if row["matrix_size"]==size and row["performance_eligible"] and _finite(row["cell_area_library_units"]):
                ax.scatter(row["cell_area_library_units"],row["estimated_execution_time_ns"],marker="X",s=85,label=row["method"],edgecolors="black")
        ax.set(title=f"{size}×{size}",xlabel="Mapped area (library units)",ylabel="Execution estimate (ns)");ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.tight_layout();path=assets/"area_execution.png";fig.savefig(path,dpi=140);plt.close(fig)
    return path,"Only functionally passing, fully mapped, resource-qualified designs with closed timing are plotted. Area is a library estimate; no equal-area superiority is inferred from this plot."


def _active_plot(record, assets, name):
    graph=record.get("architecture") or {}; nodes=graph.get("nodes") or []
    activity=(record.get("validation") or {}).get("activity") or {}
    active=[node for node in nodes if activity.get(node["id"],{}).get("contributing") is True]
    if not active or len(active)>64: return None
    import networkx as nx
    plt=_plotting();network=nx.DiGraph();labels={};colors=[]
    for node in active:
        ident=node["id"];network.add_node(ident)
        detail=f"{node.get('width','?')}b × {node.get('depth','?')}" if node.get("kind")=="bank" else node.get("kind","?")
        labels[ident]=f"{ident}\n{detail}";colors.append("#cfe2df" if node.get("kind")=="bank" else "#e6cbb0")
    active_edges={tuple(edge) for edge in (record.get("validation") or {}).get("contributing_edges",[])}
    for edge in graph.get("edges",[]):
        if edge["src"] in network and edge["dst"] in network and (not active_edges or (edge["src"],edge["dst"],edge.get("port")) in active_edges):
            network.add_edge(edge["src"],edge["dst"])
    pos=nx.circular_layout(network);side=max(8,len(active)*.25);fig,ax=plt.subplots(figsize=(side,side))
    nx.draw_networkx(network,pos,labels=labels,node_color=colors,node_size=1400,font_size=7,arrows=True,edge_color="#73868b",ax=ax)
    ax.set(xlim=(-1.18,1.18),ylim=(-1.18,1.18));ax.set_aspect("equal")
    ax.set_title(f"Contributing datapath: {name}");ax.axis("off");fig.tight_layout()
    path=assets/(name.replace("/","_")+"_active.png");fig.savefig(path,dpi=140);plt.close(fig)
    evaluation=evaluation_row(record.get("evaluation",{}))
    timing=f"Timing status: {evaluation['timing_status'] or 'unavailable'}; "
    timing+=(f"eligible execution estimate {_num(evaluation['estimated_execution_time_ns'])} ns." if evaluation["performance_eligible"] else "no eligible execution-time estimate.")
    return path,f"{name}: {len(active)} contributing nodes of {len(nodes)} declared IR nodes with corresponding RTL instances before synthesis. Mapping may simplify or merge logic; per-unit post-map provenance is not reconstructed. Diagram positions are not chip placement. Contribution is derived from the explicit program; independent RTL verification is reported separately. "+timing


def _source_plot(record, assets, number):
    nodes=record.get("nodes",[])
    if not nodes or len(nodes)>48:return None
    import networkx as nx
    plt=_plotting();graph=nx.DiGraph();labels={};colors=[]
    family=record.get("provenance",{}).get("family","source")
    for i,node in enumerate(nodes):
        graph.add_node(node["id"])
        width=node.get("width")
        labels[node["id"]]=f"{i}: {node['kind']}"+(f"\n{width} bits" if _finite(width) else "")
        colors.append("#e6cbb0" if node["kind"] in {"mul","add","mac"} else "#cfe2df")
    hidden=0
    for edge in record.get("edges",[]):
        if edge.get("port")=="control":hidden+=1;continue
        if edge["src"] in graph and edge["dst"] in graph:graph.add_edge(edge["src"],edge["dst"])
    side=max(8,len(nodes)*.29);fig,ax=plt.subplots(figsize=(side,side))
    nx.draw_networkx(graph,nx.circular_layout(graph),labels=labels,node_color=colors,node_size=1400,font_size=7,arrows=True,edge_color="#73868b",ax=ax)
    ax.set(xlim=(-1.18,1.18),ylim=(-1.18,1.18));ax.set_aspect("equal")
    ax.set_title(f"Observed source structure: {family}");ax.axis("off");fig.tight_layout()
    path=assets/f"observed_source_{number}.png";fig.savefig(path,dpi=140);plt.close(fig)
    return path,(f"{family}: one actual source-derived view with {len(nodes)} nodes. {hidden} control transfers are hidden in this data-path diagram; exact source-cell, bit and port witnesses remain in the corpus JSON. "
                 "This is static structure, not an inferred source execution schedule. Node numbers refer to the view's saved node order.")


def _schedule_plot(record, assets, name):
    graph=record.get("architecture") or {};program=graph.get("program") or []
    contributing=set((record.get("validation") or {}).get("contributing_operations",[]))
    selected=[op for index,op in enumerate(program) if index in contributing]
    units=sorted({str(op.get("unit")) for op in selected})
    if not selected or len(units)>48:return None
    plt=_plotting();fig,ax=plt.subplots(figsize=(10,max(4,len(units)*.25)));indices={unit:i for i,unit in enumerate(units)}
    for kind,color in (("mac","#167559"),("mul","#a37635"),("add","#7b719f")):
        rows=[op for op in selected if op.get("op")==kind]
        if rows:ax.scatter([op["cycle"] for op in rows],[indices[str(op["unit"])] for op in rows],marker="s",s=12,label=kind,color=color)
    ax.set_yticks(range(len(units)),units,fontsize=7);ax.set(xlabel="Explicit program cycle",ylabel="Declared RTL arithmetic unit",title=f"Contributing schedule: {name}")
    ax.grid(alpha=.2);ax.legend(fontsize=8);fig.tight_layout();path=assets/(name.replace("/","_")+"_schedule.png");fig.savefig(path,dpi=140);plt.close(fig)
    return path,"Program operation placement on declared RTL units, not a measured transaction-latency trace or post-map unit census. Independent simulation includes the actual transaction and reset/interface behavior."


def _temporal_witness(details, root, assets):
    """Show one inspected dependency slice, preserving actual operation identities."""
    for item in details:
        witnesses=item.get("meaningful_active_difference",{}).get("explicit_program_witnesses",[])
        candidate=item.get("candidate",{})
        record=_stage(candidate.get("record_path"),root);graph=record.get("architecture",{})
        program=graph.get("program",[])
        if not witnesses or not program:continue
        witness=witnesses[0]
        indices=set(witness.get("partial_sum_leaf_operations",[])+witness.get("reduction_operations",[]))
        for chunk in witness.get("temporal_mac_chunks",[]):indices.update(chunk.get("operation_indices",[]))
        contributing=set(record.get("validation",{}).get("contributing_operations",[]))
        if not indices or not indices<=contributing or any(not isinstance(i,int) or not 0<=i<len(program) for i in indices):continue
        def ref(value):
            if not isinstance(value,dict):return "—"
            if "const" in value:return str(value["const"])
            return str(value.get("bank"))+"["+str(value.get("addr"))+"]"
        writers={};dependencies=defaultdict(list);by_cycle=defaultdict(list)
        for number,operation in enumerate(program):by_cycle[operation["cycle"]].append((number,operation))
        for cycle in sorted(by_cycle):
            for number,operation in by_cycle[cycle]:
                for key in ("a","b","c"):
                    operand=operation.get(key,{})
                    prior=writers.get((operand.get("bank"),operand.get("addr")))
                    if number in indices and prior in indices:dependencies[number].append(prior)
            for number,operation in by_cycle[cycle]:
                dst=operation.get("dst",{});writers[dst.get("bank"),dst.get("addr")]=number
        usage=Counter(operation.get("unit") for operation in program)
        rows=[{"operation_index":i,"cycle":program[i]["cycle"],"unit":program[i]["unit"],"op":program[i]["op"],
               "a":ref(program[i].get("a")),"b":ref(program[i].get("b")),"c":ref(program[i].get("c")),
               "destination":ref(program[i].get("dst")),"dependency_operations":sorted(set(dependencies[i])),
               "full_program_operations_on_unit":usage[program[i]["unit"]]} for i in sorted(indices,key=lambda i:(program[i]["cycle"],i))]
        evidence={"candidate":candidate,"witness":witness,"operations":rows,"zero_based_operation_indices":True,
                  "scope":"One output-contributing slice from the exact inspected program; omitted operations still use the same declared RTL units and banks. Read operands before end-of-cycle writes. Synthesis may simplify or merge logic; this is not a per-unit mapped-gate census. No latency/timing improvement is inferred."}
        if len(rows)>20:return None,evidence
        units=list(dict.fromkeys(row["unit"] for row in rows));positions={unit:i for i,unit in enumerate(units)}
        plt=_plotting();fig,ax=plt.subplots(figsize=(12,max(4.5,len(units)*1.1)))
        locations={row["operation_index"]:(row["cycle"],positions[row["unit"]]) for row in rows}
        for row in rows:
            x,y=locations[row["operation_index"]]
            for prior in row["dependency_operations"]:
                ax.annotate("",xy=(x,y),xytext=locations[prior],zorder=1,arrowprops={"arrowstyle":"->","color":"#71828a","shrinkA":25,"shrinkB":25,
                    "connectionstyle":"arc3,rad="+str(.22 if locations[prior][1]==y else -.18 if x-locations[prior][0]>4 else 0)})
            ax.text(x,y,f"op {row['operation_index']} · {row['op']}\n{row['destination']}",ha="center",va="center",fontsize=8,
                    bbox={"boxstyle":"round,pad=.4","facecolor":"#cfe2df" if row["op"]=="mac" else "#e6cbb0","edgecolor":"#637b82"})
        ax.set_yticks(range(len(units)),[unit+f" ({usage[unit]} full-program ops)" for unit in units])
        ax.set_xticks(sorted({row["cycle"] for row in rows}));ax.set_xlim(min(row["cycle"] for row in rows)-1,max(row["cycle"] for row in rows)+1)
        ax.set_ylim(len(units)-.4,-.6);ax.grid(axis="x",alpha=.2)
        ax.set(xlabel="Explicit program cycle (not measured transaction latency)",ylabel="Reused declared RTL arithmetic unit",
               title=f"Inspected temporal slice: N{candidate.get('matrix_size')}, seed {candidate.get('search_seed')}, proposal {candidate.get('proposal_index')}, output {witness.get('output_flat_index')}")
        fig.tight_layout();path=assets/"inspected_temporal_witness.png";fig.savefig(path,dpi=140);plt.close(fig)
        return (path,evidence["scope"]+" Arrows follow actual stored-value dependencies; separate boxes are operations, not extra hardware."),evidence
    return None,{}


def _tables(rows, fields):
    return [[_num(row.get(key)) if _finite(row.get(key)) else "—" if row.get(key) is None else row.get(key) for key in fields] for row in rows]


def _freeze_interim_evidence(index, root, destination, hashes):
    """Copy inputs used by a report; leave original EDA jobs and campaign state alone."""
    copied={}
    def freeze(value,relative):
        if not value:return value
        source=_path(value,root)
        if not source.is_file():
            target=destination/"missing-inputs"/relative
            index["interim_snapshot"].setdefault("missing_source_inputs",[]).append({"source":str(source),"snapshot_missing_path":str(target)})
            return str(target)
        if str(source) in copied:return copied[str(source)]
        payload=source.read_bytes();digest=hashlib.sha256(payload).hexdigest()
        if str(source) in hashes and hashes[str(source)]!=digest:
            raise RuntimeError("A source artifact changed during the snapshot: "+str(source))
        target=destination/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(payload)
        hashes[str(source)]=digest;copied[str(source)]=str(target)
        return str(target)
    extraction=index.get("extraction",{})
    if extraction.get("records_path"):
        extraction["records_path"]=freeze(extraction["records_path"],Path("corpus/architectures.jsonl"))
    for number,graph in enumerate(extraction.get("graphs",[])):
        if graph.get("path"):graph["path"]=freeze(graph["path"],Path(f"corpus/graphs/{number}.json"))
    training=index.get("training",{})
    if training.get("history"):training["history"]=freeze(training["history"],Path("architecture-training/history.json"))
    for name in ("checkpoint","initial_checkpoint"):
        if training.get(name):training[name]=freeze(training[name],Path("checkpoints")/(name+".pt"))
    diagnostics=index.get("diagnostics",{})
    inspection=diagnostics.get("inspection",{})
    for kind in ("winners","structural_examples"):
        for number,selection in enumerate(inspection.get(kind,[])):
            directory=Path("inspection")/kind/str(number)
            source=_path(selection.get("inspection_path"),root)
            available=source is not None and source.is_file()
            if not available:
                if source:selection["inspection_path"]=freeze(source,directory/"inspection.json")
                details={}
            else:
                payload=source.read_bytes();details=json.loads(payload)
                hashes[str(source)]=hashlib.sha256(payload).hexdigest()
            candidate=selection.get("candidate",{})
            stored=details.get("candidate",{})
            if candidate.get("body_digest") and stored.get("body_digest") and candidate["body_digest"]!=stored["body_digest"]:
                raise RuntimeError("Inspection selection changed during snapshot")
            artifacts={**details.get("artifacts",{}),**selection.get("artifacts",{})}
            for label,value in artifacts.items():
                artifacts[label]=freeze(value,directory/(label+".json"))
            selection["artifacts"]=artifacts;details["artifacts"]=artifacts
            for record in (candidate,stored):
                if record.get("record_path"):
                    record["record_path"]=freeze(record["record_path"],directory/"proposal-record.json")
            details["snapshot_origin_inspection_path"]=str(source)
            if available:
                path=destination/directory/"inspection.json";_write_json(path,details)
                selection["inspection_path"]=str(path)
    for census in ("structural_analysis","method_structural_analysis"):
        record=inspection.get(census,{})
        if record.get("candidate_analysis_path"):
            record["candidate_analysis_path"]=freeze(record["candidate_analysis_path"],Path("inspection")/(census+".json"))
    for key,value in list(diagnostics.items()):
        if isinstance(value,(str,Path)):
            diagnostics[key]=freeze(value,Path("audit")/(_path(value,root).name))
        elif isinstance(value,list) and all(isinstance(item,(str,Path)) for item in value):
            diagnostics[key]=[freeze(item,Path("audit")/(_path(item,root).name)) for item in value]
    index["interim_snapshot"]["copied_source_artifacts"]=copied
    index["interim_snapshot"]["copied_artifact_sha256"]={target:hashes[source] for source,target in copied.items()}


def build_interim_architecture_report(run_dir, campaign_name="main", *, output_dir=None):
    """Snapshot fully completed workload cohorts without writing campaign state."""
    root=Path(run_dir).resolve()
    if not campaign_name or Path(campaign_name).name!=campaign_name or campaign_name in {".",".."}:
        raise ValueError("Campaign name must be one directory component")
    campaign=root/"architecture-benchmarks"/campaign_name
    specification_path=campaign/"campaign.json"
    specification=_read(specification_path)
    if not isinstance(specification,dict):raise FileNotFoundError(specification_path)
    started=datetime.now(timezone.utc)
    index_path=root/"architecture_index.json";index_payload=index_path.read_bytes()
    index=copy.deepcopy(json.loads(index_payload))
    hashes={str(index_path):hashlib.sha256(index_payload).hexdigest(),
            str(specification_path):hashlib.sha256(specification_path.read_bytes()).hexdigest()}
    completed,not_completed,invalid={},[],[]
    for size in specification["matrix_sizes"]:
        cohort=[]
        for seed in specification["seeds"]:
            for method in specification["methods"]:
                path=campaign/f"N{size}"/f"seed{seed}"/method/"summary.json"
                if not path.is_file():
                    not_completed.append({"matrix_size":size,"seed":seed,"method":method});continue
                try:payload=path.read_bytes();record=json.loads(payload)
                except (OSError,ValueError):invalid.append(str(path));continue
                config=record.get("config",{})
                correct=(record.get("status")=="complete" and config.get("method")==method and
                         config.get("seed")==seed and config.get("workload",{}).get("size")==size and
                         config.get("proposal_budget")==specification.get("proposal_budget_per_method_seed_size") and
                         config.get("synthesis_budget")==specification.get("synthesis_budget_per_method_seed_size"))
                correct=correct and all(config.get(key)==specification[key] for key in
                    ("objective","samples","checkpoint","implementation_sha256") if key in specification)
                if "constraints_by_size" in specification:
                    correct=correct and config.get("constraints")==specification["constraints_by_size"].get(str(size))
                if not correct:
                    invalid.append(str(path));continue
                record["generated_observations"]=str(_path(record["generated_observations"],root))
                ledger=Path(record["generated_observations"])
                if not ledger.is_file():invalid.append(str(path));continue
                hashes[str(path)]=hashlib.sha256(payload).hexdigest()
                hashes[str(ledger)]=hashlib.sha256(ledger.read_bytes()).hexdigest()
                cohort.append(record)
        completed[size]=cohort
    expected_per_size=len(specification["seeds"])*len(specification["methods"])
    included_sizes=[size for size,rows in completed.items() if len(rows)==expected_per_size]
    included=[row for size in included_sizes for row in completed[size]]
    cost_keys=sorted({key for row in included for key in row.get("cost",{})})
    cost={key:sum(row["cost"][key] for row in included) if all(_finite(row.get("cost",{}).get(key)) for row in included) else None for key in cost_keys}
    for stage in ("sources","extraction","training","baselines","backend_validation","sensitivity","tool_cost_audit"):
        index[stage]=_stage(index.get(stage),root)
        references={key:index[stage].pop(key) for key in ("summary","summary_path","manifest","manifest_path")
                    if isinstance(index[stage].get(key),(dict,str,Path))}
        if references:index[stage]["snapshot_origin_stage_references"]=references
    history=root/"architecture-training/history.json"
    if history.is_file():index["training"]["history"]=str(history)
    extraction=index["extraction"]
    if extraction.get("records_path"):extraction["records_path"]=str(_path(extraction["records_path"],root))
    for graph in extraction.get("graphs",[]):
        if graph.get("path"):graph["path"]=str(_path(graph["path"],root))
    checkpoint=specification.get("checkpoint") or {}
    if checkpoint.get("sha256") and index["training"].get("checkpoint_sha256") and checkpoint["sha256"]!=index["training"]["checkpoint_sha256"]:
        raise ValueError("Training summary and frozen campaign checkpoint differ")
    index["benchmark"]={"status":"partial","campaign":specification,"runs":included,"total_cost":cost,
        "total_raw_proposals":sum(row.get("counts",{}).get("raw_proposals",0) for row in included),
        "total_evaluation_requests":sum(row.get("counts",{}).get("evaluation_requests",0) for row in included),
        "scope":"Interim report snapshot of complete workload cohorts only; not a canonical campaign summary."}
    diagnostics=_stage(index.get("diagnostics"),root)
    inspection_path=root/"architecture-inspection"/campaign_name/"summary.json"
    if inspection_path.is_file():
        payload=inspection_path.read_bytes();diagnostics["inspection"]=json.loads(payload)
        hashes[str(inspection_path)]=hashlib.sha256(payload).hexdigest()
    for field,name in (("timing_failure_analysis","timing-failure-analysis.json"),
                       ("n8_synthesis_timeout_analysis","n8-synthesis-timeout-analysis.json"),
                       ("edge_reconstruction_posthoc","edge-reconstruction-posthoc.json")):
        path=root/"audit"/name
        if path.is_file():diagnostics[field]=str(path)
    for field,prefix in (("n8_synthesis_aggregates","n8-synthesis-aggregate-"),("n8_temporary_liveness","n8-temporary-liveness-")):
        diagnostics[field]=[str(path) for path in sorted((root/"audit").glob(prefix+"*.json"))]
    diagnostics["edge_reconstruction_artifacts"]=[str(root/"audit"/name) for name in
        ("edge-reconstruction-posthoc.md","edge-reconstruction-posthoc-observations.csv","edge-reconstruction-posthoc-scores.npz","edge_reconstruction_audit.py") if (root/"audit"/name).is_file()]
    index["diagnostics"]=diagnostics
    index["status"]="interim"
    index["interim_snapshot"]={"snapshot_utc":started.isoformat(),"source_run_directory":str(root),
        "campaign_name":campaign_name,"included_matrix_sizes":included_sizes,
        "planned_matrix_sizes":specification["matrix_sizes"],"included_completed_runs":len(included),
        "completed_run_summaries_observed":sum(len(rows) for rows in completed.values()),
        "completed_runs_excluded_with_incomplete_workload":sum(len(rows) for size,rows in completed.items() if size not in included_sizes),
        "planned_runs":len(specification["matrix_sizes"])*expected_per_size,
        "not_fully_completed_matrix_sizes":[size for size in specification["matrix_sizes"] if size not in included_sizes],
        "unfinished_run_slots_at_snapshot":not_completed,"invalid_or_unreadable_completed_summaries":invalid,
        "source_artifact_sha256":hashes,"new_eda_calls":0,"new_training_updates":0,
        "scope":"Only complete workload cohorts enter comparison tables. The active campaign is unchanged; unfinished workloads have no inferred outcomes. Supplementary inspection/audit files retain their own snapshot populations."}
    destination=Path(output_dir).resolve() if output_dir else root/"interim-reports"/started.strftime("%Y%m%dT%H%M%S%fZ")
    if destination==root or destination.is_relative_to(campaign):raise ValueError("Interim outputs must not replace campaign state")
    if destination.exists() and any(destination.iterdir()):raise FileExistsError(destination)
    destination.mkdir(parents=True,exist_ok=True)
    for row in included:
        config=row["config"];source=Path(row["generated_observations"]);payload=source.read_bytes()
        if hashlib.sha256(payload).hexdigest()!=hashes[str(source)]:raise RuntimeError("A completed observation ledger changed during the snapshot")
        target=destination/"observations"/f"N{config['workload']['size']}"/f"seed{config['seed']}"/(config["method"]+".jsonl")
        target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(payload)
        row["generated_observations"]=str(target)
        # Individual proposal records are useful direct evidence alongside the copied ledger.
        records=_records(str(target),destination)
        for record in records:
            proposal=record.get("proposal_index")
            if isinstance(proposal,int):_write_json(target.parent/(config["method"]+f"-proposal-{proposal}.json"),record)
    _freeze_interim_evidence(index,root,destination,hashes)
    _write_json(destination/"architecture_index.json",index)
    return build_architecture_report(destination)


def build_architecture_report(run_dir):
    root=Path(run_dir).resolve();index_path=root/"architecture_index.json"
    if not index_path.is_file():raise FileNotFoundError(index_path)
    index=_read(index_path);stages={name:_stage(index.get(name),root) for name in ("sources","extraction","training","benchmark")}
    sources,extraction,training,benchmark=(stages[name] for name in stages)
    runs=[_stage(value,root) for value in benchmark.get("runs",[])]
    source_rows=source_table_rows(sources);load_error=None
    try:observed=_source_records(extraction,root)
    except (ValueError,OSError,TypeError) as error:observed=[];load_error=str(error)
    corpus_audit=_corpus_audit(extraction,observed,root,load_error)
    learning=training_rows(training)
    learned_evidence=learning_assessment(training)
    candidates,saved=candidate_rows(runs,root);per_run,aggregates,pairs=paired_statistics(runs,candidates,benchmark.get("campaign",{}).get("methods"))
    identity_counts=candidate_identity_counts(candidates)
    implementation_outcomes=implementation_outcome_rows(candidates)
    baselines,baseline_records=_baselines(index.get("baselines",{}),root)
    backend=_stage(index.get("backend_validation"),root)
    if isinstance(index.get("backend_validation"),list):backend={"records":index["backend_validation"]}
    diagnostics=_stage(index.get("diagnostics"),root)
    inspection_snapshot=_stage(diagnostics.get("inspection"),root)
    inspection=_cohort_inspection(inspection_snapshot,index.get("interim_snapshot",{}).get("included_matrix_sizes"))
    inspected,inspection_details=inspection_rows(inspection,root,source_audited=corpus_audit["passed"] is True)
    structural_examples,structural_details=inspection_rows({"winners":inspection.get("structural_examples",[])},root,source_audited=corpus_audit["passed"] is True)
    structural_census=inspection.get("structural_analysis",{}) if corpus_audit["passed"] else {}
    method_census=inspection.get("method_structural_analysis",{}) if corpus_audit["passed"] else {}
    primary_milestone=primary_engineering_milestone(inspection,saved,root,corpus_audit=corpus_audit)
    campaign=benchmark.get("campaign",{})
    dimensions=[campaign.get(key) for key in ("matrix_sizes","seeds","methods")]
    planned_runs=math.prod(len(value) for value in dimensions) if all(isinstance(value,list) and value for value in dimensions) else None
    proposal_cap=campaign.get("proposal_budget_per_method_seed_size")
    campaign_plan={"planned_method_seed_workload_runs":planned_runs,"raw_cap_per_run":proposal_cap,
        "planned_raw_proposal_cap":planned_runs*proposal_cap if planned_runs is not None and isinstance(proposal_cap,int) else None,
        "saved_runs":len(runs),"loaded_raw_records":len(candidates),"search_seeds":campaign.get("seeds",[]),
        "training_initialization_seed":training.get("seed_map",{}).get("initialization"),
        "trained_checkpoint_sha256":training.get("checkpoint_sha256"),
        "scope":"One reported trained checkpoint; search seeds vary proposal/exploration randomness, not independent model-training runs."}
    sensitivity=_stage(index.get("sensitivity"),root);sensitivity_data=sensitivity_rows(sensitivity)
    tool_costs=_stage(index.get("tool_cost_audit"),root)
    timing_failure_audit=_stage(diagnostics.get("timing_failure_analysis",root/"audit/timing-failure-analysis.json"),root)
    timeout_audit=_stage(diagnostics.get("n8_synthesis_timeout_analysis",root/"audit/n8-synthesis-timeout-analysis.json"),root)
    aggregate_audits=[_stage(path,root) for path in diagnostics.get("n8_synthesis_aggregates",sorted((root/"audit").glob("n8-synthesis-aggregate-*.json")))]
    liveness_audits=[_stage(path,root) for path in diagnostics.get("n8_temporary_liveness",sorted((root/"audit").glob("n8-temporary-liveness-*.json")))]
    edge_audit=_stage(diagnostics.get("edge_reconstruction_posthoc",root/"audit/edge-reconstruction-posthoc.json"),root)
    edge_issues=[];edge_rows=[]
    if edge_audit:
        identities=edge_audit.get("identities",{})
        if identities.get("trained_checkpoint",{}).get("sha256")!=training.get("checkpoint_sha256"):
            edge_issues.append("Checkpoint identity does not match the reported training stage")
        if identities.get("corpus_jsonl",{}).get("sha256")!=corpus_audit.get("observed_sha256"):
            edge_issues.append("Corpus identity does not match the reported corpus")
        if not edge_issues:
            for split,values in edge_audit.get("split_family_macro",{}).items():
                for method,metrics in values.get("metrics",{}).items():
                    edge_rows.append({"split":split,"method":method,"independent_families":values.get("independent_families"),**metrics})
    edge_observations=[row for row in edge_audit.get("observations",[]) if row.get("split")=="test"] if edge_rows else []
    edge_ap_gains=0
    for row in edge_observations:
        scores=row.get("metrics",{});ap=[scores.get(method,{}).get("average_precision") for method in ("trained","initial","train_type_pair_frequency")]
        edge_ap_gains+=bool(all(_finite(value) for value in ap) and ap[0]>max(ap[1:]))
    missing=[name for name,value in stages.items() if not value]
    incomplete=[name for name,value in stages.items() if value.get("status") in {"partial","failed","error","running"}]
    missing_ledgers=[number for number,run in enumerate(runs) if run.get("counts",{}).get("raw_proposals",0)>0
                     and per_run[number]["observations_loaded"]!=run["counts"]["raw_proposals"]]
    if missing_ledgers:incomplete.append("benchmark_observation_ledgers")
    if corpus_audit["passed"] is False:incomplete.append("corpus_records")
    status="partial" if missing or incomplete else index.get("status","partial")
    audit=budget_audit(runs)
    admitted={row["family"] for row in source_rows if row["training_admitted"] is True}
    excluded={row["family"] for row in source_rows if row["training_admitted"] is False}
    families=training.get("families_by_split",extraction.get("families_by_split",{}))
    if not families:
        families={"train":extraction.get("independent_training_families",[]),
                  "test":extraction.get("independent_heldout_families",[])}
    corpus={"admitted_independent_families":len(admitted),"external_reference_families":len(excluded),
            "source_family_count":len({row["family"] for row in source_rows}),"observed_records":len(observed),
            "families_by_split":families,"training_split_counts":training.get("split_counts",extraction.get("views_by_split",{})),
            "scope":"Independent family counts come from the admission manifest; source module/configuration views are correlated."}
    classifications=Counter({key:0 for key in ("invalid_proposals","duplicates","functional_passes","mapped_candidates","eligible_execution_estimates")})
    for row in candidates:
        if row["outcome"]=="invalid":classifications["invalid_proposals"]+=1
        if row["outcome"]=="duplicate":classifications["duplicates"]+=1
        if row["functional_passed"]:classifications["functional_passes"]+=1
        if row["synthesized"]:classifications["mapped_candidates"]+=1
        if row["performance_eligible"]:classifications["eligible_execution_estimates"]+=1
        if row["evaluation_requested"]:
            classifications["verification_"+str(row["verification_status"] or "not_recorded")]+=1
    meaningful=inspection.get("meaningful_active_novelty") if index.get("interim_snapshot") else diagnostics.get("meaningful_active_novelty",inspection.get("meaningful_active_novelty"))
    if meaningful and corpus_audit["passed"] is not True:
        meaningful={"status":"unknown","reason":"Current corpus record audit has not passed; saved novelty claims are not promoted."}
    summary={"report_version":REPORT_VERSION,"status":status,"experiment_index_status":index.get("status"),
             "interim_snapshot":index.get("interim_snapshot"),
             "source_index":str(index_path),"source_index_sha256":hashlib.sha256(index_path.read_bytes()).hexdigest(),
             "missing_stages":missing,"incomplete_stages":incomplete,"missing_observation_ledgers":missing_ledgers,"corpus":corpus,"corpus_record_audit":corpus_audit,"sources":source_rows,
             "training_metrics":learning,"training_summary":training,"learning_assessment":learned_evidence,"search_runs":per_run,
             "aggregate_search_results":aggregates,"paired_comparisons":pairs,"budget_audit":audit,
             "candidate_evaluations":candidates,"candidate_outcomes":dict(classifications),
             "candidate_identity_counts":identity_counts,
             "implementation_outcomes":implementation_outcomes,"campaign_plan":campaign_plan,
             "external_baselines":baselines,"meaningful_active_novelty":meaningful,
             "meaningful_active_novelty_scope":"Closed-timing winner selections only; the primary engineering milestone is separate.",
             "closed_timing_winner_novelty":meaningful,"primary_engineering_milestone":primary_milestone,
             "inspection":inspection,"inspected_winners":inspected,"sensitivity":sensitivity,"sensitivity_measurements":sensitivity_data,
             "supplementary_inspection_snapshot":inspection_snapshot if index.get("interim_snapshot") else None,
             "structural_examples":structural_examples,"structural_analysis":structural_census,
             "method_structural_analysis":method_census,
             "tool_cost_audit":tool_costs,
             "timing_failure_diagnostic_snapshot":timing_failure_audit,
             "synthesis_timeout_diagnostic_snapshot":timeout_audit,
             "synthesis_aggregate_diagnostic_snapshots":aggregate_audits,
             "temporary_liveness_diagnostic_snapshots":liveness_audits,
             "edge_reconstruction_posthoc":{"identity_issues":edge_issues,"metrics":edge_rows,"saved_audit":edge_audit},
             "backend_validation":backend,"evidence_boundaries":list(BOUNDARIES),
             "environment":index.get("environment",{}),"configuration":index.get("config",{}),
             "online_cost":benchmark.get("total_cost",{}),
             "external_baseline_cost":_stage(index.get("baselines"),root).get("cost",{}),
             "backend_validation_cost":backend.get("evaluation",{}).get("cost",{}),
             "offline_cost":{"source_elaboration_calls":sources.get("total_elaboration_tool_invocations"),
                 "source_new_tool_invocations":sources.get("new_tool_invocations"),
                 "upstream_preprocessor_calls":sources.get("upstream_generator_build",{}).get("preprocessor_invocations"),
                 "new_upstream_preprocessor_calls":sources.get("upstream_generator_build",{}).get("new_preprocessor_invocations"),
                 "training_seconds":training.get("training_total_seconds"),"gradient_updates":training.get("gradient_updates")},
             "physical_measurements":index.get("physical_measurements",[])}
    reference_records=[_stage(graph.get("path"),root) for graph in extraction.get("graphs",[]) if graph.get("path")]
    organizations=organization_rows(observed,saved,reference_records) if corpus_audit["passed"] else []
    summary["organization_descriptors"]=organizations
    trained_rows=[row for row in candidates if row["method"]=="trained"]
    complete_pairs=[pair for pair in pairs if pair["complete_comparison"] and
                    pair["trained_improvement_fraction_vs_best_conventional"] is not None]
    trained_wins=sum("trained" in pair["winning_methods"] for pair in complete_pairs)
    active_classes={tuple(row.get("computation_strategies",[])) for row in organizations
                    if row["origin"]=="generated_verified" and row.get("strategy_class_set_unseen_in_reference_graphs") is True}
    answers=[
        {"question":"Did the model learn architecture-level representations?",
         "answer":f"Recorded training: {_num(training.get('gradient_updates'))} gradient updates on {len(families.get('train',[]))} source families. "+learned_evidence["observation"]+" "+learned_evidence["interpretation"]},
        {"question":"Can the neural generator produce functioning accelerators?",
         "answer":f"Loaded trained-method records contain {sum(row['functional_passed'] for row in trained_rows)} finite functional passes out of {len(trained_rows)} raw proposal records. Correctness also depends on the shared constrained composition grammar; simulation is not a universal proof." if trained_rows else "No trained-method evaluation records are available yet."},
        {"question":"Are generated structures different from real examples?",
         "answer":f"Verified records contain {len(active_classes)} distinct strategy-class sets absent from the supplied reference-graph descriptors. This excludes count/precision-only changes, but unknown source execution prevents a complete active-novelty claim." if organizations and candidates else "No complete generated-versus-source organization comparison is available yet."},
        {"question":"Do differences affect implemented computation?",
         "answer":"Contributing activity and explicit programs distinguish operational components from idle hardware. Observed RTL transaction cycles and matched area/timing results provide separate implementation evidence; a whole-graph hash alone is insufficient."},
        {"question":"Does the compiler faithfully implement its graphs?",
         "answer":f"Saved backend gate status: {backend.get('status','unavailable')}. Per-candidate verification and retained graph/RTL/program artifacts support the checked cases. This is not proof for every possible graph."},
        {"question":"Does Monolith outperform conventional search?",
         "answer":f"Trained search wins or ties {trained_wins} of {len(complete_pairs)} complete paired comparisons including conventional search; {len(pairs)-len(complete_pairs)} pairs lack that comparison. Inspect per-seed values and area tradeoffs before claiming an advantage."},
        {"question":"Are improvements robust across workloads and constraints?",
         "answer":"Workload sizes and search seeds are listed in the campaign. One model checkpoint and one mapping/timing policy do not establish robustness across training seeds, libraries, placement or routed parasitics."},
        {"question":"What did training and engineering evaluation cost?",
         "answer":f"Recorded training time is {_num(training.get('training_total_seconds'))} seconds. Offline source processing, online evaluation requests, new tool processes and reused evidence remain separately reported; no universal amortization claim is made."},
    ]
    summary["research_answers"]=answers
    if edge_rows:
        test={row["method"]:row for row in edge_rows if row["split"]=="test"}
        if all(method in test for method in ("trained","initial","train_type_pair_frequency")):
            answers[0]["answer"]+=(f" A separate post-hoc fixed-checkpoint audit finds held-out AP {_num(test['trained'].get('average_precision'))}, "
                f"versus {_num(test['initial'].get('average_precision'))} initially and {_num(test['train_type_pair_frequency'].get('average_precision'))} for a train-only type-pair control. "
                "This is a narrow ranking signal on one family with correlated views; weaker overall ROC-AUC/calibration and the search results do not support broader generation advantage.")
    if meaningful:
        answers[2]["answer"]+=(f" Primary engineering milestone: {primary_milestone['status']}; "
                               f"distinct witnessed trained bodies: {_num(primary_milestone.get('distinct_witnessed_bodies'))}. "
                               f"The separate closed-timing winner analysis records {_num(meaningful.get('witnessed_winner_count'))} witnessed bodies. "
                               "Any support is relative to the audited training observations, not global novelty.")
    if structural_census:
        answers[2]["answer"]+=(f" Separately, {_num(structural_census.get('witnessed_distinct_candidate_bodies'))} distinct verified/mapped trained candidate bodies have witnessed active combinations; "
                               f"{_num(structural_census.get('witnessed_timing_closed_candidates'))} witnessed proposal records have closed timing. Unclosed witnesses can support the primary milestone, but establish no usable clock period or competitive execution time.")
    if method_census:
        answers[2]["answer"]+=" The all-method witness census is reported separately: combinations available through the shared grammar are not uniquely attributable to learned proposals."
    if sensitivity:
        perturbed=[row for row in sensitivity.get("rank_stability",[]) if row.get("output_load_ff")!=5.0]
        changed=sum(row.get("changed_pairwise_orderings",0) for row in perturbed)
        lost=sum(len(row.get("lost_closure",[])) for row in perturbed)
        answers[6]["answer"]+=(f" Frozen-candidate output-load checks record {changed} changed pairwise orderings and "
                               f"{lost} lost-closure cases across perturbed loads. Common-candidate ordering alone does not establish robustness.")
    if tool_costs:
        totals=tool_costs.get("totals",{})
        answers[7]["answer"]+=(f" The retained-job audit confirms {_num(totals.get('confirmed_recorded_subprocesses'))} "
                               "recorded subprocesses, with unknown and open work reported separately. Job-time sums are not CPU time or campaign duration.")
    assets=root/"architecture-report-assets";assets.mkdir(parents=True,exist_ok=True);figures=[]
    for figure in (_training_plot(training,root,assets),_curve_plot(runs,candidates,assets),
                   _curve_plot(runs,candidates,assets,evaluator_axis=True),_area_plot(candidates,baselines,assets),_sensitivity_plot(sensitivity_data,assets)):
        if figure:figures.append(figure)
    pictured=set()
    for record in sorted(observed if corpus_audit["passed"] else [],key=lambda r:len(r.get("nodes",[]))):
        family=record.get("provenance",{}).get("family")
        if family in pictured:continue
        figure=_source_plot(record,assets,len(pictured))
        if figure:figures.append(figure);pictured.add(family)
        if len(pictured)>=4:break
    selected={}
    for item in saved:
        row=item["row"]
        if row["functional_passed"] and row["synthesized"] and row["method"] in {"trained","empirical","evolutionary","random"}:
            key=row["matrix_size"],row["method"]
            def rank(value):
                return (not value["performance_eligible"],value["estimated_execution_time_ns"] if value["performance_eligible"] else math.inf,
                        value["observed_latency_cycles"] if _finite(value["observed_latency_cycles"]) else math.inf)
            if key not in selected or rank(row)<rank(selected[key]["row"]):selected[key]=item
    # Prefer a matched N=4 comparison; never substitute an unevaluated graph.
    figure_size=4 if any(key[0]==4 for key in selected) else min((key[0] for key in selected),default=None)
    figure_sizes=[figure_size] if figure_size is not None else []
    # Retain a timing-closed trained illustration when the larger-size example is unclosed.
    closed_sizes=sorted({size for (size,method),item in selected.items() if method=="trained" and item["row"]["performance_eligible"]})
    if closed_sizes and closed_sizes[0] not in figure_sizes:figure_sizes.append(closed_sizes[0])
    for selected_size in figure_sizes:
        choices=[item for (size,_),item in selected.items() if size==selected_size]
        choices.sort(key=lambda item:(item["row"]["method"]!="trained",rank(item["row"])))
        for item in choices[:2]:
            name=f"N{item['row']['matrix_size']}_{item['row']['method']}_seed{item['row']['search_seed']}_p{item['row']['proposal_index']}"
            for figure in (_active_plot(item["record"],assets,name),_schedule_plot(item["record"],assets,name)):
                if figure:figures.append(figure)
    witness_figure,witness_evidence=_temporal_witness([*structural_details,*inspection_details],root,assets) if corpus_audit["passed"] else (None,{})
    if witness_figure:figures.append(witness_figure)
    summary["focused_temporal_witness"]=witness_evidence
    sections=[];markdown=["# Monolith v0.3 "+("interim " if index.get("interim_snapshot") else "")+"architecture experiment","",f"Status: **{status}**.",""]
    def section(title, paragraphs=(), headers=None, rows=None, details=None):
        sections.append("<section><h2>"+html.escape(title)+"</h2>")
        markdown.extend(["## "+title,""])
        for paragraph in paragraphs:
            sections.append("<p>"+html.escape(str(paragraph))+"</p>");markdown.extend([str(paragraph),""])
        if headers:
            sections.append(_table(headers,rows or []));markdown.extend(_markdown_table(headers,rows or []))
        for title_,value in details or []:sections.append(_details(title_,value))
        sections.append("</section>")
    if index.get("interim_snapshot"):
        interim=index["interim_snapshot"]
        section("Interim snapshot — unfinished campaign",[
            f"Snapshot: {interim['snapshot_utc']}. Included completed workload sizes: {interim['included_matrix_sizes']}; planned sizes: {interim['planned_matrix_sizes']}.",
            f"This report includes {interim['included_completed_runs']} of {interim['planned_runs']} planned method/seed/workload runs. Workloads still incomplete: {interim['not_fully_completed_matrix_sizes']}.",
            interim["scope"]],details=[("Snapshot provenance and included input hashes",interim)])
    observation=(f"{len(admitted)} admitted source families, {len(excluded)} external reference families and {len(observed)} correlated observed architecture records. "
                 f"The saved campaign reports {_num(benchmark.get('total_raw_proposals'))} raw proposals; loaded records contain {classifications['functional_passes']} finite functional passes and {classifications['eligible_execution_estimates']} eligible execution estimates.")
    section("What was established",[observation,
        answers[5]["answer"],
        "The original held-out hard-decision controls and the separate post-hoc edge-ranking diagnostic must be read together: a narrow ranking signal does not establish autonomous generation or search advantage." if edge_rows else learned_evidence["observation"],
        "Functioning generated hardware, meaningful active architectural novelty and practical search advantage are assessed separately below. No topology hash or posterior reconstruction metric establishes all three.",
        "Meaningful active novelty against authentic source executions remains unestablished unless an explicit analysis is recorded; within-search uniqueness is reported only as diversity."])
    section("Primary engineering milestone and stronger performance gate",[
        "Primary milestone: "+primary_milestone["status"]+".",
        f"Loaded trained proposals contain {primary_milestone['verified_mapped_trained_records']} functionally verified, mapped and resource-admissible records. The audited active-combination evidence covers {_num(primary_milestone['witnessed_records'])} records / {_num(primary_milestone['distinct_witnessed_bodies'])} distinct bodies; {_num(primary_milestone['witnessed_timing_closed_records'])} witnessed records have closed timing.",
        primary_milestone["scope"],
        "A failed electrical or clock check does not erase an independently checked functional/mapped architectural witness. It does prevent an execution-time or throughput claim. Shared-grammar controls can produce the same combination, so this bounded engineering milestone does not establish learned search advantage."],
        ["N","Seed","Proposal","Body ID","Mapped area (lib units)","Cells","FF cells","Observed cycles","Timing status","Eligible execution ns"],
        _tables(primary_milestone["representatives"],["matrix_size","search_seed","proposal_index","body_digest","cell_area_library_units","cell_count","flip_flop_cell_count","observed_latency_cycles","timing_status","estimated_execution_time_ns"]),
        [("Primary milestone identities, source binding and evidence coverage",primary_milestone),("Separate closed-timing winner novelty",meaningful)])
    section("Authentic corpus and split",[corpus["scope"],f"Recorded family split: {json.dumps(families,sort_keys=True)}. No source-family independence is inferred from additional module views."],
        ["Family","Parent","Admitted for training","Pinned commit","License","Admission reason"],
        _tables(source_rows,["family","parent_design","training_admitted","commit","license","admission_reason"]),
        [("Source preparation, failures and provenance",sources),("Extraction and leakage audit",extraction),("Corpus record integrity",corpus_audit)])
    section("Neural architecture learning",[
        "Model: a hierarchical graph VAE with component-level and hierarchy-level message passing, global/local latent variables, and decoder heads for component types, memberships, transfers, attributes and counts. The shared constrained composer constructs executable schedules.",
        f"Parameters: {_num(training.get('parameter_count'))}; epochs: {_num(training.get('epochs'))}; gradient updates: {_num(training.get('gradient_updates'))}; training time: {_num(training.get('training_total_seconds'))} seconds; device: {training.get('device','unavailable')}.",
        f"Recorded process-lifetime peak RSS: {_num(training['process_lifetime_peak_rss_bytes']/2**20) if _finite(training.get('process_lifetime_peak_rss_bytes')) else '—'} MiB. This is not a dedicated training-peak or complete MPS-allocation measurement.",
        "These controls measure deterministic full posterior graph reconstruction. They are not masked-route recovery, prior-generation success, functional verification or performance improvement.",
        learned_evidence["observation"],learned_evidence["interpretation"],
        f"Trustworthy supervised measurement targets: {training.get('supervised_measurement_targets',[])}. Unobserved neural conditioning dimensions: {training.get('unobserved_condition_dimensions',[])}."],
        ["Scope","Group","Control","Records","Nodes","Unknown nodes","Node accuracy","Frequency accuracy","Parent accuracy","Edge balanced accuracy"],
        _tables(learning,["scope","group","control","observations","nodes","unknown_nodes","node_accuracy","frequency_node_accuracy","parent_accuracy","edge_balanced_accuracy"]),
        [("Training, normalization, provenance and restrictions",training)])
    if edge_audit:
        section("Post-hoc edge-ranking diagnostic",[
            "Frozen-checkpoint diagnostic dated "+str(edge_audit.get("created_utc","unavailable"))+". It does not replace the original training metrics or tune thresholds.",
            f"Metrics first average observations within each source family, then weight families equally. The identity-validated held-out population has {len({row.get('family') for row in edge_observations})} independent families and {len(edge_observations)} correlated views.",
            f"Trained average precision exceeds initialization and the train-only type-pair control on {edge_ap_gains} of {len(edge_observations)} held-out views. AP, overall ROC-AUC and raw probability error must be read together. Any AP advantage is a narrow top-of-ranking signal; balanced accuracy of 0.5 alone cannot establish absence of all learned structure.",
            "Optional prior adjustment uses training prevalence only and changes no ranking. It is an analytical correction, not learned calibration. No architecture generation, functional or search advantage follows from posterior edge ranking.",
            "Identity checks: "+("passed" if not edge_issues else "; ".join(edge_issues))],
            ["Split","Control","Independent families","AP ↑","ROC-AUC ↑","Log loss ↓","Brier ↓","Fixed-threshold balanced accuracy"],
            _tables(edge_rows,["split","method","independent_families","average_precision","roc_auc","log_loss","brier","balanced_accuracy_at_zero"]),
            [("Methodology, frozen identities and independent metric cross-checks",{key:edge_audit.get(key) for key in ("identities","methodology","limitations","independent_metric_crosschecks","elapsed_seconds","environment")})])
    backend_row=evaluation_row(backend.get("evaluation",{})) if backend.get("evaluation") else None
    section("Compiler and independent backend checks",[
        "The compiler lowers declared arithmetic units, storage banks, typed links and the cycle program into corresponding RTL structure. Synthesis may subsequently simplify that structure. Unsupported graphs are rejected. Backend positive/negative controls and their exact scopes are retained below.",
        "Independent simulation measures accepted-input to first-valid latency and consecutive-transaction intervals. A deliberately incorrect datapath must fail expected-output checks; compilation failure alone is not that negative control."],
        headers=["Gate","Functional","Area (library units)","Observed cycles","Period ns","Execution ns","Timing"] if backend_row else None,
        rows=[[backend.get("status"),backend_row["functional_passed"],backend_row["cell_area_library_units"],backend_row["observed_latency_cycles"],backend_row["operating_period_ns"],backend_row["estimated_execution_time_ns"],backend_row["timing_status"]]] if backend_row else None,
        details=[("Backend validation records",{**backend,"validation_records":backend.get("records",[])})])
    run_fields=["matrix_size","search_seed","method","raw_cap","evaluation_cap","raw_proposals","valid_proposals","duplicate_proposals","evaluation_requests","verified_candidates","synthesized_candidates","timing_closed_candidates","eligible_candidates","best_execution_ns"]
    section("Per-seed search outcomes",[
        f"Frozen plan: {_num(planned_runs)} method/seed/workload runs, each capped at {_num(proposal_cap)} raw proposals; total planned raw cap {_num(campaign_plan['planned_raw_proposal_cap'])}. Loaded raw records: {len(candidates)}.",
        f"One reported trained checkpoint uses initialization seed {_num(campaign_plan['training_initialization_seed'])}. Search seeds are {campaign_plan['search_seeds']}; these are not independently trained models.",
        "Raw proposals and expensive evaluation slots have separate caps. Invalid, duplicate and budget-screened records remain visible; diagnostic categories can overlap.",
        "The empirical control conditions shared composition on connected observed source motifs; it is not literal transplantation of source RTL. Trained and untrained decoding use the same constrained execution grammar.",
        f"Paired-budget audit passed: {audit['passed']}. Search seeds sharing one trained checkpoint do not measure independent training-run uncertainty.",
        "Failure classifications from the saved verifier: "+json.dumps(dict(classifications),sort_keys=True)],
        ["N","Seed","Method","Raw cap","Eval cap","Raw","Valid","Duplicate","Eval requests","Functional","Mapped","Timing closed","Eligible speed","Best ns"],
        _tables(per_run,run_fields),[("Budget comparability",audit),("Campaign configuration",benchmark.get("campaign",{}))])
    pair_table=[]
    for pair in pairs:
        pair_table.append({**pair,**pair["best_execution_ns"]})
    section("Primary paired-seed comparisons",[
        "Compare methods within the same workload and seed. Missing eligible timing is missing evidence, not zero or infinity. Wins require the declared methods and matching budgets to have eligible measurements.",
        "Method means based on different eligible-seed subsets are not paired estimates. They must not replace these comparisons or establish superiority."],
        ["N","Seed","Random ns","Evolutionary ns","Empirical ns","Untrained ns","Trained ns","All methods eligible","Budgets match","Trained improvement fraction vs best conventional"],
        _tables(pair_table,["matrix_size","search_seed","random","evolutionary","empirical","untrained","trained","complete_comparison","paired_budget_audit_passed","trained_improvement_fraction_vs_best_conventional"]))
    section("Search comparison",[
        "Statistics summarize eligible seed results only; the eligible/total count makes missing outcomes visible. Standard deviation is descriptive, not a confidence or significance claim. Wins require all methods in the paired comparison to have an eligible execution measurement.",
        "Common unit/storage/cycle limits do not imply an equal mapped-area cap. Area/execution tradeoffs must be inspected explicitly."],
        ["N","Method","Seeds","Eligible seeds","Mean best ns","Median ns","Std ns","Best ns","Worst ns"],
        _tables(aggregates,["matrix_size","method","search_seeds","eligible_seeds","mean_best_execution_ns","median_best_execution_ns","std_best_execution_ns","best_execution_ns","worst_execution_ns"]),
        [("Paired seed comparisons",pairs)])
    section("Evaluation records and distinct designs",[
        identity_counts["scope"],
        "Cached repeated designs remain separate evaluation-request records but do not become additional distinct designs. Evolutionary search can fall back to the same random proposals when no eligible parents exist; shared bodies across methods are counted once in global totals."],
        ["N","Evaluation records","Distinct evaluated bodies","Distinct hardware cache IDs","Mapped records","Distinct mapped bodies","Eligible records","Distinct eligible bodies","Bodies shared across methods"],
        _tables(identity_counts["by_matrix_size"],["matrix_size","evaluation_records","distinct_evaluated_bodies","distinct_evaluated_hardware_cache_ids","mapped_records","distinct_mapped_bodies","eligible_records","distinct_eligible_bodies","bodies_evaluated_by_multiple_methods"]),
        [("Exact identity totals and per-method populations",identity_counts)])
    section("Functional, synthesis and timing outcomes",[
        "These counts come from the loaded campaign records, separately from the dated diagnostic snapshots below. A passing functional simulation followed by synthesis timeout remains a functional pass with no completed mapping.",
        "Timeout duration is tool execution time, not accelerator runtime. Failed or unfinished mapping supplies no final mapped cell/area score, period, execution estimate or throughput. Distinct timeout-body counts are within each method/workload and must not be summed across methods."],
        ["N","Method","Evaluation records","Functional passes","Mapped","Synthesis timeouts","Distinct timeout bodies","Saved synthesis statuses","Saved timing statuses","Eligible execution records"],
        _tables(implementation_outcomes,["matrix_size","method","evaluation_records","functional_passes","mapped_records","synthesis_timeout_records","distinct_timeout_bodies","synthesis_status_counts","timing_status_counts","eligible_execution_records"]))
    section("Original-source reference implementations",[
        "External references are adapted original source engines evaluated through the same backend. Adapter storage, interface handling and transaction cycles are included. Their inclusion as references does not change pretraining admission.",
        "Completed reference measurements outside the primary search cohort are supplementary; they do not complete any missing generated-search workload.",
        "A failed hold, setup, clock or electrical check leaves execution time missing, even when simulation and synthesis pass."],
        ["Reference","N","Functional","Mapped","Resource pass","Timing","Area (library units)","Observed cycles","Period ns","Execution ns","II cycles","Matrices/s","Area × II × period (lib-area·ns)"],
        _tables(baselines,["method","matrix_size","functional_passed","synthesized","mapped_resource_budget_passed","timing_status","cell_area_library_units","observed_latency_cycles","operating_period_ns","estimated_execution_time_ns","observed_initiation_interval_cycles","estimated_matrices_per_second","area_times_initiation_ns"]),
        [("Original sources, adapters and evaluation provenance",baseline_records)])
    diversity=[{"N":r.get("config",{}).get("workload",{}).get("size"),"seed":r.get("config",{}).get("seed"),"method":r.get("config",{}).get("method"),
                "whole":r.get("unique_verified_whole_graphs"),"active":r.get("unique_verified_active_graphs")} for r in runs]
    section("Active organization and novelty",[
        "Declared IR, instantiated RTL, connected, used and result-contributing components are separate. Only contributing units and transfers appear in the active diagrams. Synthesis can simplify constant arithmetic or merge logic; mapped cell/FF/area measurements are separate, and per-unit post-map provenance is not reconstructed.",
        "The following counts are verified/mapped graph diversity within each search. They can change with capacity, width or port parameters and do not include execution schedules. They are not a count of novel architectures relative to the authentic corpus.",
        "Source observed graphs do not invent dynamic programs; unknown source execution prevents a direct active-isomorphism novelty claim. Program diagrams below show declared execution choices and are not physical placement or measured transaction traces."],
        ["N","Seed","Method","Whole graphs within run","Active graphs within run"],_tables(diversity,["N","seed","method","whole","active"]),
        [("Explicit meaningful-novelty analysis, if supplied",meaningful),("Other recorded diagnostics",_stage(index.get("diagnostics"),root))])
    organization_table=[]
    seen_organizations=set()
    for row in organizations:
        values=[row["origin"],row.get("family") or row.get("method"),row.get("matrix_size"),
                row.get("evidence_scope"),", ".join(row.get("computation_strategies",[])),row.get("operand_storage"),
                row.get("mixed_mac_and_reduction"),row.get("temporal_unit_reuse_across_outputs"),", ".join(row.get("reduction_shapes",[])),
                row.get("strategy_class_set_unseen_in_training"),row.get("strategy_class_set_unseen_in_reference_graphs")]
        key=json.dumps(values,sort_keys=True)
        if key not in seen_organizations:
            seen_organizations.add(key);organization_table.append(["—" if value is None else value for value in values])
    section("Computational organization descriptors",[
        "These coarse signatures deliberately exclude precision, matrix dimension and count-only scaling. They expose mixed MAC/reduction composition, storage organization and active reuse when an executable program supports those claims.",
        "Authentic observations have static-motif scope; generated programs have active-execution scope. Unknown source schedules and activity remain unknown. Signature differences alone are not a count of new computing principles or proven novelty against all source behavior.",
        "Source-unseen strategy sets compare only classified computational strategies, ignoring counts, widths and matrix dimensions. The fixed reference also includes supplied external source graphs. Absence from this selected corpus does not imply absence from complete upstream designs or known hardware."],
        ["Origin","Family / method","N","Evidence scope","Computation strategies","Operand storage","Mixed MAC/reduction","Reuse across outputs","Reduction shape","Strategy set unseen in train","Unseen in reference graphs"],organization_table)
    section("Timing-closed trained selections",[
        "Selections show the fastest eligible trained design and, separately, the fastest eligible unseen-strategy design where available. The same candidate may occupy both selection rows; witnessed candidate bodies are deduplicated in the novelty summary.",
        "Nearest-source distance is a normalized structural-histogram surrogate, not exact graph-edit or functional distance. Detailed inspections retain full attributed graphs, contributing projections, source comparisons, conventional candidates and bank/unit/schedule facts.",
        "Supported active differences require an explicit contributing multi-cycle MAC-chunk to separate partial-sum reduction witness. The conclusion is limited to the audited training observations; source dynamic activity and complete source execution remain unknown."],
        ["N","Selection","Seed","Proposal","Execution ns","Area (lib units)","Observed cycles","Program cycles","Dependency depth","Nearest source","Distance surrogate","Conventional","Improvement fraction","Difference status"],
        _tables(inspected,["matrix_size","selection","search_seed","proposal_index","execution_ns","area_library_units","observed_cycles","scheduled_cycles","dependency_depth","nearest_source_family","nearest_source_distance_surrogate","conventional_method","improvement_fraction_vs_conventional","meaningful_difference_status"]),
        [("Inspection summary and unavailable selections",inspection),("Detailed selected-program analysis",inspection_details)])
    throughput_selected=[]
    for size in sorted({row["matrix_size"] for row in candidates if row["performance_eligible"]}):
        for method in METHODS:
            eligible=[row for row in candidates if row["matrix_size"]==size and row["method"]==method and row["performance_eligible"]]
            if eligible:throughput_selected.append(min(eligible,key=lambda row:row["estimated_execution_time_ns"]))
    section("Latency and sustained transaction throughput",[
        "This table inspects each method's fastest eligible saved candidate per workload across search seeds; it is a descriptive selection, not a new paired test.",
        "Initiation interval (II) is the independently observed steady-state output-accept interval. Estimated matrices/s = 10^9 / (II × closed period in ns). It is not assumed to equal inverse latency.",
        "Area × II × period has library-area·ns units per matrix and is the inverse of throughput per area up to unit scaling. Compare only the same workload size and implementation assumptions. It is not energy, power or silicon throughput."],
        ["N","Method","Seed","Proposal","Latency cycles","II cycles","Period ns","Execution ns","Matrices/s","Area (lib units)","Area × II × period (lib-area·ns)"],
        _tables(throughput_selected,["matrix_size","method","search_seed","proposal_index","observed_latency_cycles","observed_initiation_interval_cycles","operating_period_ns","estimated_execution_time_ns","estimated_matrices_per_second","cell_area_library_units","area_times_initiation_ns"]))
    section("Structural evidence without timing closure",[
        "These examples are independently functionally checked, mapped and resource-admissible. Their observed cycles and mapped area remain useful facts, but they do not receive execution-time scores or speed-winner labels.",
        "Witnesses count active MAC-chunk/reduction combinations relative to the audited source observations. Eligibility for timing comparisons means the implementation gates passed; it does not by itself mean competitive performance against a baseline."],
        ["N","Seed","Proposal","Timing status","Area (lib units)","Observed cycles","Program cycles","Dependency depth","Nearest source","Witnessed outputs","Difference status"],
        _tables(structural_examples,["matrix_size","search_seed","proposal_index","timing_status","area_library_units","observed_cycles","scheduled_cycles","dependency_depth","nearest_source_family","witnessed_output_count","meaningful_difference_status"]),
        [("All verified/mapped trained structural candidates",structural_census),("Structural examples and electrical-check evidence",structural_details)])
    if structural_census:
        section("Structural witness counts by workload",headers=["N","Verified/mapped","Timing closed","Timing unclosed or unknown","Witnessed records","Witnessed closed","Witnessed unclosed","Distinct witnessed bodies"],
            rows=_tables(structural_census.get("by_matrix_size",[]),["matrix_size","verified_mapped_trained_candidates","timing_closed_candidates","timing_unclosed_or_unknown_candidates","witnessed_candidates","witnessed_timing_closed_candidates","witnessed_timing_unclosed_or_unknown_candidates","witnessed_distinct_candidate_bodies"]))
    if method_census:
        method_rows=[{"method":row.get("method"),**size} for row in method_census.get("methods",[]) for size in row.get("by_matrix_size",[])
                     if size.get("matrix_size") in {item["matrix_size"] for item in per_run}]
        section("Active-combination witnesses across controls",[
            "All methods share the constrained composition grammar. The same active MAC-chunk/reduction witness can occur in random, empirical, evolutionary and untrained proposals; its presence alone cannot be attributed to neural learning.",
            "These are per-method record and exact-body counts. Counts must not be summed into global distinct-discovery totals. Only workloads included in the comparison cohort appear here; the saved supplementary inspection retains its own snapshot scope."],
            ["N","Method","Verified/mapped records","Distinct bodies","Mixed-program records","Source-audited witnesses","Distinct witnessed bodies","Witnessed with closed timing"],
            _tables(method_rows,["matrix_size","method","verified_mapped_candidates","distinct_candidate_bodies","mixed_program_witness_candidates","witnessed_candidates","witnessed_distinct_candidate_bodies","witnessed_timing_closed_candidates"]),
            [("All-method supplementary structural census",method_census)])
    if witness_evidence:
        section("One temporal MAC-to-reduction witness",[
            witness_evidence["scope"],
            "Rows retain zero-based operation indices, actual cycles, declared RTL unit reuse and bank addresses. The diagram below follows stored-value dependencies for this one inspected output; it does not depict all program operations as parallel or allocate a unit per box."],
            ["Operation","Cycle","Declared RTL unit","Kind","A","B","Accumulator input","Destination","Predecessor operations","Full-program operations on unit"],
            _tables(witness_evidence["operations"],["operation_index","cycle","unit","op","a","b","c","destination","dependency_operations","full_program_operations_on_unit"]),
            [("Candidate identity and exact inspection witness",{key:witness_evidence[key] for key in ("candidate","witness")})])
    if inspected or structural_examples:
        links=[]
        for row in [*inspected,*structural_examples]:
            for label,value in row.get("artifacts",{}).items():
                if not value:continue
                path=_path(value,root)
                target="./"+str(path.relative_to(root)) if path.is_relative_to(root) else str(path)
                text=f"N{row['matrix_size']} {row['selection']}: {label.replace('_',' ')}"
                links.append("<li><a href='"+html.escape(target,quote=True)+"'>"+html.escape(text)+"</a></li>")
                markdown.extend([f"- [{text}]({target})",""])
        sections.append("<section><h2>Inspected graph artifacts</h2><ul>"+"".join(links)+"</ul></section>")
    section("Frozen-candidate timing sensitivity",[
        sensitivity.get("scope","No saved sensitivity experiment is available. No robustness result is inferred."),
        "Selections are frozen at the default load. Original synthesis mapping is retained; only operational output loading changes. Missing timing closure leaves a missing score. Zero pairwise changes over no comparable pairs is not evidence of stable rankings."],
        ["N","Method","Load fF","Case status","Closed","Observed cycles","Area (lib units)","Period ns","Execution ns","Rank","Ratio to default"],
        _tables(sensitivity_data,["matrix_size","method","output_load_ff","case_status","timing_closed","observed_latency_cycles","cell_area_library_units","operating_period_ns","estimated_execution_time_ns","rank","execution_ratio_to_default"]),
        [("Rank stability, missing closures and sensitivity costs",{key:sensitivity.get(key) for key in ("status","rank_stability","total_cost","cost_accounting","selection","ledger")})])
    if timing_failure_audit:
        failure_counts=timing_failure_audit.get("summary",{})
        snapshot_rows=[{"method":method,**values} for method,values in failure_counts.get("by_method",{}).items()]
        section("Dated electrical-failure diagnostic snapshot",[
            "Snapshot: "+str(timing_failure_audit.get("snapshot_utc","unavailable"))+". "+timing_failure_audit.get("scope","Partial diagnostic coverage; not campaign totals."),
            timing_failure_audit.get("snapshot_precision",""),
            *timing_failure_audit.get("interpretation",[]),
            "These frozen diagnostic counts must not be substituted for final campaign counts. An electrical rejection before period characterization establishes no execution-time ranking and does not show that the circuit is slow."],
            ["Method","Covered evaluation rows","Unique hardware within method","Timing status counts in snapshot"],
            _tables(snapshot_rows,["method","completed_evaluation_rows","unique_hardware","timing_status_counts"]),
            [("Snapshot coverage, unique-hardware counts and evidence",{key:timing_failure_audit.get(key) for key in ("coverage","summary","audit_validation","representative_net_evidence","reference_summary","methodology","library")})])
    if timeout_audit:
        result=timeout_audit.get("result",{})
        section("Single-case synthesis scalability diagnostic",[
            "Snapshot: "+str(timeout_audit.get("snapshot_utc","unavailable"))+". "+timeout_audit.get("coverage",{}).get("scope","One retained synthesis case; not campaign totals."),
            "A passing functional simulation and intermediate synthesis counts do not supply final mapped area, a clock period or implementation throughput. The timeout is engineering execution time, not accelerator runtime.",
            *timeout_audit.get("practical_limitations",[])],
            ["Functional pass","Completed test transactions","Observed cycles","Synthesis status","Timeout budget s","Recorded job seconds","Mapped"],
            _tables([result],["functional_passed","verification_completed_transactions","observed_latency_cycles_max","synthesis_status","timeout_budget_seconds","elapsed_seconds","synthesized"]),
            [("Last retained phase, intermediate-only statistics and exact evidence",{key:timeout_audit.get(key) for key in ("coverage","declared_resources","last_retained_phase","intermediate_only","artifact_completeness","evidence","audit_actions")})])
    for diagnostic in aggregate_audits:
        section("Dated N8 synthesis aggregate diagnostic",[
            "Snapshot: "+str(diagnostic.get("snapshot_utc","unavailable"))+". "+diagnostic.get("scope",{}).get("description","Scoped diagnostic; not campaign totals."),
            *diagnostic.get("interpretation",[])],
            ["Functional passes","Synthesis timeouts","Reached ABC netlist extraction","Recorded external ABC starts"],
            _tables([diagnostic.get("counts",{})],["functionally_passed","synthesis_timeouts","reached_abc_extraction","recorded_external_abc_starts"]),
            [("Exact dated coverage and retained evidence",diagnostic)])
    for diagnostic in liveness_audits:
        banks=[{"bank":name,**values} for name,values in diagnostic.get("banks",{}).items() if values.get("temporary_reuse_analysis_in_scope")]
        section("Single-program temporary-storage liveness analysis",[
            "Snapshot: "+str(diagnostic.get("snapshot_utc","unavailable"))+". This is read-only analysis of the identified saved program, not a transformed or newly evaluated circuit.",
            "Allocated temporary addresses and peak simultaneously live values differ. Reusing dead storage is an engineering opportunity; no mapped-area or timing improvement, and no benefit attributable to learning, is inferred."],
            ["Bank","Allocated words","Values written","Written values used","Peak live words","Width bits","Maximum reads/cycle","Maximum writes/cycle"],
            _tables(banks,["bank","allocated_depth","written_values","written_values_read","peak_live_words","width_bits","max_distinct_program_reads_per_cycle","max_program_writes_per_cycle"]),
            [("Candidate scope, read/write semantics and cross-checks",{key:diagnostic.get(key) for key in ("scope","semantics","cross_checks","temporary_reuse_feasibility","limitations")})])
    audited_cost_rows=[{"category":category,**values} for category,values in tool_costs.get("categories",{}).items()]
    section("Canonical retained-job cost audit",[
        "This audit counts each canonical retained execution once, including saved failures and timeouts. Cached aggregate references are not additional work. Categories describe provenance of work, not training admission.",
        "Elapsed values are summed job wall durations, including wrapper overhead and possibly overlapping jobs. They are not CPU seconds, energy, or total campaign duration. Missing durations, incomplete reservations and unrecorded work remain explicit."],
        ["Category","Tool jobs","Synthesis jobs","Failed","Timed out","Confirmed subprocesses","Open reservations","Unknown durations","Known summed job seconds"],
        _tables(audited_cost_rows,["category","tool_jobs","synthesis_jobs","failed_tool_jobs","timed_out_tool_jobs","confirmed_recorded_subprocesses","open_tool_reservations","jobs_with_unknown_elapsed_seconds","known_elapsed_wall_seconds_sum"]),
        [("Cost totals, scope and unresolved gaps",{key:tool_costs.get(key) for key in ("totals","evaluation_requests","snapshot","read_problems","definitions","unmeasured_effort","artifacts")})])
    cost_rows=[
        ["Authentic-source processing","Recorded elaboration calls",summary["offline_cost"]["source_elaboration_calls"],"process calls"],
        ["Authentic-source processing","Original upstream RTL preprocessing",summary["offline_cost"]["upstream_preprocessor_calls"],"process calls"],
        ["Neural training","Gradient updates",training.get("gradient_updates"),"updates"],
        ["Neural training","Recorded training time",training.get("training_total_seconds"),"seconds"],
        ["Online search","Raw proposals",benchmark.get("total_raw_proposals"),"proposals"],
        ["Online search","Evaluation requests",benchmark.get("total_evaluation_requests"),"requests"],
    ]
    if edge_rows:cost_rows.append(["Post-hoc edge diagnostic","Recorded CPU-inference wall duration",edge_audit.get("elapsed_seconds"),"seconds"])
    for label,cost in (("Online search",summary["online_cost"]),("Original-source references",summary["external_baseline_cost"]),("Backend gate",summary["backend_validation_cost"])):
        cost_rows.extend([[label,"New calls on recorded invocations",cost.get("new_tool_invocations"),"process calls"],
                          [label,"Recorded tool calls (may repeat cached evidence)",cost.get("recorded_tool_invocations"),"recorded calls"]])
    section("Costs and measurement boundaries",[*BOUNDARIES,
        "Recorded tool-invocation totals can repeat cached evidence across evaluation requests. New-call fields describe recorded invocations and must retain interruption/reservation caveats; they are not automatically an audit of all historical engineering work.",
        "Initial toolchain installation, discarded debugging work and unrelated test processes are not fully aggregated into these experiment-stage costs."],
        ["Stage","Metric","Recorded value","Unit"],[["—" if value is None else value for value in row] for row in cost_rows],
        [("Offline preparation and training",summary["offline_cost"]),("Reported online costs",summary["online_cost"]),("Reference and gate costs",{"references":summary["external_baseline_cost"],"backend":summary["backend_validation_cost"]}),("Environment, tools and library",summary["environment"])])
    sections.append("<section><h2>Figures from saved evidence</h2>"+"".join(_image(path,caption) for path,caption in figures)+"</section>")
    markdown.extend(["## Figures",""])
    for path,caption in figures:markdown.extend([f"![{caption}]({path.relative_to(root)})",""])
    section("Answers to the research questions",headers=["Question","Saved evidence and limits"],rows=_tables(answers,["question","answer"]))
    section("Research interpretation and limitations",[
        "The corpus is small: a few independent families and correlated views cannot establish a general foundation model. Observed source structure and executable generated schedules are different evidence classes.",
        "A learned decoder can influence shared constructive composition without proving that it learned complete source execution semantics. Random, empirical and untrained controls are therefore essential.",
        "Functional passes establish the tested transaction contract. Practical advantage additionally requires feasible mapped resources, closed timing and matched comparisons; robustness across process libraries or physical implementation is not established by one pre-layout policy.",
        "Next evidence should test whether learned choices outperform the same composition grammar on additional independently sourced, execution-characterized accelerator families, with unchanged model size and evaluation budgets."])
    if missing or incomplete:sections.insert(0,"<p class='missing'>Partial saved evidence: missing or incomplete experiment stages remain explicit. Missing measurements are not zeros.</p>")
    title="Monolith v0.3 — "+("interim " if index.get("interim_snapshot") else "")+"architecture generation evidence"
    document="<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>"+title+"</title><style>"+CSS+"</style></head><body><main><header><p class='eyebrow'>MONOLITH v0.3 · INDEPENDENT HARDWARE EVALUATION</p><h1>"+title+"</h1><p>Status: <strong>"+html.escape(str(status))+"</strong></p></header>"+"".join(sections)+"</main></body></html>"
    (root/"report.html").write_text(document);(root/"summary.md").write_text("\n".join(markdown))
    for name,rows in (("sources",source_rows),("training_metrics",learning),("edge_reconstruction_posthoc",edge_rows),("search_runs",per_run),("paired_search_comparisons",pair_table),("search_comparison",aggregates),("candidate_evaluations",candidates),("candidate_identity_counts",identity_counts["by_method_and_matrix_size"]),("implementation_outcomes",implementation_outcomes),("primary_engineering_witnesses",primary_milestone["witnesses"]),("external_baselines",baselines),("organization_descriptors",organizations),("inspected_winners",inspected),("structural_examples",structural_examples),("temporal_witness_operations",witness_evidence.get("operations",[])),("selected_throughput",throughput_selected),("sensitivity_measurements",sensitivity_data),("tool_cost_categories",audited_cost_rows)):_csv(root/(name+".csv"),rows)
    summary["artifacts"]={"html":str(root/"report.html"),"markdown":str(root/"summary.md"),"json":str(root/"summary.json"),"figures":[str(path) for path,_ in figures]}
    _write_json(root/"summary.json",summary)
    return summary
