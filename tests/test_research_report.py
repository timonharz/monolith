import json
import math
import csv
from pathlib import Path

import pytest

from monolith.research_statistics import (METHODS, aggregate_searches, bootstrap_mean_interval,
                                          describe, flatten_searches, workload_key)
from monolith.research_report import build_research_report, classify_promising_discoveries, _costs


def test_best_and_worst_respect_metric_direction():
    improvement = describe([-10, 50], higher_is_better=True)
    latency = describe([10, 50])
    assert (improvement['best'], improvement['worst']) == (50, -10)
    assert (latency['best'], latency['worst']) == (10, 50)


def test_paired_improvement_uses_each_seeds_strongest_baseline():
    rows = []
    # Baseline mean is 110; comparing means would give 13.6%, while the actual
    # paired improvements are +50% and -50%, averaging zero.
    for seed, values in [(11, (20, 40, 100, 15, 10)), (23, (300, 200, 400, 250, 300))]:
        for method, value in zip(METHODS, values):
            rows.append(dict(mode='regenerated', seed=seed, workload_key='matmul_96', method=method, best_latency=value))
    result = aggregate_searches(rows)
    model = next(r for r in result['method_statistics'] if r['method'] == 'monolith')
    assert model['mean'] == 155
    assert model['paired_improvement_percent_vs_strongest_conventional']['mean'] == 0
    assert model['sample_std'] == pytest.approx(math.sqrt(42050))
    assert model['seed_wins_including_ties'] == 1
    assert model['complete_five_method_seed_comparisons'] == 2
    assert model['paired_improvement_percent_vs_strongest_conventional']['mean_descriptive_95pct_bootstrap_interval'] == [-50, 50]
    assert model['paired_improvement_percent_vs_strongest_conventional']['best'] == 50
    contrast = next(r for r in result['paired_contrasts'] if r['reference'] == 'evolutionary')
    assert contrast['best'] == 75
    assert contrast['worst'] == -50


def test_missing_and_failed_seeds_are_not_zero_or_automatic_wins():
    rows = [dict(mode='regenerated', seed=11, workload_key='w', method='monolith', best_latency=None),
            dict(mode='regenerated', seed=23, workload_key='w', method='monolith', best_latency=10)]
    model = aggregate_searches(rows)['method_statistics'][0]
    assert model['completed_seeds'] == 2
    assert model['feasible_seeds'] == 1
    assert model['mean'] == 10
    assert model['sample_std'] is None
    assert model['seed_wins_including_ties'] == 0
    assert model['mean_descriptive_95pct_bootstrap_interval'] is None
    assert bootstrap_mean_interval([]) is None


def test_modes_do_not_pool_and_semantic_workload_key_ignores_unused_dims():
    workload = dict(kind='elementwise', size=6144, m=64, n=64, k=64, precision=32)
    assert workload_key(workload) == workload_key(workload | {'m': 512})
    index = {'runs': [{'seed': 11, 'mode': mode, 'search_summaries': [dict(workload=workload, method='monolith', best_feasible_objective=value)]}
                      for mode, value in [('regenerated', 5), ('fixed', 100), ('family_holdout', 1000)]]}
    rows = flatten_searches(index)
    assert len(rows) == 2
    assert sorted(r['mean'] for r in aggregate_searches(rows)['method_statistics']) == [5, 100]


def test_duplicate_seed_method_is_rejected():
    row = dict(mode='regenerated', seed=11, workload_key='w', method='monolith', best_latency=10)
    with pytest.raises(ValueError, match='Duplicate'):
        aggregate_searches([row, row])


def test_build_partial_report_embeds_figures_and_preserves_costs(tmp_path):
    runs = []
    workload = dict(kind='matmul', m=96, n=96, k=96, size=4096, precision=32)
    for seed in (11, 23):
        summaries = []
        for number, method in enumerate(METHODS):
            folder = tmp_path / str(seed) / method
            folder.mkdir(parents=True)
            candidate = {'evaluation': {'feasible': True, 'latency': 100 + number + seed, 'energy': 100, 'area': 50}}
            path = folder / 'candidates.jsonl'
            path.write_text(json.dumps(candidate) + '\n')
            summaries.append({'method': method, 'workload': workload, 'online_evaluator_budget': 1,
                              'best_feasible_objective': candidate['evaluation']['latency'],
                              'counts': {'evaluator_calls': 1, 'raw_proposals': 1, 'feasible_designs': 1},
                              'elapsed_seconds': 1, 'offline_cost': {'dataset_evaluator_calls': 100},
                              'artifacts': {'evaluated_candidates': str(path)}})
        runs.append({'seed': seed, 'mode': 'regenerated', 'run_dir': str(tmp_path / str(seed)),
                     'dataset_summary': {'evaluator_calls': 100, 'dataset_path': str(tmp_path / str(seed) / 'dataset.jsonl')},
                     'training_summary': {'elapsed_seconds': 5, 'device': 'cpu'}, 'search_summaries': summaries})
    (tmp_path / 'research_index.json').write_text(json.dumps({'status':'partial', 'seeds':[11,23], 'config':{'note':'<script>escape</script>'}, 'runs':runs}))
    result = build_research_report(tmp_path)
    assert result['costs']['offline_dataset_evaluator_calls'] == 200
    assert result['costs']['primary_online_evaluator_calls'] == 10
    assert result['costs']['training_seconds'] == 10
    assert result['costs']['primary_search_seconds'] == 10
    document = (tmp_path / 'report.html').read_text()
    assert 'data:image/png;base64,' in document
    assert 'src="http' not in document
    assert '<script>escape</script>' not in document
    assert '&lt;script&gt;escape&lt;/script&gt;' in document
    assert 'has not completed' in document
    assert (tmp_path / 'summary.md').exists()
    assert (tmp_path / 'paired_seed_comparisons.csv').exists()
    assert (tmp_path / 'discovery_curves.csv').exists()
    curves = list(csv.DictReader((tmp_path / 'discovery_curves.csv').open()))
    assert all(float(row['total_evaluation_cost_single_task']) == 101 for row in curves if row['method'] == 'untrained')
    assert all(float(row['total_evaluation_cost_single_task']) == 1 for row in curves if row['method'] == 'random')
    assert '95% descriptive intervals' in result['uncertainty_method']


def test_empty_report_never_invents_completed_evidence(tmp_path):
    (tmp_path / 'research_index.json').write_text(json.dumps({'status':'preparing', 'seeds':[11,23,37,41,53], 'runs':[]}))
    summary = build_research_report(tmp_path)
    assert summary['method_statistics'] == []
    assert summary['costs']['offline_dataset_evaluator_calls'] == 0
    assert 'not yet available' in summary['evidence']['learning']


def test_cost_prefers_cumulative_active_training_time_and_handles_none():
    index = {'runs': [
        {'seed': 11, 'run_dir': '/a', 'training_summary': {'training_total_seconds': 50, 'elapsed_seconds': 10}},
        {'seed': 23, 'run_dir': '/b', 'training_summary': {'training_total_seconds': None, 'elapsed_seconds': 20}},
        {'seed': 37, 'run_dir': '/c', 'training_summary': {'training_total_seconds': None, 'elapsed_seconds': None}},
    ]}
    rows = [{'counts': {'evaluator_calls': 2}, 'summary': {'search_seconds': None, 'elapsed_seconds': 3}},
            {'counts': {}, 'summary': {'search_seconds': None, 'elapsed_seconds': None}}]
    result = _costs(index, rows, None, None)
    assert result['training_seconds'] == 70
    assert result['primary_search_seconds'] == 3


def _promising_fixture():
    from monolith.graph import Architecture, Node, Edge
    from monolith.workload import Workload, ResourceBudget
    from monolith.sensitivity import _hash
    graph = Architecture([Node(10, 'io_in'), Node(20, 'scratchpad'), Node(30, 'vector'), Node(40, 'io_out')],
                         [Edge(10, 20), Edge(20, 30), Edge(30, 40)], {'source': 'original numbering'})
    workload = Workload(kind='elementwise', size=6144).to_dict()
    budget = ResourceBudget().to_dict()
    version = 'test-evaluator'
    digest = _hash({'architecture': graph.to_dict(), 'workload': workload, 'budget': budget, 'evaluator_version': version})
    case = {'mode':'regenerated', 'seed':11, 'workload':workload, 'budget':budget,
            'source_record': {'architecture':graph.to_dict(), 'budget':budget, 'evaluator_version':version},
            'evaluation': {'valid':True, 'executable':True, 'feasible':True, 'latency':8},
            'baseline': {'evaluation': {'feasible':True, 'latency':10}},
            'structural_novelty': {'new_topology':True}}
    sensitivity = {'evaluator_version': version, 'evaluations': [
        {'mode':'regenerated', 'seed':11, 'method':'monolith', 'workload':workload,
         'candidate_digest':digest, 'scenario':'compute_down_10'}],
        'comparisons':[{'mode':'regenerated', 'seed':11, 'workload':workload, 'complete_method_set':True,
                        'baseline_latency':{'monolith':8, 'random':10, 'evolutionary':12}, 'small_change_fragile':False,
                        'scenarios':[{'name':'compute_down_10', 'maximum_parameter_change':.1,
                                      'latency_by_method':{'monolith':9, 'random':11, 'evolutionary':13}}]}]}
    return {'cases':[case]}, sensitivity


def test_promising_discovery_requires_exact_candidate_and_small_scenario_match(tmp_path):
    inspection, sensitivity = _promising_fixture()
    result = classify_promising_discoveries(inspection, sensitivity, tmp_path)
    assert result['promising_under_tested_assumptions_count'] == 1
    assert result['cases'][0]['exact_sensitivity_candidate_matched']
    sensitivity['evaluations'][0]['candidate_digest'] = 'different-graph'
    result = classify_promising_discoveries(inspection, sensitivity, tmp_path)
    assert result['unresolved_count'] == 1
    assert result['cases'][0]['promising_under_tested_assumptions'] is None


def test_promising_discovery_rejects_fragility_and_noncompetitive_novel_graph(tmp_path):
    inspection, sensitivity = _promising_fixture()
    sensitivity['comparisons'][0]['scenarios'][0]['latency_by_method']['random'] = 7
    result = classify_promising_discoveries(inspection, sensitivity, tmp_path)
    assert result['cases'][0]['small_change_fragile'] is True
    assert result['promising_under_tested_assumptions_count'] == 0
    inspection, sensitivity = _promising_fixture()
    inspection['cases'][0]['baseline']['evaluation']['latency'] = 6
    result = classify_promising_discoveries(inspection, sensitivity, tmp_path)
    assert result['cases'][0]['promising_under_tested_assumptions'] is False


def test_promising_discovery_does_not_join_old_evaluator_metrics(tmp_path):
    inspection, sensitivity = _promising_fixture()
    inspection['cases'][0]['source_record']['evaluator_version'] = 'old-evaluator'
    result = classify_promising_discoveries(inspection, sensitivity, tmp_path)
    assert result['unresolved_count'] == 1


def test_fixed_dataset_primary_mode_has_evidence_instead_of_empty_regenerated_claim():
    from monolith.research_report import _evidence
    rows = [dict(mode='fixed', seed=11, workload_key='w', method=method,
                 best_latency=value, new_feasible_topologies=2)
            for method, value in zip(METHODS, (20, 30, 50, 15, 10))]
    evidence = _evidence(aggregate_searches(rows), rows, None, None, 'fixed')
    assert '1/1' in evidence['learning']
    assert '1/1' in evidence['practical_search_advantage']


def test_all_search_times_and_diagnostic_ledgers_remain_separate(tmp_path):
    def search(seconds):
        return {'counts':{'evaluator_calls':3}, 'search_seconds':seconds}
    family = {'diagnostic_evaluator_calls':7}
    index = {'status':'partial', 'runs':[
        {'seed':11, 'mode':'regenerated', 'run_dir':str(tmp_path/'seed'), 'search_summaries':[],
         'extended_search_summaries':[], 'dataset_summary':{'evaluator_calls':10},
         'training_summary':{'training_total_seconds':9}},
        {'seed':23, 'mode':'family_holdout', 'run_dir':str(tmp_path/'family'), 'search_summaries':[],
         'dataset_summary':{'evaluator_calls':20}, 'generalization':{'family':family}}
    ], 'total_cost':{'runs':[search(4)]}}
    (tmp_path/'research_index.json').write_text(json.dumps(index))
    (tmp_path/'sensitivity').mkdir()
    (tmp_path/'sensitivity'/'summary.json').write_text(json.dumps({'additional_evaluator_calls':5, 'scenario_rescores':100}))
    (tmp_path/'audit').mkdir()
    (tmp_path/'audit'/'evaluator-correction.json').write_text(json.dumps({'diagnostic_evaluator_calls':36}))
    summary=build_research_report(tmp_path)
    assert summary['costs']['family_generalization_diagnostic_calls']==7
    assert summary['costs']['sensitivity_scenario_rescores']==100
    assert summary['costs']['all_recorded_evaluator_calls']==30+3+5+7+36
    assert summary['costs']['budget_matched_conventional_search_seconds']==4
    assert summary['costs']['all_search_seconds']==4


def test_strict_promising_requires_active_novelty_and_global_candidate_sensitivity(tmp_path):
    import copy
    from monolith.sensitivity import _hash
    inspection, sensitivity = _promising_fixture()
    case = inspection['cases'][0]
    case['routed_active_novelty'] = {'routed_active_new_topology':True}
    global_record = copy.deepcopy(case['source_record'])
    global_record['architecture']['metadata']['source'] = 'global conventional candidate'
    case['global_baseline'] = {'seed':23, 'method':'random', 'record':global_record,
                               'evaluation':{'feasible':True, 'latency':9}}
    own = sensitivity['evaluations'][0]
    own.update(feasible=True, latency=9)
    result = classify_promising_discoveries(inspection, sensitivity, tmp_path)
    assert result['cases'][0]['promising_under_tested_assumptions'] is True
    assert result['cases'][0]['structurally_supported_promising'] is None
    digest = _hash({'architecture':global_record['architecture'], 'workload':case['workload'],
                    'budget':case['budget'], 'evaluator_version':sensitivity['evaluator_version']})
    sensitivity['evaluations'].append(dict(own, method='random', seed=23, candidate_digest=digest, latency=10))
    result = classify_promising_discoveries(inspection, sensitivity, tmp_path)
    assert result['structurally_supported_promising_count'] == 1
    case['routed_active_novelty']['routed_active_new_topology'] = False
    result = classify_promising_discoveries(inspection, sensitivity, tmp_path)
    assert result['promising_under_tested_assumptions_count'] == 1
    assert result['structurally_supported_promising_count'] == 0


def test_partial_sensitivity_missing_exact_scenario_does_not_establish_promise(tmp_path):
    inspection, sensitivity = _promising_fixture()
    sensitivity.update(status='partial', unknown_evaluation_reservations=[{'status':'unknown'}], evaluations=[])
    result = classify_promising_discoveries(inspection, sensitivity, tmp_path)
    assert result['unresolved_count'] == 1
    assert result['promising_under_tested_assumptions_count'] == 0


def test_report_surfaces_recorded_environment_and_scoped_memory(tmp_path):
    environment = {'platform':'macOS-arm64', 'python':'3.11', 'torch':'2.15',
                   'device_requested':'auto', 'device_selected':'mps',
                   'gpu_determinism':'Seeds recorded; bitwise MPS reproducibility is not promised.'}
    memory = {'process_lifetime_peak_rss_bytes': 2 ** 30,
              'mps_current_allocated_bytes': 2 ** 25, 'mps_current_is_peak':False,
              'rss_scope':'whole Python process lifetime', 'target_gb':[10,12], 'target_is_measurement':False}
    index = {'status':'partial', 'environment':environment, 'runs':[
        {'seed':11, 'mode':'regenerated', 'run_dir':str(tmp_path/'11'),
         'training_summary':{'device':'mps', 'memory':memory}},
        {'seed':23, 'mode':'regenerated', 'run_dir':str(tmp_path/'23'),
         'training_summary':{'memory':{'process_lifetime_peak_rss_bytes':None}}}]}
    (tmp_path/'research_index.json').write_text(json.dumps(index))
    summary = build_research_report(tmp_path)
    assert summary['environment'] == environment
    first, second = summary['memory_records']
    assert first['recorded_memory'] == memory
    assert first['process_lifetime_peak_rss_gib'] == 1
    assert first['mps_current_allocated_gib'] == 1/32
    assert second['process_lifetime_peak_rss_gib'] is None
    for filename in ('report.html', 'summary.md'):
        text = (tmp_path/filename).read_text()
        assert 'macOS-arm64' in text
        assert environment['gpu_determinism'] in text
        assert 'whole Python process lifetime peak' in text
        assert 'not peak GPU' in text
        assert 'Process lifetime peak RSS (GiB)' in text
        assert '1.000' in text


def test_matched_cost_table_uses_same_seed_and_retains_full_trajectories_only_in_json(tmp_path):
    workload = dict(kind='elementwise', size=6144, precision=32)
    def matched(method, values):
        return {'method':method, 'workload':workload, 'online_evaluator_budget':3,
                'best_feasible_objective':values[-1], 'search_seconds':2,
                'quality_curve':[{'evaluator_calls':i + 1, 'best_feasible_objective':value,
                                  'test_large_trajectory_payload':'source-preserved'}
                                 for i, value in enumerate(values)]}
    index = {'seeds':[11,23], 'runs':[
        {'seed':seed, 'mode':'regenerated', 'run_dir':str(tmp_path/str(seed)),
         'dataset_summary':{'evaluator_calls':41},
         'search_summaries':[{'method':'monolith', 'workload':workload, 'online_evaluator_budget':200,
                              'best_feasible_objective':latency}]}
        for seed, latency in ((11,10),(23,1))],
        'total_cost':{'seed':11, 'scope':'one seed only', 'runs':[
            matched('random',[20,9,8]), matched('evolutionary',[40,30,20])]}}
    (tmp_path/'research_index.json').write_text(json.dumps(index))
    summary = build_research_report(tmp_path)
    random, evolutionary = summary['costs']['matched_budget_comparisons']
    assert random['model_best_latency'] == 10
    assert random['conventional_to_model_latency_ratio'] == .8
    assert random['first_call_reaching_model_latency'] == 2
    assert evolutionary['target_observation_status'] == 'not_reached_right_censored'
    assert evolutionary['observed_through_call'] == 3
    assert summary['costs']['dataset_costs'][0]['future_200_call_tasks_for_at_most_10pct_offline_overhead'] == 3
    document = (tmp_path/'report.html').read_text()
    assert 'Not reached by 3 (right-censored)' in document
    assert 'test_large_trajectory_payload' not in document
    assert 'test_large_trajectory_payload' in (tmp_path/'summary.json').read_text()
    assert 'D / (B - 200)' in document
    assert (tmp_path/'matched_budget_comparisons.csv').exists()
