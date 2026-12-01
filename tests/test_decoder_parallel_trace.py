"""Pure observation tests; constructed rows are not experimental RTL evidence."""
import copy
from collections import Counter

import pytest

from monolith.datapath_graphs import design_a, design_b
from monolith.decoder_parallel_trace import (dense_witness, prepare_parallel_observation,
                                            summarize_parallel_trace, _testbench)


def synthetic_a(graph):
    """Hand-defined four-beat PE trace used only to test CSV attribution."""
    observation = prepare_parallel_observation(graph)
    compiled = {'top':'test_top',
        'source_to_rtl_banks':{bank['id']:f'bank_{i}' for i,bank in enumerate(graph['banks'])},
        'source_to_rtl_units':{unit['id']:f'unit_{i}' for i,unit in enumerate(graph['units'])}}
    values = dense_witness()
    sums = [0]*16
    rows = []
    unit_labels = {name:label for label,name in observation['units'].items()}
    for k in range(4):
        row = {'edge':k+1,'pc_before':k,'busy_before':1,'in_valid_before':0,'in_ready_before':0,
               'out_valid_after':0}
        products = [values['a'][4*i+k]*values['b'][4*k+j] for i in range(4) for j in range(4)]
        old = sums[:]
        sums = [a+b for a,b in zip(sums,products)]
        for output in range(16):
            p,s = unit_labels[f'product{output}'],unit_labels[f'sum{output}']
            row.update({p+'_a_before':values['a'][4*(output//4)+k],
                        p+'_b_before':values['b'][4*k+output%4],p+'_y_before':products[output],
                        s+'_a_before':old[output],s+'_b_before':products[output],s+'_y_before':sums[output]})
        # An allocated but never issued unit is deliberately nonzero in this
        # artificial input: activity must not be guessed from its wire value.
        if 'unused' in unit_labels:
            label=unit_labels['unused']
            row.update({label+'_a_before':1,label+'_b_before':99,label+'_y_before':99})
        for label,ref in observation['registers'].items():
            if ref['bank'] in ('A','B'):
                before=after=values[ref['bank'].lower()][ref['addr']]
            else:
                output=int(ref['bank'].removeprefix('acc'))
                before,after=old[output],sums[output]
            row[label+'_before']=before;row[label+'_after']=after
        row.update({f'c{i}_after':0 for i in range(16)})
        rows.append(row)
    published={key:0 for key in rows[0]}
    published.update(edge=5,pc_before=4,busy_before=1,out_valid_after=1)
    published.update({f'c{i}_after':value for i,value in enumerate(values['expected'])})
    rows.append(published)
    return observation,compiled,rows


def test_dense_witness_distinguishes_all_required_products():
    witness=dense_witness()
    products=[witness['a'][4*i+k]*witness['b'][4*k+j] for i in range(4) for j in range(4) for k in range(4)]
    assert len(products)==64 and len(set(products))==64 and 0 not in products
    assert all(-128<=value<=127 for value in witness['a']+witness['b'])
    assert witness['expected']==[379,-401,489,403,722,-786,1004,1424,1786,-1938,2372,2332,1938,-2138,2712,4060]


def test_all_outputs_slice_preserves_feedback_and_same_cycle_edges():
    graph=design_a();original=copy.deepcopy(graph)
    observation=prepare_parallel_observation(graph)
    assert graph==original
    assert Counter(event['kind'] for event in observation['events'])=={'mul':64,'add':64,'store':64}
    assert len(observation['outputs'])==16
    assert all(len(output['root']['product_events'])==4 for output in observation['outputs'])
    e=next(event for event in observation['events'] if event['id']=='unit:1:sum0')
    assert e['sources']['a']['event']=='write:0:0'
    assert e['sources']['b']['event']=='unit:1:product0'
    assert e['combines_products'] and not e['zero_seed_add']
    first=next(event for event in observation['events'] if event['id']=='unit:0:sum0')
    assert first['zero_seed_add'] and not first['combines_products']


def test_parallel_dot_slice_uses_four_products_before_one_store():
    observation=prepare_parallel_observation(design_b())
    assert Counter(event['kind'] for event in observation['events'])=={'mul':64,'add':48,'store':16}
    assert all(event['cycle']==0 for event in observation['events'])
    assert all(output['reduction_shape']=='A(A(P,P),A(P,P))' for output in observation['outputs'])


def test_observed_concurrency_and_partial_stores_are_attributed(tmp_path):
    graph=design_a();observation,compiled,rows=synthetic_a(graph)
    result=summarize_parallel_trace(graph,compiled,observation,rows,tmp_path/'synthetic.csv')
    aggregate=result['aggregate']
    assert aggregate['useful_multiply_events']==64
    assert aggregate['peak_useful_multipliers']==16
    assert aggregate['concurrent_multiply_histogram']=={16:4}
    assert aggregate['compute_cycles']==4 and aggregate['unused_multiplier_slot_cycles']==0
    assert aggregate['observed_add_events']==64
    assert aggregate['product_combining_add_events']==48 and aggregate['zero_seed_add_events']==16
    first=result['per_output_summary'][0]
    assert first['product_issue_order_k']==[0,1,2,3]
    assert [event['observed_result'] for event in first['product_events']]==[-118,219,-485,763]
    assert [event['observed_after'] for event in first['stores']]==[-118,101,-384,379]
    assert first['final_output_register']['rtl_register']=='bank_2[0]'
    assert first['partial_sum_registers']==[{'bank':'acc0','addr':0,'rtl_register':'bank_2[0]'}]
    assert first['peak_useful_multipliers_for_output']==1
    assert first['peak_global_multipliers_at_output_product_edges']==16
    assert first['product_issue_groups']==[{'edge':edge,'k':[edge-1]} for edge in range(1,5)]
    cycle=result['cycles'][0]
    assert ['product0','sum0'] in cycle['combinational_dependency_pairs']
    assert ['product0','sum0'] not in cycle['independent_unit_pairs']
    assert ['product0','product1'] in cycle['independent_unit_pairs']
    assert result['observed_outputs']==dense_witness()['expected']


def test_nonzero_unused_wires_are_not_useful_multipliers(tmp_path):
    graph=design_a();graph['units'].append({'id':'unused','kind':'mul','width':16,'input_widths':{'a':8,'b':8}})
    observation,compiled,rows=synthetic_a(graph)
    result=summarize_parallel_trace(graph,compiled,observation,rows,tmp_path/'synthetic.csv')
    assert result['aggregate']['allocated_multipliers']==17
    assert result['aggregate']['peak_useful_multipliers']==16
    assert result['aggregate']['unused_multiplier_slot_cycles']==4
    assert not any(event.get('unit')=='unused' for event in result['events'])


def test_missing_inactive_duplicate_and_unknown_rows_fail(tmp_path):
    graph=design_a();observation,compiled,rows=synthetic_a(graph)
    with pytest.raises(ValueError,match='one active RTL row'):
        summarize_parallel_trace(graph,compiled,observation,rows[1:],tmp_path/'synthetic.csv')
    inactive=copy.deepcopy(rows);inactive[0]['busy_before']=0
    with pytest.raises(ValueError,match='one active RTL row'):
        summarize_parallel_trace(graph,compiled,observation,inactive,tmp_path/'synthetic.csv')
    with pytest.raises(ValueError,match='one active RTL row'):
        summarize_parallel_trace(graph,compiled,observation,[rows[0],*rows],tmp_path/'synthetic.csv')
    label=next(label for label,name in observation['units'].items() if name=='product0')
    rows[0][label+'_y_before']='x'
    with pytest.raises(ValueError,match='unknown actual RTL'):
        summarize_parallel_trace(graph,compiled,observation,rows,tmp_path/'synthetic.csv')


def test_numeric_values_are_never_filled_by_graph_interpretation(tmp_path):
    graph=design_a();observation,compiled,rows=synthetic_a(graph)
    label=next(label for label,name in observation['units'].items() if name=='product0')
    rows[0][label+'_y_before']=-2147483648
    result=summarize_parallel_trace(graph,compiled,observation,rows,tmp_path/'synthetic.csv')
    first=result['per_output_summary'][0]['product_events'][0]
    assert first['observed_result']==-2147483648
    assert first['observed_operands']=={'a':-2,'b':59}


def test_testbench_uses_real_hierarchical_wires_and_full_output_reference():
    graph=design_a();observation,compiled,_=synthetic_a(graph)
    tb,columns,bindings=_testbench(graph,compiled,observation,1024)
    assert '$signed(dut.unit_0_a)' in tb
    assert '$unsigned(dut.busy)' in tb and '$unsigned(out_valid)' in tb
    assert 'PARALLEL_WITNESS_PASS' in tb and 'c_flat !== 512\'h' in tb
    assert all(f'c{i}_after' in columns for i in range(16))
    assert any(value=='dut.bank_2[0]' for value in bindings.values())


def test_wrong_product_output_provenance_is_rejected():
    graph=design_a();graph['cycles'][0]['bindings']['product0']['a']={'bank':'A','addr':4}
    with pytest.raises(ValueError,match='another matrix output'):
        prepare_parallel_observation(graph)
