"""Reference trace attribution tests use synthetic rows, never native runs."""
import pytest

from monolith.architecture_verification import independent_reference
from monolith.decoder_reference_trace import _testbench, summarize_reference_rows


def fixture_rows():
    a = [i+1 if i%2 == 0 else -i-1 for i in range(16)]
    b = [17+i if i%3 else -17-i for i in range(16)]
    samples = {'a':a,'b':b,'expected':independent_reference(a,b,4)}
    rows, outputs, edge = [], [0]*16, 2
    for i in range(4):
        for j in range(4):
            acc = 0
            for k in range(4):
                product = a[i*4+k]*b[k*4+j]
                row = {'edge':edge,'state_before':2,'i_before':i,'j_before':j,'k_before':k,
                       'a_before':a[i*4+k],'b_before':b[k*4+j],'product_before':product,
                       'acc_before':acc,'acc_after':acc+product,'out_valid_after':0}
                row.update({f'c{x}_after':value for x,value in enumerate(outputs)})
                rows.append(row);acc += product;edge += 1
            outputs[i*4+j] = acc
            row = {'edge':edge,'state_before':3,'i_before':i,'j_before':j,'k_before':0,
                   'a_before':a[i*4],'b_before':b[j],'product_before':a[i*4]*b[j],
                   'acc_before':acc,'acc_after':0,'out_valid_after':0}
            row.update({f'c{x}_after':value for x,value in enumerate(outputs)})
            rows.append(row);edge += 1
    row = {'edge':edge,'state_before':4,'out_valid_after':1}
    row.update({f'output{x}_after':value for x,value in enumerate(outputs)})
    rows.append(row)
    return samples,rows


def test_reference_one_multiplier_and_one_recurrent_partial_sum_register():
    samples,rows = fixture_rows()
    result = summarize_reference_rows(rows,samples)
    assert result['aggregate']['peak_useful_multipliers'] == 1
    assert result['aggregate']['useful_multiply_events'] == 64
    assert result['aggregate']['feedback_add_events'] == 64
    assert result['aggregate']['non_seed_feedback_add_events'] == 48
    assert result['aggregate']['compute_cycles'] == 80
    assert result['aggregate']['concurrent_multiply_histogram'] == {0:16,1:64}
    assert result['aggregate']['observed_add_events'] == 64
    assert result['aggregate']['product_combining_add_events'] == 48
    assert result['aggregate']['zero_seed_add_events'] == 16
    assert result['observed_latency_cycles'] == 82
    assert len(result['outputs']) == 16
    assert result['outputs'][0]['partial_sum_locations'] == ['dut.original.acc']
    assert result['outputs'][0]['k_order'] == [0,1,2,3]
    assert result['outputs'][0]['final_store']['location'] == 'dut.original.c_reg[0][0]'


def test_nonzero_product_outside_compute_state_does_not_count_as_useful_work():
    samples,rows = fixture_rows()
    for row in rows:
        if row['state_before'] == 3:
            row['product_before'] = 314159
    result = summarize_reference_rows(rows,samples)
    assert result['aggregate']['useful_multiply_events'] == 64
    assert all(cycle['useful_multipliers'] == 0 for cycle in result['cycles'] if cycle['source_state'] != 2)


def test_unknown_active_arithmetic_is_rejected():
    samples,rows = fixture_rows()
    rows[0]['product_before'] = 'x'
    with pytest.raises(ValueError,match='Unknown value'):
        summarize_reference_rows(rows,samples)


def test_missing_product_is_not_filled_from_reference_math():
    samples,rows = fixture_rows()
    with pytest.raises(ValueError,match='exactly all64'):
        summarize_reference_rows(rows[1:],samples)


def test_corrupted_intermediate_sum_fails_even_if_final_matrix_matches():
    samples,rows = fixture_rows()
    rows[0]['acc_after'] += 1
    with pytest.raises(ValueError,match='accumulator update'):
        summarize_reference_rows(rows,samples)


def test_wrong_final_register_store_is_detected_before_publication():
    samples,rows = fixture_rows()
    next(row for row in rows if row['state_before'] == 3)['c0_after'] += 1
    with pytest.raises(ValueError,match='stored into its output register'):
        summarize_reference_rows(rows,samples)


def test_probe_bench_uses_actual_product_and_signed_data_unsigned_controls():
    samples,_ = fixture_rows()
    tb,columns,bindings = _testbench('monolith_matmul',samples,1024)
    assert '$unsigned(dut.original.state)' in tb
    assert '$signed(dut.original.product)' in tb
    assert '$signed(dut.original.acc)' in tb
    assert bindings['before']['product_before'] == 'dut.original.product'
    assert len(columns) == len(set(columns))
    assert 'REFERENCE_WITNESS_PASS' in tb
