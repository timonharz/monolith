"""Observe the unchanged external sequential reference on a dense transaction.

Useful work is selected by the source FSM's compute/store states, never by a
wire being nonzero. Numeric operands, products, partial sums and output stores
come from simulated source signals. The addition has no named source wire;
its observed result is the accumulator sampled after the edge.
"""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import re

from .datapath_trace import _freeze, _packed
from .real_eda import simulate_iverilog


VERSION = 'decoder-sequential-reference-trace-v1'
SOURCE_RTL_SHA256 = 'd583c3ab66aa636a0a1709cdf192fa1e08b068d04b9fc900cdd2a0500c6b4241'
CHAIN = 'A(A(A(P,P),P),P)'


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _testbench(top, samples, max_edges):
    if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', top):
        raise ValueError('Invalid reference top')
    before = {
        'in_valid_before': 'in_valid', 'in_ready_before': 'in_ready',
        'state_before': 'dut.original.state', 'i_before': 'dut.original.i_idx',
        'j_before': 'dut.original.j_idx', 'k_before': 'dut.original.k_idx',
        'core_busy_before': 'dut.core_busy', 'core_done_before': 'dut.core_done',
        'a_before': 'dut.original.a_reg[dut.original.i_idx][dut.original.k_idx]',
        'b_before': 'dut.original.b_reg[dut.original.k_idx][dut.original.j_idx]',
        'product_before': 'dut.original.product', 'acc_before': 'dut.original.acc'}
    after = {'state_after': 'dut.original.state', 'acc_after': 'dut.original.acc',
             'out_valid_after': 'out_valid'}
    for index in range(16):
        before[f'c{index}_before'] = f'dut.original.c_reg[{index//4}][{index%4}]'
        after[f'c{index}_after'] = before[f'c{index}_before']
        after[f'output{index}_after'] = f'c_flat[{index*32} +: 32]'
    unsigned = {'in_valid_before', 'in_ready_before', 'state_before', 'state_after',
                'i_before', 'j_before', 'k_before', 'core_busy_before', 'core_done_before', 'out_valid_after'}
    def sampled(name, expression):
        return f"{'$unsigned' if name in unsigned else '$signed'}({expression})"
    declarations = '\n'.join(f'integer snap_{i};' for i in range(len(before)))
    capture = '\n'.join(f'snap_{i}={sampled(name, expression)};'
                        for i,(name,expression) in enumerate(before.items()))
    values = ['edge_index'] + [f'snap_{i}' for i in range(len(before))]
    values += [sampled(name, expression) for name,expression in after.items()]
    display = '$display("REFTRACE,' + ','.join('%0d' for _ in values) + '",' + ','.join(values) + ');'
    tb = f'''`timescale 1ns/1ps
// Verification-only hierarchical probes; original RTL is never edited.
module reference_parallel_witness_tb;
reg clk=0; always #5 clk=~clk;
reg rst=1,in_valid=0,out_ready=0;
reg [127:0] a_flat=0,b_flat=0;
wire in_ready,out_valid; wire [511:0] c_flat;
{top} dut(.*);
integer edge_index;
{declarations}
initial begin
 $dumpfile("reference_witness.vcd"); $dumpvars(0,reference_parallel_witness_tb);
 repeat(2) @(posedge clk);
 @(negedge clk); rst=0; in_valid=1;
 a_flat={_packed(samples['a'],8)}; b_flat={_packed(samples['b'],8)};
 for(edge_index=0;edge_index<{max_edges};edge_index=edge_index+1) begin
  @(posedge clk);
  {capture}
  #1;
  {display}
  if(out_valid) begin
   if(c_flat !== {_packed(samples['expected'],32)}) begin
    $display("REFERENCE_WITNESS_MISMATCH"); $fatal(1,"independent matrix mismatch");
   end
   $display("REFERENCE_WITNESS_PASS"); $finish;
  end
  @(negedge clk); in_valid=0;
 end
 $display("REFERENCE_WITNESS_TIMEOUT"); $fatal(1,"bounded completion failed");
end
initial begin #100000; $fatal(1,"wall-clock simulation watchdog"); end
endmodule
'''
    return tb, ['edge'] + list(before) + list(after), {'before': before, 'after': after}


def summarize_reference_rows(rows, samples):
    """Attribute observed source FSM work and validate all sixteen dot traces."""
    if not rows or len({r['edge'] for r in rows}) != len(rows):
        raise ValueError('Reference trace needs unique observed edges')
    outputs, events, cycles = [], [], []
    compute = [r for r in rows if r['state_before'] == 2]
    stores = [r for r in rows if r['state_before'] == 3]
    expected_keys = {(i,j,k) for i in range(4) for j in range(4) for k in range(4)}
    observed_keys = [(r['i_before'],r['j_before'],r['k_before']) for r in compute]
    if len(compute) != 64 or set(observed_keys) != expected_keys:
        raise ValueError('Reference compute trace does not contain exactly all64 dot-product terms')
    if len(stores) != 16 or {(r['i_before'],r['j_before']) for r in stores} != {(i,j) for i in range(4) for j in range(4)}:
        raise ValueError('Reference result-store trace is incomplete')
    for row in rows:
        active = row['state_before'] == 2
        cycle = {'edge': row['edge'], 'source_state': row['state_before'],
                 'useful_multipliers': int(active), 'useful_multiplier_units': ['dut.original.product'] if active else [],
                 'executed_primitive_arithmetic': 2 if active else 0,
                 'independent_simultaneous_multiply_operations': int(active),
                 'same_cycle_dependencies': [['dut.original.product','acc_feedback_add']] if active else []}
        if active:
            i,j,k = row['i_before'],row['j_before'],row['k_before']
            numbers = ('a_before','b_before','product_before','acc_before','acc_after')
            if any(type(row[name]) is not int for name in numbers):
                raise ValueError('Unknown value on an active reference arithmetic signal')
            if row['a_before'] != samples['a'][i*4+k] or row['b_before'] != samples['b'][k*4+j]:
                raise ValueError('Selected reference operands differ from accepted witness')
            if row['product_before'] != row['a_before'] * row['b_before']:
                raise ValueError('Observed reference product is inconsistent with its sampled operands')
            expected_sum = (row['acc_before'] + row['product_before'] + 2**31) % 2**32 - 2**31
            if row['acc_after'] != expected_sum:
                raise ValueError('Observed reference accumulator update does not match its sampled operands')
            events += [
                {'edge':row['edge'], 'kind':'mul', 'output_index':i*4+j, 'k':k,
                 'unit':'dut.original.product', 'observed_operands':{'a':row['a_before'],'b':row['b_before']},
                 'observed_result':row['product_before'], 'result_sampling':'actual source wire before edge'},
                {'edge':row['edge'], 'kind':'add', 'output_index':i*4+j, 'k':k,
                 'unit':'acc_feedback_add', 'observed_operands':{'a':row['acc_before'],'b':row['product_before']},
                 'observed_result':row['acc_after'], 'result_sampling':'actual acc register after edge; no named adder-output wire exists',
                 'destination':'dut.original.acc', 'zero_seed_add':k == 0}]
        cycles.append(cycle)
    for output in range(16):
        i,j = divmod(output,4)
        terms = [r for r in compute if r['i_before'] == i and r['j_before'] == j]
        store = next(r for r in stores if r['i_before'] == i and r['j_before'] == j)
        if [r['k_before'] for r in terms] != [0,1,2,3] or terms[0]['acc_before'] != 0:
            raise ValueError('Reference source did not execute its declared sequential K recurrence')
        if any(left['acc_after'] != right['acc_before'] for left,right in zip(terms,terms[1:])):
            raise ValueError('Reference accumulator values are not retained between successive terms')
        if store['acc_before'] != terms[-1]['acc_after'] or store[f'c{output}_after'] != store['acc_before']:
            raise ValueError('Reference final sum was not stored into its output register')
        if store[f'c{output}_after'] != samples['expected'][output]:
            raise ValueError('Reference output store differs from independent matrix result')
        output_events = [event for event in events if event['output_index'] == output]
        partial_stores = [{'edge':r['edge'],'location':'dut.original.acc',
            'observed_before':r['acc_before'],'observed_after':r['acc_after'],
            'product':r['product_before'],'k':r['k_before']} for r in terms]
        final_store = {'edge':store['edge'],'location':f'dut.original.c_reg[{i}][{j}]',
                       'observed_value':store[f'c{output}_after']}
        outputs.append({'output_index':output, 'row':i, 'column':j, 'reduction_shape':CHAIN,
            'k_order':[0,1,2,3], 'multiply_edges':[r['edge'] for r in terms],
            'multiply_units':['dut.original.product'], 'peak_simultaneous_multipliers':1,
            'partial_sum_locations':['dut.original.acc'],
            'partial_sum_stores':partial_stores, 'final_store':final_store,
            'product_issue_order_k':[0,1,2,3],
            'product_events':[event for event in output_events if event['kind'] == 'mul'],
            'combination_events':[event for event in output_events if event['kind'] == 'add'],
            'stores':partial_stores + [final_store],
            'partial_sum_registers':['dut.original.acc'],
            'final_output_register':f'dut.original.c_reg[{i}][{j}]',
            'first_product_edge':terms[0]['edge'], 'final_store_edge':store['edge'],
            'peak_useful_multipliers_for_output':1, 'parallel_product_edges':[],
            'independent_other_output_arithmetic_in_same_cycle':False,
            'same_cycle_operation_relation':'one product feeds one feedback add; dependent operations in one cycle, not independent multiplier parallelism'})
    published = next((r for r in rows if r['out_valid_after'] == 1), None)
    if published is None or [published[f'output{i}_after'] for i in range(16)] != samples['expected']:
        raise ValueError('Reference adapter did not publish the full expected matrix')
    operation_cycles = [cycle for cycle in cycles if cycle['source_state'] in (2,3)]
    return {'events':events, 'cycles':cycles, 'outputs':outputs,
        'observed_latency_cycles':published['edge'],
        'aggregate':{'peak_useful_multipliers':1, 'useful_multiply_events':64,
            'physical_dot_product_multipliers':1, 'feedback_add_events':64,
            'non_seed_feedback_add_events':48,
            'concurrent_multiply_histogram':dict(sorted(Counter(c['useful_multipliers'] for c in operation_cycles).items())),
            'compute_cycles':len(operation_cycles), 'arithmetic_compute_cycles':len(compute),
            'cycles_with_parallel_multipliers':0, 'cycles_without_multiplication':len(stores),
            'allocated_multipliers':1, 'unused_multiplier_slot_cycles':len(stores),
            'observed_add_events':64, 'product_combining_add_events':48, 'zero_seed_add_events':16,
            'operation_window_scope':'Source COMPUTE and STORE cycles; input snapshot and adapter publication excluded. Transaction latency includes all overhead.',
            'partial_sum_locations':['dut.original.acc'],
            'per_output_summary':outputs,
            'reduction_shape_counts':{CHAIN:16},
            'peak_independent_simultaneous_products':1,
            'parallelism_scope':'Only matrix datapath operations are counted. Address/control arithmetic is excluded. Product and feedback-add execute in the same cycle with a dependency; there are no concurrent independent dot products.'}}


def run_reference_witness(artifact, directory, *, tool_root=None, max_edges=1024):
    from .decoder_parallel_trace import dense_witness
    directory = Path(directory).resolve()
    files = [Path(path).resolve() for path in artifact.get('rtl_files', artifact.get('files', []))]
    if len(files) != 1 or _sha(files[0]) != SOURCE_RTL_SHA256:
        raise ValueError('Sequential trace requires the frozen unchanged N4 original-plus-adapter RTL')
    samples = dense_witness()
    tb, columns, bindings = _testbench(artifact['top'], samples, max_edges)
    _freeze(directory/'witness_tb.sv',tb)
    _freeze(directory/'inputs.json',json.dumps(samples,indent=2,sort_keys=True)+'\n')
    identity = {'version':VERSION, 'top':artifact['top'], 'rtl_files':{str(path):_sha(path) for path in files},
        'reference_class':'external_reference_pending_authorship_attestation', 'training_eligible':False,
        'source_modified':False, 'source_commit':artifact.get('commit'), 'probe_bindings':bindings,
        'tb_sha256':_sha(directory/'witness_tb.sv')}
    _freeze(directory/'source-identity.json',json.dumps(identity,indent=2,sort_keys=True)+'\n')
    simulation = simulate_iverilog([*files,directory/'witness_tb.sv'], 'reference_parallel_witness_tb',
        directory/'simulation', expected_marker='REFERENCE_WITNESS_PASS', timeout=120, tool_root=tool_root)
    runtime = Path(simulation['log_path']).read_text().rsplit('COMMAND ',1)[-1].partition('\n')[2]
    raw = [line.removeprefix('REFTRACE,').split(',') for line in runtime.splitlines() if line.startswith('REFTRACE,')]
    if any(len(row) != len(columns) for row in raw):
        raise ValueError('Reference trace column mismatch')
    rows = [{name:int(value) if re.fullmatch(r'-?\d+',value) else value for name,value in zip(columns,row)} for row in raw]
    output = io.StringIO()
    writer = csv.DictWriter(output,fieldnames=columns)
    writer.writeheader();writer.writerows(rows)
    (directory/'trace.csv').write_text(output.getvalue())
    result = {'version':VERSION,'status':'pass' if simulation['simulation_passed'] else 'tool_or_witness_failure',
        'simulation':simulation,'csv':str(directory/'trace.csv'),'rows':rows,'probe_bindings':bindings,
        'summary_path':str(directory/'result.json'),
        'source_identity':str(directory/'source-identity.json'),
        'sampling':'Control/operand/product/pre-state before NBA; accumulator, stored outputs and published matrix after NBA. Edge0 accepts input.',
        'numeric_source':'Actual RTL simulation samples; software arithmetic only checks consistency and the independent full matrix result.',
        'scope':'One dense witness of original RTL organization; broader transaction correctness is independently tested in the common verifier.'}
    if simulation['simulation_passed']:
        try:
            result.update(summarize_reference_rows(rows,samples))
        except ValueError as error:
            result.update(status='trace_error',error=str(error))
    (directory/'result.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    return result
