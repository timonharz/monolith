"""Actual-signal witness for the non-learned two-output-lane reference."""
from __future__ import annotations

from collections import Counter
import csv
import io
import json
from pathlib import Path
import re

from .datapath_trace import _freeze, _packed
from .decoder_parallel_trace import dense_witness
from .decoder_integration import sha
from .real_eda import simulate_iverilog

CHAIN = 'A(A(A(P,P),P),P)'


def testbench(top, samples, max_edges):
    if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', top):
        raise ValueError('Invalid RTL top')
    before = {'in_valid_before':'in_valid', 'in_ready_before':'in_ready',
        'state_before':'dut.core.state', 'i_before':'dut.core.i_idx',
        'j_before':'dut.core.j_idx', 'k_before':'dut.core.k_idx',
        'a_before':'dut.core.a_reg[dut.core.i_idx][dut.core.k_idx]'}
    after = {'state_after':'dut.core.state', 'out_valid_after':'out_valid'}
    for lane in range(2):
        col = 'j_idx' if lane == 0 else 'j_lane1'
        before.update({f'b{lane}_before':f'dut.core.b_reg[dut.core.k_idx][dut.core.{col}]',
            f'product{lane}_before':f'dut.core.product{lane}',
            f'sum{lane}_before':f'dut.core.sum{lane}',
            f'acc{lane}_before':f'dut.core.acc{lane}'})
        after[f'acc{lane}_after'] = f'dut.core.acc{lane}'
    for index in range(16):
        before[f'c{index}_before'] = f'dut.core.c_reg[{index//4}][{index%4}]'
        after[f'c{index}_after'] = before[f'c{index}_before']
        after[f'output{index}_after'] = f'c_flat[{index*32} +: 32]'
    unsigned = {'in_valid_before','in_ready_before','state_before','state_after',
                'i_before','j_before','k_before','out_valid_after'}
    def sample(name, expression):
        return f"{'$unsigned' if name in unsigned else '$signed'}({expression})"
    declarations = '\n'.join(f'integer snap_{i};' for i in range(len(before)))
    capture = '\n'.join(f'snap_{i}={sample(n,e)};' for i,(n,e) in enumerate(before.items()))
    values = ['edge_index'] + [f'snap_{i}' for i in range(len(before))]
    values += [sample(n,e) for n,e in after.items()]
    display = '$display("PAIRTRACE,' + ','.join('%0d' for _ in values) + '",' + ','.join(values) + ');'
    tb = f'''`timescale 1ns/1ps
module two_multiplier_witness_tb;
reg clk=0; always #5 clk=~clk;
reg rst=1,in_valid=0,out_ready=0;
reg [127:0] a_flat=0,b_flat=0;
wire in_ready,out_valid; wire [511:0] c_flat;
{top} dut(.*);
integer edge_index;
{declarations}
initial begin
 $dumpfile("two_multiplier_witness.vcd"); $dumpvars(0,two_multiplier_witness_tb);
 repeat(2) @(posedge clk);
 @(negedge clk); rst=0; in_valid=1;
 a_flat={_packed(samples['a'],8)}; b_flat={_packed(samples['b'],8)};
 for(edge_index=0;edge_index<{max_edges};edge_index=edge_index+1) begin
  @(posedge clk);
  {capture}
  #1;
  {display}
  if(out_valid) begin
   if(c_flat !== {_packed(samples['expected'],32)}) $fatal(1,"independent matrix mismatch");
   $display("TWO_MULTIPLIER_TRACE_PASS"); $finish;
  end
  @(negedge clk); in_valid=0;
 end
 $fatal(1,"bounded completion failed");
end
initial begin #100000; $fatal(1,"simulation watchdog"); end
endmodule
'''
    return tb, ['edge'] + list(before) + list(after), {'before':before,'after':after}


def summarize(rows, samples):
    if not rows or [r['edge'] for r in rows] != list(range(len(rows))):
        raise ValueError('Missing, repeated or unordered trace edges')
    if (rows[0]['in_ready_before'],rows[0]['in_valid_before']) != (1,1):
        raise ValueError('Edge zero did not accept the witness input')
    compute = [r for r in rows if r['state_before'] == 2]
    stores = [r for r in rows if r['state_before'] == 3]
    if [(r['i_before'],r['j_before'],r['k_before']) for r in compute] != [
            (i,j,k) for i in range(4) for j in (0,2) for k in range(4)]:
        raise ValueError('Expected exactly32 ordered two-lane compute edges')
    if [(r['i_before'],r['j_before']) for r in stores] != [(i,j) for i in range(4) for j in (0,2)]:
        raise ValueError('Expected exactly8 ordered paired result stores')
    outputs, events, cycles = [], [], []
    for r in rows:
        active = r['state_before'] == 2
        if active:
            i,j,k = r['i_before'],r['j_before'],r['k_before']
            for lane in range(2):
                out = i*4+j+lane
                a,b,p,s,old,new = [r[n] for n in ('a_before',f'b{lane}_before',
                    f'product{lane}_before',f'sum{lane}_before',f'acc{lane}_before',f'acc{lane}_after')]
                if any(type(x) is not int for x in (a,b,p,s,old,new)):
                    raise ValueError('Unknown active arithmetic sample')
                if (a,b) != (samples['a'][i*4+k],samples['b'][k*4+j+lane]) or p != a*b:
                    raise ValueError('Observed product/operand mismatch')
                if s != ((old+p+2**31)%2**32-2**31) or new != s:
                    raise ValueError('Observed adder/accumulator update mismatch')
                events += [{'id':f'p{out}_k{k}','edge':r['edge'],'kind':'mul','output_index':out,'k':k,
                    'unit':f'dut.core.product{lane}','observed_operands':{'a':a,'b':b},'observed_result':p},
                    {'id':f'a{out}_k{k}','edge':r['edge'],'kind':'add','output_index':out,'k':k,
                    'unit':f'dut.core.sum{lane}','observed_operands':{'a':old,'b':p},'observed_result':s,
                    'zero_seed_add':k==0,'combines_products':k>0,
                    'destination':f'dut.core.acc{lane}'}]
        selected = {r['i_before']*4+r['j_before']+x for x in (0,1)} if r['state_before']==3 else set()
        for out in range(16):
            if out not in selected and r[f'c{out}_before'] != r[f'c{out}_after']:
                raise ValueError('Unexpected output-register write')
        if r['state_before']==3 and (r['acc0_after'],r['acc1_after']) != (0,0):
            raise ValueError('Accumulator clear missing at pair store')
        cycles.append({'edge':r['edge'],'source_state':r['state_before'],
            'useful_multiplier_count':2 if active else 0,
            'useful_multiplier_units':['dut.core.product0','dut.core.product1'] if active else [],
            'independent_unit_pairs':[['dut.core.product0','dut.core.product1'],
                ['dut.core.sum0','dut.core.sum1'],['dut.core.product0','dut.core.sum1'],
                ['dut.core.product1','dut.core.sum0']] if active else [],
            'combinational_dependency_pairs':[['dut.core.product0','dut.core.sum0'],
                ['dut.core.product1','dut.core.sum1']] if active else []})
    for out in range(16):
        i,j = divmod(out,4); lane=j%2
        terms = [r for r in compute if r['i_before']==i and r['j_before']==j-lane]
        store = next(r for r in stores if r['i_before']==i and r['j_before']==j-lane)
        if terms[0][f'acc{lane}_before'] != 0 or any(
                l[f'acc{lane}_after'] != rr[f'acc{lane}_before'] for l,rr in zip(terms,terms[1:])):
            raise ValueError('Partial sums were not retained in the lane accumulator')
        if store[f'acc{lane}_before'] != terms[-1][f'acc{lane}_after'] or (
                store[f'c{out}_after'] != store[f'acc{lane}_before'] or
                store[f'c{out}_after'] != samples['expected'][out]):
            raise ValueError('Final paired store differs from accumulated/independent result')
        partials = [{'edge':r['edge'],'destination':{'rtl_register':f'dut.core.acc{lane}'},
            'observed_before':r[f'acc{lane}_before'],'observed_after':r[f'acc{lane}_after'],
            'product_events':[f'p{out}_k{k}' for k in range(r['k_before']+1)]} for r in terms]
        final = f'dut.core.c_reg[{i}][{j}]'
        partials.append({'edge':store['edge'],'destination':{'rtl_register':final},
            'observed_before':store[f'c{out}_before'],'observed_after':store[f'c{out}_after'],
            'product_events':[f'p{out}_k{k}' for k in range(4)]})
        outputs.append({'output_index':out,'row':i,'column':j,'reduction_shape':CHAIN,
            'product_issue_order_k':[0,1,2,3],
            'product_events':[e for e in events if e['output_index']==out and e['kind']=='mul'],
            'combination_events':[e for e in events if e['output_index']==out and e['kind']=='add'],
            'stores':partials,'partial_sum_registers':[{'rtl_register':f'dut.core.acc{lane}'}],
            'final_output_register':{'rtl_register':final},'first_product_edge':terms[0]['edge'],
            'final_store_edge':store['edge'],'observed_output':store[f'c{out}_after'],
            'peak_useful_multipliers_for_output':1,'peak_global_multipliers_at_output_product_edges':2,
            'parallel_product_edges':[],'parallelism':'Two distinct outputs; within-output K order is serial.'})
    published = next((r for r in rows if r['out_valid_after']==1),None)
    if published is None or [published[f'output{i}_after'] for i in range(16)] != samples['expected']:
        raise ValueError('Published matrix differs from independent reference')
    window = [r for r in cycles if r['source_state'] in (2,3)]
    return {'events':events,'cycles':cycles,'per_output_summary':outputs,
        'observed_latency_cycles':published['edge'],
        'aggregate':{'allocated_multipliers':2,'peak_useful_multipliers':2,'useful_multiply_events':64,
            'compute_cycles':len(window),'arithmetic_compute_cycles':len(compute),
            'cycles_with_parallel_multipliers':len(compute),'cycles_without_multiplication':len(stores),
            'concurrent_multiply_histogram':dict(sorted(Counter(c['useful_multiplier_count'] for c in window).items())),
            'observed_add_events':64,'product_combining_add_events':48,'zero_seed_add_events':16,
            'observed_latency_cycles':published['edge'],'reduction_shape_counts':{CHAIN:16},
            'partial_sum_locations':['dut.core.acc0','dut.core.acc1'],
            'operation_window_scope':'COMPUTE/STORE states; input snapshot and output publication excluded from occupancy only.'}}


def run_two_multiplier_witness(artifact, directory, *, tool_root=None, max_edges=1024):
    directory=Path(directory).resolve(); samples=dense_witness()
    files=[Path(p).resolve() for p in artifact['rtl_files']]
    if len(files)!=1 or sha(files[0])!=artifact['rtl_sha256']:
        raise ValueError('Frozen two-multiplier source changed')
    tb,columns,bindings=testbench(artifact['top'],samples,max_edges)
    _freeze(directory/'witness_tb.sv',tb)
    _freeze(directory/'inputs.json',json.dumps(samples,indent=2,sort_keys=True)+'\n')
    simulation=simulate_iverilog([*files,directory/'witness_tb.sv'],'two_multiplier_witness_tb',
        directory/'simulation',expected_marker='TWO_MULTIPLIER_TRACE_PASS',timeout=120,tool_root=tool_root)
    raw=[line.removeprefix('PAIRTRACE,').split(',') for line in Path(simulation['log_path']).read_text().splitlines() if line.startswith('PAIRTRACE,')]
    if any(len(row)!=len(columns) for row in raw):raise ValueError('Trace column mismatch')
    rows=[{n:int(v) if re.fullmatch(r'-?\d+',v) else v for n,v in zip(columns,row)} for row in raw]
    stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows(rows)
    (directory/'trace.csv').write_text(stream.getvalue())
    result={'status':'pass' if simulation['simulation_passed'] else 'tool_or_witness_failure',
        'simulation':simulation,'rows':rows,'csv':str(directory/'trace.csv'),
        'summary_path':str(directory/'result.json'),'probe_bindings':bindings,
        'rtl_sha256':sha(files[0]),'training_eligible':False,
        'sampling':'Control, operands, product, sum and old registers before NBA; accumulators and outputs after NBA.',
        'numeric_source':'Actual RTL samples. Software arithmetic is a consistency check, not the source of trace values.'}
    if simulation['simulation_passed']:
        result.update(summarize(rows,samples))
    (directory/'result.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    return result
