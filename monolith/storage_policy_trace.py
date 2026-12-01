"""Observe complete 4x4 scheduled datapaths in real RTL simulation.

Graph traversal selects contributing events and names their operands. It never
supplies their numeric results. All reported event values, storage values and
concurrent issue cycles come from sampled simulator wires/registers. Numeric
correctness of the complete output is checked by an independent integer oracle.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import copy
import csv
import hashlib
import io
import json
from pathlib import Path
import re

from .architecture_verification import independent_reference
from .storage_policy_backend import validate_graph
from .decoder_comparison_identity import reduction_signature, reduction_shape
from .datapath_trace import _freeze, _packed
from .real_eda import simulate_iverilog


VERSION = 'scheduled-storage-policy-trace-v1'


def dense_witness():
    """Nonzero signed terms whose prime factors identify all64 products."""
    a = [-2,3,-5,7,-11,13,-17,19,-23,29,-31,37,-41,43,-47,53]
    b = [59,-61,67,-71,73,-79,83,-89,97,-101,103,-107,109,-113,127,-1]
    return {'a': a, 'b': b, 'expected': independent_reference(a,b,4),
            'scope': 'Dense deterministic signed8 input; all64 required products are nonzero and distinct.'}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _body(graph):
    return {key: graph[key] for key in ('schema','size','banks','units','cycles','outputs')}


def prepare_parallel_observation(graph):
    """Slice all final outputs, retaining versions of overwritten registers.

    Symbolic add-zero operations are retained as actual bound arithmetic, but
    distinguished from operations combining two nonempty sets of products.
    All declared unit wires and storage slots are probed, including inactive
    ones; an event is useful because of its sampled PC and live dependency,
    never because a wire happened to be nonzero or to toggle.
    """
    validation = validate_graph(graph)
    if not validation['valid']:
        raise ValueError('Invalid scheduled graph: ' + '; '.join(validation['errors']))
    if graph['size'] != 4:
        raise ValueError('Parallel witness is scoped to4x4 matrices')
    banks = {item['id']: item for item in graph['banks']}
    units = {item['id']: item for item in graph['units']}
    if any(item['kind'] not in ('mul','add') or item['width'] > 32
           or any(width > 32 for width in item['input_widths'].values()) for item in units.values()):
        raise ValueError('Parallel witness supports mul/add units up to32 bits')
    if any(item['width'] > 32 for item in banks.values()):
        raise ValueError('Parallel witness integer bank probes support up to32 bits')
    writes = defaultdict(list)
    for cycle, step in enumerate(graph['cycles']):
        for index, write in enumerate(step.get('writes', [])):
            writes[write['bank'], write['addr']].append((cycle,index,write))
    events = {}

    def resolve(ref, cycle):
        if 'const' in ref:
            return {'kind':'constant', 'declared_value':ref['const'], 'width':ref['width'], 'product_events':[]}
        if 'bank' in ref:
            slot = ref['bank'], ref['addr']
            previous = next((item for item in reversed(writes[slot]) if item[0] < cycle), None)
            if previous is None:
                bank = banks[slot[0]]
                if bank.get('tensor'):
                    return {'kind':'input', 'reference':copy.deepcopy(ref), 'product_events':[],
                        'tensor_source':{'tensor':bank['tensor'], 'index':bank['tensor_indices'][str(slot[1])]}}
                return {'kind':'initial_register', 'reference':copy.deepcopy(ref),
                        'declared_value':bank['init'], 'product_events':[]}
            write_cycle, write_index, write = previous
            identifier = f'write:{write_cycle}:{write_index}'
            if identifier not in events:
                source = resolve(write['value'],write_cycle)
                events[identifier] = {'id':identifier, 'kind':'store', 'cycle':write_cycle,
                    'write_index':write_index, 'destination':copy.deepcopy(ref),
                    'value_reference':copy.deepcopy(write['value']), 'source':source,
                    'product_events':source['product_events']}
            source = events[identifier]['source']
            result = {'kind':'event', 'event':identifier, 'product_events':events[identifier]['product_events']}
            if 'tensor_source' in source:
                result['tensor_source'] = source['tensor_source']
            return result
        name = ref['unit']
        identifier = f'unit:{cycle}:{name}'
        if identifier not in events:
            primitive = units[name]
            operands = graph['cycles'][cycle]['bindings'][name]
            sources = {port:resolve(value,cycle) for port,value in sorted(operands.items())}
            event = {'id':identifier, 'kind':primitive['kind'], 'cycle':cycle, 'unit':name,
                'width':primitive['width'], 'operands':copy.deepcopy(operands), 'sources':sources}
            if primitive['kind'] == 'mul':
                tensors = [source.get('tensor_source') for source in sources.values()]
                if any(value is None for value in tensors) or {value['tensor'] for value in tensors} != {'A','B'}:
                    raise ValueError('Useful multiplier must consume traceable A and B elements')
                indices = {value['tensor']:value['index'] for value in tensors}
                i,k_a = divmod(indices['A'],4)
                k_b,j = divmod(indices['B'],4)
                if k_a != k_b:
                    raise ValueError('Useful multiplier has inconsistent K operands')
                event.update(k=k_a, row=i, column=j, output_index=4*i+j,
                             tensor_indices=indices, product_events=[identifier])
            else:
                event['product_events'] = [item for source in sources.values() for item in source['product_events']]
                nonempty = [bool(source['product_events']) for source in sources.values()]
                event['combines_products'] = all(nonempty)
                event['zero_seed_add'] = sum(nonempty) == 1 and any(
                    not source['product_events'] and source.get('declared_value') == 0 for source in sources.values())
            events[identifier] = event
        return {'kind':'event', 'event':identifier, 'product_events':events[identifier]['product_events']}

    outputs = []
    for index, reference in enumerate(graph['outputs']):
        root = resolve(reference,len(graph['cycles']))
        products = root['product_events']
        if len(products) != 4 or len(set(products)) != 4 or sorted(events[p]['k'] for p in products) != list(range(4)):
            raise ValueError(f'Output{index} does not contain exactly four distinct K products')
        if any(events[p]['output_index'] != index for p in products):
            raise ValueError(f'Output{index} depends on products from another matrix output')
        ancestry = set()
        def visit(source):
            if source['kind'] != 'event' or source['event'] in ancestry:
                return
            identifier = source['event']
            ancestry.add(identifier)
            event = events[identifier]
            for parent in ([event['source']] if event['kind'] == 'store' else event['sources'].values()):
                visit(parent)
        visit(root)
        outputs.append({'output_index':index, 'row':index//4, 'column':index%4,
                        'reference':copy.deepcopy(reference), 'root':root, 'events':sorted(ancestry)})
    owners = defaultdict(list)
    for output in outputs:
        for name in output['events']:
            owners[name].append(output['output_index'])
    for name,event in events.items():
        event['output_owners'] = owners[name]
    observed_units = sorted(units)
    slots = [(bank['id'],address) for bank in graph['banks'] for address in range(bank['depth'])]
    unit_labels = {name:f'u{index}' for index,name in enumerate(observed_units)}
    slot_labels = {slot:f'r{index}' for index,slot in enumerate(slots)}
    for event in events.values():
        if 'unit' in event:
            event['probe_label'] = unit_labels[event['unit']]
        else:
            ref = event['destination']
            event['probe_label'] = slot_labels[ref['bank'],ref['addr']]
    shape_outputs = reduction_signature(graph)['outputs']
    for output,expression in zip(outputs,shape_outputs):
        output['reduction_shape'] = reduction_shape(expression)
    event_order = {f'unit:{cycle}:{name}':position for cycle,order in enumerate(validation['unit_orders'])
                   for position,name in enumerate(order)}
    ordered = sorted(events.values(),key=lambda event:(event['cycle'],
        event_order.get(event['id'],len(units)+event.get('write_index',0))))
    return {'version':VERSION, 'graph_body_sha256':_digest(_body(graph)), 'events':ordered,
        'outputs':outputs, 'units':{label:name for name,label in unit_labels.items()},
        'registers':{label:{'bank':slot[0],'addr':slot[1]} for slot,label in slot_labels.items()},
        'scope':'Symbolic provenance selects live events; numerical values are read only from RTL CSV.',
        'read_semantics':'All bank reads at one compute edge see the latest strictly earlier write.'}


def _testbench(graph, compiled, observation, max_edges):
    units = {item['id']:item for item in graph['units']}
    pre = [('pc_before','dut.pc'),('busy_before','dut.busy'),
           ('in_valid_before','in_valid'),('in_ready_before','in_ready')]
    after = []
    bindings = {}
    for label,name in observation['units'].items():
        prefix = compiled['source_to_rtl_units'][name]
        for port in (*units[name]['input_widths'],'y'):
            column,expression = f'{label}_{port}_before',f'dut.{prefix}_{port}'
            pre.append((column,expression)); bindings[column]=expression
    for label,reference in observation['registers'].items():
        expression = "dut." + compiled["source_to_rtl_slots"][f"{reference['bank']}:{reference['addr']}"]
        pre.append((label+'_before',expression)); after.append((label+'_after',expression))
        bindings[label+'_before']=expression; bindings[label+'_after']=expression
    after.append(('out_valid_after','out_valid'))
    after.extend((f'c{index}_after',f'c_flat[{index*32} +: 32]') for index in range(16))
    controls = {'pc_before','busy_before','in_valid_before','in_ready_before','out_valid_after'}
    def sample(label,expr):
        return f"{'$unsigned' if label in controls else '$signed'}({expr})"
    declarations = '\n'.join(f'integer snap_{i};' for i in range(len(pre)))
    captures = '\n'.join(f'snap_{i}={sample(label,expr)};' for i,(label,expr) in enumerate(pre))
    columns = ['edge']+[label for label,_ in pre]+[label for label,_ in after]
    values = ['edge_index']+[f'snap_{i}' for i in range(len(pre))]+[sample(label,expr) for label,expr in after]
    display = '$display("PARTRACE,'+','.join('%0d' for _ in values)+'",'+','.join(values)+');'
    witness = dense_witness()
    tb = f'''`timescale 1ns/1ps
// Functional event sampling only: this bench clock is not the STA operating period.
module parallel_witness_tb;
reg clk=0; always #5 clk=~clk;
reg rst=1,in_valid=0,out_ready=0;
reg [127:0] a_flat=0,b_flat=0;
wire in_ready,out_valid; wire [511:0] c_flat;
{compiled['top']} dut(.*);
integer edge_index;
{declarations}
initial begin
 $dumpfile("parallel_witness.vcd"); $dumpvars(0,parallel_witness_tb);
 repeat(2) @(posedge clk);
 @(negedge clk); rst=0; in_valid=1;
 a_flat={_packed(witness['a'],8)}; b_flat={_packed(witness['b'],8)};
 for(edge_index=0;edge_index<{max_edges};edge_index=edge_index+1) begin
  @(posedge clk);
  {captures}
  #1;
  {display}
  if(out_valid) begin
   if(c_flat !== {_packed(witness['expected'],32)}) begin
    $display("PARALLEL_WITNESS_MISMATCH"); $fatal(1,"independent full matrix comparison failed");
   end
   $display("PARALLEL_WITNESS_PASS"); $finish;
  end
  @(negedge clk); in_valid=0;
 end
 $display("PARALLEL_WITNESS_TIMEOUT"); $fatal(1,"bounded completion failed");
end
initial begin #100000; $fatal(1,"wall-clock simulation watchdog"); end
endmodule
'''
    return tb,columns,bindings


def summarize_parallel_trace(graph, compiled, observation, rows, csv_path):
    """Attribute observations; never evaluate graph arithmetic to fill values."""
    expected_observation = prepare_parallel_observation(graph)
    if observation != expected_observation:
        raise ValueError('Probe plan does not match the frozen graph')
    def number(row,key):
        if type(row.get(key)) is not int:
            raise ValueError(f'Missing or unknown actual RTL observation: {key}')
        return row[key]
    def location(reference):
        return {**reference,'rtl_register':compiled["source_to_rtl_slots"][f"{reference['bank']}:{reference['addr']}"]}
    by_cycle = defaultdict(list)
    for row in rows:
        if row.get('busy_before') == 1:
            by_cycle[row.get('pc_before')].append(row)
    for cycle in range(len(graph['cycles'])):
        if len(by_cycle[cycle]) != 1:
            raise ValueError(f'Expected one active RTL row for compute cycle{cycle}')
    slot_labels = {(ref['bank'],ref['addr']):label for label,ref in observation['registers'].items()}
    observed = {}
    for symbolic in observation['events']:
        event = copy.deepcopy(symbolic)
        row = by_cycle[event['cycle']][0]
        event['edge'] = number(row,'edge')
        label = event['probe_label']
        event['numeric_evidence'] = {'csv':str(Path(csv_path).resolve()),'edge':event['edge'],'probe_label':label}
        if 'unit' in event:
            event['rtl_unit'] = compiled['source_to_rtl_units'][event['unit']]
            event['observed_operands'] = {port:number(row,label+'_'+port+'_before') for port in event['operands']}
            event['observed_result'] = number(row,label+'_y_before')
            event['operand_storage'] = {port:{**location(ref),'observed_before':number(row,slot_labels[ref['bank'],ref['addr']]+'_before')}
                for port,ref in event['operands'].items() if 'bank' in ref}
        else:
            event['destination'] = location(event['destination'])
            event['observed_before'] = number(row,label+'_before')
            event['observed_after'] = number(row,label+'_after')
        observed[event['id']] = event
    banks = {item['id']:item for item in graph['banks']}
    units = {item['id']:item for item in graph['units']}
    cycles = []
    for cycle,step in enumerate(graph['cycles']):
        row = by_cycle[cycle][0]
        events = [event for event in observed.values() if event['cycle']==cycle]
        arithmetic = [event for event in events if 'unit' in event]
        multipliers = [event for event in arithmetic if event['kind']=='mul']
        names = {event['unit'] for event in arithmetic}
        dependencies = [(ref['unit'],event['unit']) for event in arithmetic for ref in event['operands'].values() if 'unit' in ref]
        ancestors = {name:set() for name in names}
        for _ in range(len(names)):
            for left,right in dependencies:
                ancestors[right].add(left); ancestors[right].update(ancestors[left])
        independent = [[a,b] for i,a in enumerate(sorted(names)) for b in sorted(names)[i+1:]
                       if a not in ancestors[b] and b not in ancestors[a]]
        reads,writes = defaultdict(set),defaultdict(set)
        for ref in ([ref for bindings in step['bindings'].values() for ref in bindings.values()]
                    + [write['value'] for write in step.get('writes',[])]):
            if 'bank' in ref: reads[ref['bank']].add(ref['addr'])
        for write in step.get('writes',[]): writes[write['bank']].add(write['addr'])
        cycles.append({'cycle':cycle,'edge':number(row,'edge'),
            'useful_multiplier_count':len(multipliers),'useful_multiplier_units':[event['unit'] for event in multipliers],
            'useful_multiply_events':[event['id'] for event in multipliers],
            'multiply_output_indices':sorted({event['output_index'] for event in multipliers}),
            'active_arithmetic_events':[event['id'] for event in arithmetic],
            'scheduled_arithmetic_units':sorted(step['bindings']),
            'unproductive_scheduled_units':sorted(set(step['bindings'])-names),
            'combinational_dependency_pairs':[list(pair) for pair in dependencies],
            'independent_unit_pairs':independent,
            'stores':[event['id'] for event in events if event['kind']=='store'],
            'bank_read_addresses':{bank:sorted(values) for bank,values in reads.items()},
            'bank_write_addresses':{bank:sorted(values) for bank,values in writes.items()},
            'read_ports_saturated':[bank for bank,values in reads.items() if len(values)==banks[bank]['read_ports']],
            'write_ports_saturated':[bank for bank,values in writes.items() if len(values)==banks[bank]['write_ports']]})
    published = [row for row in rows if row.get('out_valid_after')==1]
    if len(published)!=1:
        raise ValueError('Expected exactly one full-matrix publication')
    output_summaries = []
    for output in observation['outputs']:
        events = sorted((observed[name] for name in output['events']),key=lambda event:(event['cycle'],event['kind'],event['id']))
        products = sorted((event for event in events if event['kind']=='mul'),key=lambda event:(event['edge'],event['k']))
        combinations = [event for event in events if event['kind']=='add']
        stores = sorted((event for event in events if event['kind']=='store'),key=lambda event:event['edge'])
        counts = Counter(event['edge'] for event in products)
        reference = output['reference']
        # A recurrent accumulator may hold partials and later the final output
        # at the same address. Excluding the final output address would erase
        # exactly the storage distinction this trace is meant to expose.
        partials = {(event['destination']['bank'],event['destination']['addr']):event['destination']
                    for event in stores if len(set(event['product_events']))<4}
        stored_sources = {event['source'].get('event') for event in stores}
        combinational_partials = [event for event in combinations
            if event['combines_products'] and len(set(event['product_events']))<4 and event['id'] not in stored_sources]
        issue_groups = [{'edge':edge,'k':sorted(event['k'] for event in products if event['edge']==edge)}
                        for edge in sorted(counts)]
        output_summaries.append({key:output[key] for key in ('output_index','row','column','reduction_shape')} | {
            'product_issue_order_k':[event['k'] for event in products], 'product_events':products,
            'product_issue_groups':issue_groups,
            'combination_events':combinations,'stores':stores,'partial_sum_registers':list(partials.values()),
            'combinational_partial_sums':combinational_partials,
            'final_output_register':location(reference), 'first_product_edge':min(event['edge'] for event in products),
            'final_store_edge':max(event['edge'] for event in stores),
            'peak_useful_multipliers_for_output':max(counts.values()),
            'peak_global_multipliers_at_output_product_edges':max(cycles[event['cycle']]['useful_multiplier_count'] for event in products),
            'parallel_product_edges':sorted(edge for edge,count in counts.items() if count>1),
            'observed_output':number(published[0],f"c{output['output_index']}_after")})
    products = [event for event in observed.values() if event['kind']=='mul']
    additions = [event for event in observed.values() if event['kind']=='add']
    capacity = sum(unit['kind']=='mul' for unit in units.values())
    histogram = Counter(row['useful_multiplier_count'] for row in cycles)
    aggregate = {'useful_multiply_events':len(products), 'peak_useful_multipliers':max(histogram,default=0),
        'concurrent_multiply_histogram':dict(sorted(histogram.items())), 'compute_cycles':len(cycles),
        'cycles_with_parallel_multipliers':sum(row['useful_multiplier_count']>1 for row in cycles),
        'cycles_without_multiplication':histogram.get(0,0),'allocated_multipliers':capacity,
        'unused_multiplier_slot_cycles':capacity*len(cycles)-len(products),
        'observed_add_events':len(additions),
        'product_combining_add_events':sum(event['combines_products'] for event in additions),
        'zero_seed_add_events':sum(event['zero_seed_add'] for event in additions),
        'cycles_with_read_port_saturation':sum(bool(row['read_ports_saturated']) for row in cycles),
        'cycles_with_write_port_saturation':sum(bool(row['write_ports_saturated']) for row in cycles),
        'observed_latency_cycles':number(published[0],'edge'),
        'reduction_shape_counts':dict(Counter(output['reduction_shape'] for output in output_summaries)),
        'contention_scope':'Port use/saturation and unused arithmetic slots are observable from issued bindings plus actualPC. A static schedule has no internal request queue: waiting due to contention is not inferred.'}
    if len(products)!=64 or aggregate['product_combining_add_events']!=48:
        raise ValueError('Full4x4 trace must contain64 distinct products and48 product-combining adds')
    return {'version':VERSION,'events':list(observed.values()),'cycles':cycles,
        'per_output_summary':output_summaries,'aggregate':aggregate,
        'observed_outputs':[number(published[0],f'c{i}_after') for i in range(16)],
        'numeric_source':'Actual simulator CSV pre-edge unit inputs/results and register pre/post values only; no graph arithmetic fills missing observations.',
        'parallelism_scope':'Useful multiplication issue counts are qualified by sampled busy/PC and output ancestry. Same-cycle dependent mul→add is explicitly distinguished from independent unit pairs; neither output nonzero nor signal toggling defines activity.'}


def run_parallel_witness(graph, compiled, directory, *, tool_root=None, max_edges=1024):
    directory = Path(directory).resolve()
    observation = prepare_parallel_observation(graph)
    tb,columns,bindings = _testbench(graph,compiled,observation,max_edges)
    _freeze(directory/'witness_tb.sv',tb)
    _freeze(directory/'inputs.json',json.dumps(dense_witness(),indent=2,sort_keys=True)+'\n')
    _freeze(directory/'probe-audit.json',json.dumps(observation,indent=2,sort_keys=True)+'\n')
    simulation = simulate_iverilog([*compiled['rtl_files'],directory/'witness_tb.sv'],
        'parallel_witness_tb',directory/'simulation',expected_marker='PARALLEL_WITNESS_PASS',timeout=120,tool_root=tool_root)
    runtime = Path(simulation['log_path']).read_text().rsplit('COMMAND ',1)[-1].partition('\n')[2]
    rows = []
    for line in runtime.splitlines():
        if not line.startswith('PARTRACE,'): continue
        values = line.removeprefix('PARTRACE,').split(',')
        if len(values)!=len(columns):
            raise ValueError('Simulator trace row has wrong column count')
        rows.append({key:int(value) if re.fullmatch(r'-?\d+',value) else value for key,value in zip(columns,values)})
    csv_text = io.StringIO()
    writer = csv.DictWriter(csv_text,fieldnames=columns)
    writer.writeheader();writer.writerows(rows)
    (directory/'trace.csv').write_text(csv_text.getvalue())
    status = ('pass' if simulation['simulation_passed'] else 'mismatch' if 'PARALLEL_WITNESS_MISMATCH' in runtime
              else 'timeout' if 'PARALLEL_WITNESS_TIMEOUT' in runtime else 'tool_error')
    result = {'version':VERSION,'status':'pass' if status=='pass' else 'fail',
        'failure_kind':None if status=='pass' else status,'simulation':simulation,'csv':str(directory/'trace.csv'),
        'summary_path':str(directory/'summary.json'),
        'csv_sha256':hashlib.sha256(csv_text.getvalue().encode()).hexdigest(), 'rows':rows,'probe_bindings':bindings,
        'graph_body_sha256':observation['graph_body_sha256'],'expected_outputs':dense_witness()['expected'],
        'sampling':'At each edge: unit inputs/results and bank pre-state before NBA; all bank post-state and output values1ns later. Edge0 accepts the input.',
        'formal_proof':False,'scope':'One dense functional witness for actual organization; broader correctness is evaluated separately.'}
    if status in ('pass','mismatch'):
        result.update(summarize_parallel_trace(graph,compiled,observation,rows,directory/'trace.csv'))
    (directory/'result.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    (directory/'summary.json').write_text(json.dumps({key:value for key,value in result.items() if key!='rows'},indent=2,sort_keys=True)+'\n')
    return result
