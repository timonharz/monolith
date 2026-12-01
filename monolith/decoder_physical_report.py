"""Report all frozen implementation results without running tools or proposals.

Tables and figures read the saved native evaluation and RTL trace records.
Missing or unqualified measurements stay missing; no period is inferred from
the cycle count, and no failed design receives an execution-time estimate.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import os
from pathlib import Path


METHOD_ORDER = {'sequential': 0, 'trained': 1, 'untrained': 2, 'uniform': 3}
CHAIN = 'A(A(A(P,P),P),P)'
BALANCED = 'A(A(P,P),A(P,P))'
SHAPE_LABELS = {CHAIN: 'chain', BALANCED: 'balanced'}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def _csv(path, rows):
    if not rows:
        Path(path).write_text('')
        return
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows({key: json.dumps(value, sort_keys=True, separators=(',', ':'))
                     if isinstance(value, (dict, list)) else value for key,value in row.items()} for row in rows)
    Path(path).write_text(stream.getvalue())


def _location(value):
    if isinstance(value, str):
        return value
    if not isinstance(value, dict):
        return str(value)
    if value.get('rtl_register'):
        return value['rtl_register']
    if value.get('location'):
        return value['location']
    if 'bank' in value and 'addr' in value:
        return f"{value['bank']}[{value['addr']}]"
    return json.dumps(value, sort_keys=True)


def _number(value, digits=3):
    return '—' if value is None else f'{value:,.{digits}f}' if isinstance(value,float) else str(value)


def _range(values):
    values = [value for value in values if value is not None]
    if not values:
        return '—'
    return str(min(values)) if min(values) == max(values) else f'{min(values)}–{max(values)}'


def _link(label, path):
    return f'[{label}]({Path(path).resolve()})' if path else label


def _failure_reason(row):
    return '; '.join(item.get('message') or item.get('reason') or item.get('code') or str(item)
                     for item in row.get('timing_failure_reasons', []))


def _worst_violations(root, identifier):
    path=root/'report-evidence'/identifier/'violations.json'
    if not path.exists():
        return []
    evidence=json.loads(path.read_text())
    result=[]
    groups=defaultdict(list)
    for row in evidence['violations']:
        groups[(row['type'],row.get('unit'))].append(row)
    for key,rows in sorted(groups.items(),key=lambda item:str(item[0])):
        measured=[row for row in rows if isinstance(row.get('slack'),(int,float))]
        if not measured:continue
        row=min(measured,key=lambda item:item['slack'])
        result.append({**{field:row.get(field) for field in ('type','pin','actual','required','slack','unit')},
            'mapped_cell_type':row.get('mapped_pin',{}).get('cell_type'), 'evidence':str(path)})
    return result


def _output_rows(identifier, method, seed, trace):
    output = trace.get('per_output_summary', trace.get('outputs', trace.get('aggregate', {}).get('per_output_summary', [])))
    rows = []
    for item in output:
        products = item.get('product_events', [])
        groups = defaultdict(list)
        for event in products:
            groups[event['edge']].append(event.get('k'))
        partials = sorted({_location(value) for value in item.get('partial_sum_registers', [])})
        store_events = []
        one_term_locations, multi_term_locations = set(), set()
        for event in item.get('stores', []):
            location = _location(event.get('destination', event.get('location')))
            term_count = len(event.get('product_events', []))
            if method == 'sequential' and 'k' in event:
                term_count = event['k'] + 1
            elif method == 'sequential' and location == _location(item.get('final_output_register')):
                term_count = len(products)
            if term_count == 1:
                one_term_locations.add(location)
            elif 1 < term_count < 4:
                multi_term_locations.add(location)
            store_events.append({'edge': event['edge'],
                'location': location, 'product_term_count': term_count or None,
                'before': event.get('observed_before'),
                'after': event.get('observed_after', event.get('observed_value')),
                'source_event': event.get('source', {}).get('event')})
        rows.append({'design': identifier, 'method': method, 'seed': seed,
            'output_index': item['output_index'], 'row': item['row'], 'column': item['column'],
            'reduction_shape': SHAPE_LABELS.get(item['reduction_shape'], item['reduction_shape']),
            'shape_signature': item['reduction_shape'],
            'peak_multipliers_for_this_output': item.get('peak_useful_multipliers_for_output'),
            'peak_global_multipliers_at_product_edges': item.get('peak_global_multipliers_at_output_product_edges', 1 if method == 'sequential' else None),
            'distinct_multiplier_units_used': len({event['unit'] for event in products}),
            'multiplier_units': sorted({event['unit'] for event in products}),
            'product_issue_order_k': item.get('product_issue_order_k'),
            'product_issue_groups': [{'edge': edge, 'k': values} for edge,values in sorted(groups.items())],
            'partial_sum_slot_count': len(partials), 'partial_sum_registers': partials,
            'one_term_intermediate_slots': sorted(one_term_locations),
            'multi_product_partial_sum_slots': sorted(multi_term_locations),
            'multi_product_partial_sum_slot_count': len(multi_term_locations),
            'combinational_partial_count': len(item.get('combinational_partial_sums', [])),
            'first_product_edge': item.get('first_product_edge'), 'final_store_edge': item.get('final_store_edge'),
            'final_output_register': _location(item.get('final_output_register')),
            'observed_output': item.get('observed_output', store_events[-1]['after'] if store_events else None),
            'observed_stores': store_events, 'trace_csv': trace.get('csv'),
            'trace_summary': trace.get('summary_path')})
    return rows


def _cycles(trace, method):
    # Only the actual compute/store window is plotted. Interface overhead is
    # blank rather than being invented as zero-issue observations.
    rows = trace.get('cycles', [])
    if method == 'sequential':
        rows = [row for row in rows if row.get('source_state') in (2, 3)]
    return [{**row, 'observed_useful_multiplier_count': row.get('useful_multiplier_count', row.get('useful_multipliers'))}
            for row in rows]


def _parallel_example(record):
    trace, method = record.get('trace', {}), record['method']
    cycles = _cycles(trace, method)
    if not cycles:
        return None
    selected = max(cycles, key=lambda row: (row['observed_useful_multiplier_count'],
        len(row.get('independent_unit_pairs', [])), -row['edge']))
    events = [event for event in trace.get('events', []) if event['edge'] == selected['edge']]
    return {'design': record['id'], 'edge': selected['edge'],
        'useful_multipliers': selected['observed_useful_multiplier_count'],
        'independent_unit_pairs': selected.get('independent_unit_pairs', []),
        'dependent_unit_pairs': selected.get('combinational_dependency_pairs', selected.get('same_cycle_dependencies', [])),
        'events': events, 'trace_csv': trace.get('csv'),
        'selection': 'Earliest edge with peak useful multiplier count, then greatest independent-pair count; not a performance winner.'}


def _heatmap(root, records):
    import numpy as np
    os.environ.setdefault('MPLCONFIGDIR', str(root / 'report-assets/matplotlib-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap

    observed = [_cycles(record.get('trace', {}), record['method']) for record in records]
    last = max((row['edge'] for cycles in observed for row in cycles), default=0)
    peak = max((row['observed_useful_multiplier_count'] for cycles in observed for row in cycles), default=1)
    values = np.full((len(records), last+1), np.nan)
    evidence = []
    for index,(record,cycles) in enumerate(zip(records, observed)):
        for row in cycles:
            value = row['observed_useful_multiplier_count']
            if type(value) is not int or value < 0:
                raise ValueError('Heatmap needs an actual integer issue count')
            values[index, row['edge']] = value
            evidence.append({'design': record['id'], 'edge': row['edge'], 'useful_multiplier_count': value,
                             'trace_csv': record.get('trace', {}).get('csv')})
    palette = ['#e5e8ec','#b8dce4','#61b0c1','#257e96','#125468','#0a3547','#062430','#041820','#020e15']
    colors = ListedColormap(palette[:peak+1] if peak < len(palette) else plt.get_cmap('Blues',peak+1)(range(peak+1)))
    colors.set_bad('#ffffff')
    figure, ax = plt.subplots(figsize=(14.5, 10.2))
    figure.set_facecolor('white')
    image = ax.imshow(np.ma.masked_invalid(values), cmap=colors, norm=BoundaryNorm(np.arange(-.5,peak+1.5),colors.N),
                      interpolation='none', aspect='auto', origin='upper')
    labels = [record['id'].replace('/', ' · ') for record in records]
    ax.set_yticks(range(len(labels)), labels=labels, fontsize=9.3)
    ax.set_xticks(range(0,last+1,5))
    ax.tick_params(axis='x', labelsize=9, length=3)
    ax.tick_params(axis='y', length=0, pad=8)
    for boundary in (.5,8.5,16.5):
        if boundary < len(records)-.5:
            ax.axhline(boundary,color='white',linewidth=2)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel('RTL clock edge relative to accepted input (edge 0)',fontsize=10,labelpad=12)
    ax.set_title('Useful scalar multiplications issued per clock edge',loc='left',fontsize=17,pad=25,weight='semibold')
    bar=figure.colorbar(image,ax=ax,orientation='horizontal',fraction=.04,pad=.08,aspect=45,ticks=range(peak+1))
    bar.set_label('Useful multipliers at one edge · counted from sampled control and contributing RTL operations',fontsize=10,labelpad=8)
    bar.outline.set_visible(False)
    figure.text(.14,.025,'White = outside the observed compute/store window. Gray = observed zero multiplication issue.\nThe same dense signed input was used for every design; this chart does not imply timing closure.',fontsize=9,color='#44505d')
    figure.subplots_adjust(left=.17,right=.98,top=.91,bottom=.16)
    assets=root/'report-assets'
    assets.mkdir(exist_ok=True)
    figure.savefig(assets/'multiplier-occupancy.png',dpi=180,facecolor='white')
    figure.savefig(assets/'multiplier-occupancy.svg',facecolor='white')
    plt.close(figure)
    _csv(assets/'multiplier-occupancy-data.csv',evidence)
    return {'png':str(assets/'multiplier-occupancy.png'),'svg':str(assets/'multiplier-occupancy.svg'),
            'data_csv':str(assets/'multiplier-occupancy-data.csv'),'plotted_rows':len(records),
            'observed_cells':len(evidence),'max_edge':last,'maximum_useful_multipliers':peak}


def report(root):
    root=Path(root).resolve()
    protocol=json.loads((root/'protocol.json').read_text())
    completed=json.loads((root/'summary.json').read_text())
    if completed.get('status') != 'complete' or completed.get('design_count') != 25 or len(completed.get('results',[])) != 25:
        raise ValueError('Report requires all 25 completed evaluation records; no partial or winner-only report')
    if _sha(root/'protocol.json') != (root/'protocol.sha256').read_text().strip():
        raise ValueError('Frozen protocol changed')
    records=[]
    for design in protocol['designs']:
        path=root/'designs'/design['id']/'evaluation.json'
        record=json.loads(path.read_text())
        for name,digest in record['artifact_sha256'].items():
            if _sha(path.parent/name) != digest:
                raise ValueError(f'Native evaluation evidence changed: {path.parent/name}')
        saved=next(row for row in completed['results'] if row['id']==design['id'])
        if record['summary'] != saved:
            raise ValueError('Campaign summary differs from per-design record')
        estimate=saved['estimated_execution_time_ns']
        if estimate is not None and not (saved['timing_pass'] is True and saved['functional_pass'] is True and saved['cycle_measurements_agree'] is True):
            raise ValueError('An unqualified design has an execution-time estimate')
        if estimate is not None and estimate != saved['cycles_per_transaction']*protocol['fixed_clock_period_ns']:
            raise ValueError('Execution-time estimate does not use the common frozen period')
        records.append(record)
    records.sort(key=lambda item:(METHOD_ORDER[item['method']],item.get('attempt') or 0))
    if Counter(row['method'] for row in records) != {'sequential':1,'trained':8,'untrained':8,'uniform':8}:
        raise ValueError('All eight candidates from each sampler and one sequential reference are required')
    design_rows,output_rows,examples=[],[],[]
    for record in records:
        summary,trace=record['summary'],record.get('trace',{})
        aggregate=trace.get('aggregate',{}) if trace.get('status')=='pass' else {}
        detail=_output_rows(record['id'],record['method'],record.get('seed'),trace) if trace.get('status')=='pass' else []
        output_rows.extend(detail)
        shape_groups={shape:[row for row in detail if row['reduction_shape']==shape] for shape in ('chain','balanced')}
        design_rows.append({**summary,'timing_status_label':'PASS' if summary['timing_pass'] is True else 'FAIL' if summary['timing_pass'] is False else 'UNKNOWN',
            'exact_timing_failure_reason':_failure_reason(summary),
            'worst_violations_by_type':_worst_violations(root,record['id']),
            'allocated_multipliers':aggregate.get('allocated_multipliers'),
            'peak_useful_multipliers':aggregate.get('peak_useful_multipliers'),
            'compute_store_cycles':aggregate.get('compute_cycles'),
            'parallel_multiplication_cycles':aggregate.get('cycles_with_parallel_multipliers'),
            'zero_multiplication_cycles':aggregate.get('cycles_without_multiplication'),
            'useful_multiply_events':aggregate.get('useful_multiply_events'),
            'concurrent_multiply_histogram':aggregate.get('concurrent_multiply_histogram'),
            'trace_csv':trace.get('csv'),'trace_summary':trace.get('summary_path'),
            'chain_peak_multipliers_per_output':_range([row['peak_multipliers_for_this_output'] for row in shape_groups['chain']]),
            'balanced_peak_multipliers_per_output':_range([row['peak_multipliers_for_this_output'] for row in shape_groups['balanced']]),
            'chain_partial_sum_slot_count':_range([row['partial_sum_slot_count'] for row in shape_groups['chain']]),
            'balanced_partial_sum_slot_count':_range([row['partial_sum_slot_count'] for row in shape_groups['balanced']])})
        example=_parallel_example(record)
        if example:examples.append(example)
    if all(record.get('trace',{}).get('status')=='pass' for record in records) and len(output_rows)!=400:
        raise ValueError('Passing traces must provide exactly 400 output records')
    output_rows.sort(key=lambda row:({'chain':0,'balanced':1}.get(row['reduction_shape'],2),
        METHOD_ORDER[row['method']],row['design'],row['output_index']))
    shape_rows=[]
    for method in METHOD_ORDER:
        for shape in ('chain','balanced'):
            rows=[row for row in output_rows if row['method']==method and row['reduction_shape']==shape]
            if rows:
                shape_rows.append({'method':method,'shape':shape,'outputs':len(rows),
                    'peak_multipliers_per_output':_range([row['peak_multipliers_for_this_output'] for row in rows]),
                    'distinct_multiplier_units_per_output':_range([row['distinct_multiplier_units_used'] for row in rows]),
                    'partial_sum_slots_per_output':_range([row['partial_sum_slot_count'] for row in rows]),
                    'outputs_with_parallel_products':sum(row['peak_multipliers_for_this_output']>1 for row in rows),
                    'outputs_with_combinational_partials':sum(row['combinational_partial_count']>0 for row in rows)})
    _write(root/'all-designs.json',design_rows);_csv(root/'all-designs.csv',design_rows)
    _write(root/'per-output-storage.json',output_rows);_csv(root/'per-output-storage.csv',output_rows)
    _write(root/'parallel-examples.json',examples);_csv(root/'within-shape-comparison.csv',shape_rows)
    figure=_heatmap(root,records)
    methods={method:{'designs':sum(row['method']==method for row in design_rows),
        'functional_pass':sum(row['method']==method and row['functional_pass'] for row in design_rows),
        'timing_pass':sum(row['method']==method and row['timing_pass'] is True for row in design_rows),
        'timing_fail':sum(row['method']==method and row['timing_pass'] is False for row in design_rows),
        'timing_unknown':sum(row['method']==method and row['timing_pass'] is None for row in design_rows),
        'area_pass':sum(row['method']==method and row['area_pass'] is True for row in design_rows),
        'eligible':sum(row['method']==method and row['eligible_under_all_constraints'] for row in design_rows)} for method in METHOD_ORDER}
    report_summary={'status':'complete','designs':25,'output_traces':len(output_rows),'method_counts':methods,
        'figures':figure,'timing_target_ns':protocol['fixed_clock_period_ns'],'area_cap':protocol['mapped_area_cap'],
        'execution_time_gate':'Only saved fixed-target timing pass plus RTL/mapped functional pass and agreeing observed cycle counts.',
        'no_winner_filtering':True,'main_campaign_used_as_evaluation_cache':False}
    _write(root/'report-summary.json',report_summary)
    lines=['# Frozen decoder candidates under one implementation budget','',
        f"All 24 candidates and the sequential reference were evaluated at a fixed **{protocol['fixed_clock_period_ns']:g} ns** clock and **{protocol['mapped_area_cap']:,.0f}** Nangate45 summed-cell-area cap. There was no post-freeze repair or replacement. This experiment has its own frozen inputs, runtime and native caches, separate from the main 90-candidate campaign.",'',
        f"Source and mapped RTL correctness both pass for {sum(row['functional_pass'] for row in design_rows)}/25 designs. Fixed-target timing passes for {sum(row['timing_pass'] is True for row in design_rows)}/25; {sum(row['timing_pass'] is None for row in design_rows)} results remain unknown. {sum(row['eligible_under_all_constraints'] for row in design_rows)}/25 satisfy correctness, timing and area together.",'',
        '| Sampler | Designs | Functional pass | Timing pass / fail / unknown | Area pass | All constraints eligible |',
        '|---|---:|---:|---:|---:|---:|']
    for method,counts in methods.items():
        lines.append(f"| {method} | {counts['designs']} | {counts['functional_pass']} | {counts['timing_pass']} / {counts['timing_fail']} / {counts['timing_unknown']} | {counts['area_pass']} | {counts['eligible']} |")
    lines+=['','Counts include every frozen proposal, with no winner selection or retries. Functional pass requires both source and mapped RTL correctness; eligibility additionally requires timing, area and agreeing observed cycle counts. This is an implementation/integration comparison of 24 fixed samples under a bounded legal-composition grammar that already enforces the matrix-multiplication arithmetic. Correctness does not establish learned matrix multiplication or generalization, and eight proposals per sampler do not establish training superiority.','',
        '| Design | Seed | RTL / mapped correctness | Timing | Mapped area | Area cap | Latency / interval cycles | Estimated execution ns |',
        '|---|---:|---|---|---:|---|---:|---:|']
    for row in design_rows:
        label=_link(row['id'],row['evidence']['record'])
        lines.append(f"| {label} | {row['seed'] if row['seed'] is not None else '—'} | {row['rtl_verification_status']} / {row['mapped_verification_status']} | {row['timing_status_label']} | {_number(row['mapped_area'])} | {'PASS' if row['area_pass'] is True else 'FAIL' if row['area_pass'] is False else 'UNKNOWN'} | {_number(row['cycles_per_transaction'])} / {_number(row['initiation_interval_cycles'])} | {_number(row['estimated_execution_time_ns'],1)} |")
    lines+=['','Latency is accepted input→first valid output, including the complete adapter. Interval is observed output-to-output spacing with continuous input-valid and output-ready. The table uses mapped RTL measurements when available and retains source RTL measurements in the CSV. A blank execution time means timing or functional eligibility was not established; no per-design relaxed period or Fmax is substituted. Area eligibility is independent of timing.','',
        '**Exact timing failure reasons**','',
        '| Design | Outcome | Recorded reason | Full native evidence |','|---|---|---|---|']
    failures=[row for row in design_rows if row['timing_pass'] is not True]
    for row in failures:
        evidence=row['evidence']
        links=' · '.join([_link('pins, limits and slack',evidence.get('timing_failure_details')),_link('OpenSTA log',evidence.get('timing_log'))])
        extracted=root/'report-evidence'/row['id']/'violations.csv'
        if extracted.exists():
            links+=' · '+_link('violation rows',extracted)
        reason=row['exact_timing_failure_reason'].replace('|','/')
        for violation in row['worst_violations_by_type']:
            reason+=(f". Worst {violation['type']}: `{violation['pin']}` ({violation['mapped_cell_type'] or 'unmapped'}), "
                     f"actual {_number(violation['actual'],5)}, limit {_number(violation['required'],5)}, "
                     f"slack {_number(violation['slack'],5)} {violation['unit'] or ''}")
        lines.append(f"| {row['id']} | {row['timing_outcome']} | {reason} | {links} |")
    if not failures:lines.append('| All designs | pass | No fixed-target timing violation reported | Per-design records above |')
    lines+=['','FAIL identifies an observed setup/hold/electrical/clock violation. UNKNOWN identifies incomplete, unsupported, failed or timed-out tool evidence; it is never treated as a pass. If electrical limits caused early rejection, uncomputed setup/hold diagnostics remain unknown. Exact violated pins, required limits, actual values and slack are retained verbatim in each linked native report.','',
        '**What the RTL actually did**','',
        f"![Useful multiplier issue counts for all 25 designs]({figure['png']})",'',
        '| Design | Allocated / peak useful multipliers | Cycles with ≥2 useful products | Chain: peak per output / intermediate slots | Balanced: peak per output / intermediate slots |',
        '|---|---:|---:|---:|---:|']
    for row in design_rows:
        lines.append(f"| {_link(row['id'],row['trace_summary'])} | {_number(row['allocated_multipliers'])} / {_number(row['peak_useful_multipliers'])} | {_number(row['parallel_multiplication_cycles'])} | {row['chain_peak_multipliers_per_output']} / {row['chain_partial_sum_slot_count']} | {row['balanced_peak_multipliers_per_output']} / {row['balanced_partial_sum_slot_count']} |")
    lines+=['','The trace uses the same dense signed input for all 25 designs. Useful work is qualified by sampled control/PC or source FSM state and contributing output ancestry; nonzero wires or toggling alone do not establish activity. A same-cycle multiply→add inside a MAC is dependent logic, not two independent parallel operations. Allocated multipliers describe emitted RTL resources before technology mapping; the table does not claim mapped standard cells are multiplier macros.','',
        'The sequential reference reuses `dut.original.acc` for partial sums and one datapath multiplier across all 16 outputs. Candidate storage is shown as actual `bank_N[address]` locations in the output-level records. Intermediate-slot counts include individual products (one-term partials) and incomplete multi-product sums; locations that only hold the completed result are excluded. The CSV separately lists one-term slots and genuine two/three-product partial-sum slots, with product ancestry counts for each store. A slot may be reused over time, and distinct addresses in one bank are not separate banks.','',
        '| Sampler | Shape | Outputs | Peak multipliers per output | Multiplier units used per output | Intermediate slots per output | Outputs with parallel products |',
        '|---|---|---:|---:|---:|---:|---:|']
    for row in shape_rows:
        lines.append(f"| {row['method']} | {row['shape']} | {row['outputs']} | {row['peak_multipliers_per_output']} | {row['distinct_multiplier_units_per_output']} | {row['partial_sum_slots_per_output']} | {row['outputs_with_parallel_products']} |")
    matched=[row for row in output_rows if row['seed']==110100 and row['output_index']==0 and row['method']!='sequential']
    if len(matched)==3 and all(row['reduction_shape']=='balanced' for row in matched):
        lines+=['','**Matched seed 110100, C[0,0]: the same balanced shape**','',
            '| Sampler | Peak simultaneous products for C[0,0] | Peak across whole matrix | Intermediate slots / banks | Multi-product partial-sum slots | Actual intermediate registers |',
            '|---|---:|---:|---:|---:|---|']
        for row in matched:
            global_row=next(value for value in design_rows if value['id']==row['design'])
            banks={value.split('[')[0] for value in row['partial_sum_registers']}
            lines.append(f"| {row['method']} | {row['peak_multipliers_for_this_output']} | {global_row['peak_useful_multipliers']} | {row['partial_sum_slot_count']} / {len(banks)} | {row['multi_product_partial_sum_slot_count']} | `{', '.join(row['partial_sum_registers'])}` |")
        lines+=['','The trained proposal issues C[0,0] products one per edge, while the untrained and uniform proposals issue pairs at some edges. The reduction shape is identical. The actual differences here are issue overlap and placement/reuse of intermediate registers. Whole-matrix concurrency can exceed one output’s concurrency because independent outputs overlap; the per-edge operation tables identify those operations. Register-bank names are local to each emitted design.','']
    lines+=['','These rows compare implementations within each reduction shape. They do not identify a new arithmetic algorithm: a shape leaves physical unit reuse, register placement and cross-output overlap unspecified. Output observations within one candidate are correlated. The per-design table retains every proposal, while the linked details show exact operations occurring together and observed stores for chain and balanced examples from every design.','',
        '**Common assumptions and evidence**','',
        'All mapping uses the frozen Yosys/ABC toolchain, BUF_X1 driver, 5 fF output load and the same Nangate45 typical library. STA uses the common direct rising-edge ideal clock, 50% duty cycle, 0.05 ns input/clock slew, 0.2/0.05 ns max/min input delay, 0.2/0 ns output delay, 0.1 ns setup and 0.02 ns hold uncertainty, and 5K_hvratio_1_1 wireload. No retiming, candidate-specific mapping policy or clock relaxation is applied. All registers, muxes, control and I/O adapters count toward area; there is no free SRAM assumption.','',
        'The original reference has asynchronous core reset and the generated candidates have synchronous reset. Operational STA holds reset inactive and checks async controls against Liberty. Reset-transition recovery/removal, placement, extracted wiring and a physical clock tree are outside this pre-layout estimate. Clock counts do not by themselves establish hardware speed.','',
        '- '+_link('All 25 detailed measurements',root/'all-designs.csv')+' · '+_link('All 400 per-output storage/issue records',root/'per-output-storage.csv')+' · '+_link('Within-shape comparison',root/'within-shape-comparison.csv'),
        '- '+_link('Per-design observed parallel operations and storage examples',root/'trace-details.md')+' · '+_link('Machine-readable parallel examples',root/'parallel-examples.json'),
        '- '+_link('Frozen protocol',root/'protocol.json')+' · '+_link('Input hashes',root/'input-manifest.json')+' · '+_link('Complete evaluation journal',root/'attempts.jsonl'),
        '- '+_link('Occupancy chart data',figure['data_csv'])+' · '+_link('Vector figure',figure['svg']),'']
    old_comparison=Path(protocol['candidate_source'])/'comparison.md'
    if old_comparison.exists():
        lines+=['The '+_link('earlier matched-sampler comparison',old_comparison)+' retains the decoder/compiler attribution and training context. In this experiment, each frozen `inputs/<sampler>/<attempt>/` directory preserves `raw-decisions.json`, `compiler-actions.json`, the scheduled graph and emitted RTL. Compiler actions already recorded in that lineage precede this freeze; the physical evaluation adds no hardware repair or template fallback.','']
    (root/'physical-comparison.md').write_text('\n'.join(lines))
    detail_lines=['# Observed operation and storage details','',
        'These are samples from the actual dense-input RTL traces. Every design appears. The parallel edge is selected by observed multiplier concurrency, not timing or area. All output-level records remain in per-output-storage.csv.','']
    for record in records:
        identifier=record['id'];trace=record.get('trace',{})
        detail_lines+=['## '+identifier,'',_link('Full trace CSV',trace.get('csv'))+' · '+_link('Full trace summary',trace.get('summary_path')),'']
        example=next((row for row in examples if row['design']==identifier),None)
        if example:
            detail_lines += [f"At observed edge {example['edge']}, {example['useful_multipliers']} useful multiplier(s) operate. Independent unit pairs: `{json.dumps(example['independent_unit_pairs'])}`. Dependent paths: `{json.dumps(example['dependent_unit_pairs'])}`.",'',
                '| Unit | Operation | Output / K | Actual operands | Actual result |','|---|---|---|---|---:|']
            for event in example['events']:
                if event['kind'] not in ('mul','add'):continue
                detail_lines.append(f"| `{event['unit']}` | {event['kind']} | {event.get('output_index','—')} / {event.get('k','—')} | `{json.dumps(event.get('observed_operands',{}),sort_keys=True)}` | {event.get('observed_result','—')} |")
            detail_lines.append('')
        outputs=[row for row in output_rows if row['design']==identifier]
        for shape in ('chain','balanced'):
            selected=next((row for row in outputs if row['reduction_shape']==shape),None)
            if not selected:continue
            detail_lines += [f"**{shape.capitalize()} example: C[{selected['row']},{selected['column']}]**",'',
                f"Product issue groups: `{json.dumps(selected['product_issue_groups'])}`. Intermediate storage (including individual products): `{', '.join(selected['partial_sum_registers'])}`. Multi-product incomplete sums occupy `{', '.join(selected['multi_product_partial_sum_slots'])}`. Final output register: `{selected['final_output_register']}`.",'',
                '| Edge | Actual destination | Product terms | Before | After |','|---:|---|---:|---:|---:|']
            for store in selected['observed_stores']:
                detail_lines.append(f"| {store['edge']} | `{store['location']}` | {_number(store['product_term_count'])} | {_number(store['before'])} | {_number(store['after'])} |")
            detail_lines.append('')
    (root/'trace-details.md').write_text('\n'.join(detail_lines))
    return report_summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',default='runs/monolith-decoder-physical')
    args=parser.parse_args()
    print(json.dumps(report(args.run_dir),indent=2))
