"""Render the datapath decision from retained simulation and synthesis evidence.

This module launches no compiler, simulator, synthesis, or model-training job.
Witness tables are read from the emitted RTL's CSV traces, never evaluated from
the architecture graph or filled with the expected witness sequence.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def _value(value):
    return "unavailable" if value is None else str(value)


def _table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join("---" for _ in headers) + " |",
                      *("| " + " | ".join(_value(item).replace("|", "\\|") for item in row) + " |" for row in rows)])


def _observations(run, name, mapped=False):
    directory = "mapped-witness" if mapped else "witness"
    path = run / "designs" / name / directory / "trace.csv"
    if not path.is_file():
        return []
    with path.open() as stream:
        return list(csv.DictReader(stream))


def _change(row, name):
    return f"{row.get(name+'_before', '?')} → {row.get(name+'_after', '?')}"


def _combination(row, name):
    keys = [name + suffix for suffix in ("_a_before", "_b_before", "_y_before")]
    return f"{row.get(keys[0], '?')} + {row.get(keys[1], '?')} → {row.get(keys[2], '?')}"


def _trace_table(run, name):
    rows = _observations(run, name)
    if not rows:
        return "No observed RTL trace was retained for this design."
    if name == "A":
        headers = ["Edge / pc", "Product wire", "Adder inputs → wire", "Running register", "out_valid", "C00 port"]
        values = [[f"{r.get('edge')} / {r.get('pc_before')}", r.get("product_y_before"),
                   _combination(r, "sum"), _change(r, "running"), r.get("out_valid_after"), r.get("c00_after")] for r in rows]
    elif name == "B":
        headers = ["Edge / pc", "Product wires 0–3", "pair01 wire", "pair23 wire", "Merge wire", "Dot register", "out_valid / C00"]
        values = [[f"{r.get('edge')} / {r.get('pc_before')}", ", ".join(r.get(f"product{k}_y_before", "?") for k in range(4)),
                   r.get("pair01_y_before"), r.get("pair23_y_before"), r.get("merge_y_before"),
                   _change(r, "dot"), f"{r.get('out_valid_after')} / {r.get('c00_after')}"] for r in rows]
    else:
        headers = ["Edge / pc", "Product wire", "Adder inputs → wire", "Even register", "Odd register", "Merged register", "out_valid / C00"]
        values = [[f"{r.get('edge')} / {r.get('pc_before')}", r.get("product_y_before"),
                   _combination(r, "accumulate_or_merge"), _change(r, "even"), _change(r, "odd"),
                   _change(r, "merged"), f"{r.get('out_valid_after')} / {r.get('c00_after')}"] for r in rows]
    return _table(headers, values)


def _first_failure(summary):
    if summary.get("first_failure"):
        return summary["first_failure"]
    for name, row in summary.get("designs", {}).items():
        for stage in ("verification", "witness", "synthesis", "mapped_verification", "mapped_witness", "mapped_dependencies"):
            result = row.get(stage, {})
            if result.get("status") not in (None, "pass", "complete"):
                return {"design": name, "stage": stage, "detail": result.get("failure") or result.get("error") or result.get("status")}
    for name, row in summary.get("controls", {}).items():
        if row.get("status") != "pass":
            return {"control": name, "status": row.get("status", "missing")}
    return None


def write_report(run, summary):
    """Write a self-contained decision, including failed/incomplete outcomes."""
    run = Path(run).resolve()
    run.mkdir(parents=True, exist_ok=True)
    designs, controls = summary.get("designs", {}), summary.get("controls", {})
    verdicts = summary.get("verdicts", {})
    verdict_rows = [[label, verdicts.get(key, "unavailable")] for key, label in (
        ("source_fidelity", "Source fidelity"), ("functional_correctness", "Functional correctness"),
        ("compiler_fidelity", "Compiler fidelity"), ("active_reorganization", "Active reorganization"))]
    metrics = []
    for name in ("A", "B", "C"):
        row = designs.get(name, {})
        verification = row.get("verification", {})
        synthesis = row.get("synthesis", {})
        measured = synthesis.get("metrics", {})
        latency = verification.get("metrics", {}).get("latency_cycles_min")
        metrics.append([name, row.get("status", "not run"), verification.get("test_case_count"),
            verification.get("metrics", {}).get("completed_transactions"), latency,
            measured.get("cell_count"), measured.get("flip_flop_cell_count"), measured.get("latch_cell_count"),
            measured.get("cell_area_library_units")])
    evidence_rows = [[name, f"[Graph](architectures/{name}.json)",
        f"[Emitted RTL](designs/{name}/compiled/architecture.sv)",
        f"[RTL trace](designs/{name}/witness/trace.csv)",
        f"[Mapped trace](designs/{name}/mapped-witness/trace.csv)",
        f"[Synthesis log](designs/{name}/synthesis/tool.log)",
        f"[Mapped dependencies](designs/{name}/mapped-dependencies.json)"] for name in ("A", "B", "C")]
    first_failure = _first_failure(summary)
    failure_text = ("No unexpected failing case was observed in the completed gate." if summary.get("status") == "pass" and first_failure is None
                    else "First failing or incomplete case: `" + json.dumps(first_failure or {"status": summary.get("status", "incomplete")}, sort_keys=True) + "`.")
    original_source = summary.get("sources", {}).get("source_probe", {})
    negative = controls.get("bypass_odd", {})
    negative_trace = negative.get("witness", {})
    dependency_rows = []
    for name in ("A", "B", "C"):
        dependency = designs.get(name, {}).get("mapped_dependencies", {})
        checks = dependency.get("checks", [])
        dependency_rows.append([name, dependency.get("status", "not run"),
            f"{sum(check.get('pass') is True for check in checks)} / {len(checks)}",
            designs.get(name, {}).get("mapped_witness", {}).get("status", "not run"),
            designs.get(name, {}).get("mapped_verification", {}).get("status", "not run")])
    tests_path = run / "audit/tests.json"
    tests = json.loads(tests_path.read_text()) if tests_path.is_file() else {}
    test_text = tests.get("summary", "Test-suite summary has not yet been attached; see the retained gate checks above.")
    a_rows, c_rows = _observations(run, "A"), _observations(run, "C")
    running = [r.get("running_after") for r in a_rows if r.get("running_after") != r.get("running_before")]
    even = [r.get("even_after") for r in c_rows if r.get("even_after") != r.get("even_before")]
    odd = [r.get("odd_after") for r in c_rows if r.get("odd_after") != r.get("odd_before")]
    merged = [r.get("merged_after") for r in c_rows if r.get("merged_after") != r.get("merged_before")]
    path = run / "decision.md"
    text = f"""# Monolith datapath reorganization gate

**Overall verdict: {summary.get('status', 'incomplete')}.** This gate tests whether a useful architecture change survives a programmatic rewrite and one unchanged compiler. It does not test training, corpus scaling, benchmark optimization or neural discovery. {failure_text}

{_table(['Verdict', 'Result'], verdict_rows)}

Source fidelity is deliberately bounded: A retains Gemmini's local output-stationary MAC feedback; B retains SNAX's combinational four-product reduction before storage. The original Gemmini accelerator was inspected, **not** reproduced. Ping-pong preload/propagation, mesh transport and full-system behavior are omitted. SNAX's original Tile was separately elaborated at four lanes and passed {_value(original_source.get('dot_vectors'))} independent dot tests. Configuration, widths, reset/interface changes, licenses and source pins are in [source-fidelity.md](source-fidelity.md) and [source-references.json](source-references.json).

## What the rewrite changed

Design C is generated by reading [A's architecture file](architectures/A.json), recognizing each output's local recurrence, redirecting even-K and odd-K products into separate registers, and appending a merge into the original result register. [Rewrite audit](rewrite.json) records the state, route and schedule changes. C's RTL is emitted by the same primitive-based backend; no complete accelerator template or hand-written C RTL is selected. The compiler's identical hash is checked for all three designs: **{summary.get('unchanged_compiler', 'unavailable')}**.

All three graph schedules specify four useful multiplications per output / {_value(summary.get('multiplications_per_matrix'))} per matrix. A→C preserves the product events: **{summary.get('multiply_events_preserved', 'unavailable')}**. Existing arithmetic units are reused; two independent partial-sum registers per output and a later merge edge replace the single recurrence. C is an **experimental generated candidate**, excluded from training and not a neural discovery.

## Functional and resource measurements

All designs use signed INT8 inputs, signed INT32 results, zero initial sums, no bias/saturation, the same row-major input layout, synchronous reset-abort behavior and ready/valid matrix interface. Expected outputs come from an independent Python integer reference, not a compiler interpreter. Tests include zero, identity, signed extremes, seeded random matrices, consecutive transactions, blocked output, reset during work/output, and bounded completion.

{_table(['Design', 'Status', 'Vectors', 'Completed transactions', 'Observed cycles', 'Mapped cells', 'FF cells', 'Latch cells', 'Mapped area'], metrics)}

Cycles run from the accepted input edge to first output-valid edge and include common boundary storage. Resource counts use identical Yosys/ABC settings and the pinned Nangate45 library; all input, partial-sum, output and controller storage is included. Area is a library estimate, not silicon area. **No speed ranking follows from the cycle counts:** timing closure, physical layout and a common achieved clock are not established here. [Protocol](protocol.json) freezes the settings. Functional evidence is finite RTL simulation, **not formal sequential proof**.

## Required witness from running RTL

A's first row is `[1,2,3,4]`, B's first column `[5,6,7,8]`; the independent answer is 70. The tables below are loaded from simulator-produced CSV files. Arithmetic wires and register pre-state are sampled before the edge's nonblocking updates; register post-state and output-valid are sampled after them. Edge 0 accepts the matrix. The final edge snapshots the result; inactive arithmetic wires on acceptance/publication edges are not additional consumed products.

**A: one local running register.**

{_trace_table(run, 'A')}

**B: products combine before storage.** The grouping shown is the emitted hardware's pair01 and pair23 wires feeding its merge. This follows the locally emitted original SNAX Tile grouping; the original-source pair23 expression probe is separately labeled in its source record. Only the complete dot is stored in B's result register.

{_trace_table(run, 'B')}

**C: separate even and odd sums, followed by a merge.**

{_trace_table(run, 'C')}

## Active-use controls and synthesis preservation

Consistent renaming remains the same active architecture: **{controls.get('renamed', {}).get('same_active_architecture', 'unavailable')}**. Adding an unused unit also remains the same: **{controls.get('unused_unit', {}).get('same_active_architecture', 'unavailable')}**. Exact execution-graph comparison distinguishes A/B/C: `{json.dumps(summary.get('distinct_active_organizations', {}), sort_keys=True)}`. These controls are independently compiled and functionally tested.

Bypassing C's odd partial sum still compiles and produces **{_value(negative_trace.get('observed_output'))}**, against expected **{_value(negative_trace.get('expected_output'))}**. Detection verdict: **{negative.get('status', 'unavailable')}**. The [failing trace](controls/bypass_odd/witness/trace.csv), [faulty graph](controls/bypass_odd/compiled/graph.json), [RTL](controls/bypass_odd/compiled/architecture.sv) and [verification log](controls/bypass_odd/verification/simulation/tool.log) are retained. Thus the extra branch must contribute numerically; its mere presence is not the evidence.

{_table(['Design', 'Dependency inspection', 'Checks passed', 'Mapped witness', 'Mapped functional test'], dependency_rows)}

The inspection follows actual mapped FF outputs and their combinational D-input cones. For C it checks separate even/odd storage, recurrence, and both branches feeding the merged result; for B it checks direct input-register-to-result-register dependencies without intervening sum storage. State outside declared banks and common boundary/controller registers is checked explicitly. No `keep`/`dont_touch` attributes are added. Structural cones alone do not prove a sensitized arithmetic dependency: post-mapping traces, independent output verification and the numerical bypass control provide complementary evidence. Names and adder groupings may be optimized or reassociated; missing combinational names are not reconstructed. These checks establish the preserved register dependencies, not the exact B adder-tree grouping after ABC. Any failed preservation check above is a separate failed gate, not silently treated as source equivalence.

## Artifacts and reproduction

{_table(['Design', 'Architecture', 'RTL', 'Observed trace', 'Mapped trace', 'Synthesis', 'Dependencies'], evidence_rows)}

From `/Users/timon/Documents/ChatGPT/Monolith`, one command reproduces or hash-checks/reuses the entire gate:

```bash
.venv/bin/python -m monolith.datapath_gate
```

For a fresh result directory, append `--run-dir runs/monolith-datapath-gate-repeat`; `--source-bundle` defaults to the audited source/probe bundle in `runs/monolith-datapath-gate/`. Supplemental source-elaboration logs and the workspace-local Chisel tool installation remain dependencies in that retained reference bundle: a fresh result directory reproduces the Monolith gate, not a self-contained rebuild of the original source toolchain. Native jobs run sequentially. Changed source/code or corrupt artifacts are rejected. To regenerate only this report without EDA, run `.venv/bin/python -m monolith.datapath_report --run-dir runs/monolith-datapath-gate`.

Tests: **{test_text}**. The last gate invocation launched {_value(summary.get('new_tool_invocations'))} new native tool invocations; training invocations and added corpus families are both zero. Historical results are preserved.

## Decision

**Before and after Monolith’s rewrite, which values were combined, where were they stored, and what evidence shows the difference existed in working hardware logic?**

Before the rewrite, A's observed local accumulator changes through **{' → '.join(running) if running else 'unavailable'}** as each product combines with the prior value in that same register. After the rewrite, C's even register changes through **{' → '.join(even) if even else 'unavailable'}**, its odd register through **{' → '.join(odd) if odd else 'unavailable'}**, and its merged-result register to **{' → '.join(merged) if merged else 'unavailable'}**. These are observed CSV values, not graph-interpreter predictions. The common compiler emitted the changed storage/routes/schedule; RTL and mapped-netlist simulations, mapped register dependencies and the branch-bypass numerical failure jointly test that the difference is active. A passing verdict establishes meaningful programmatic architectural reorganization—not invention of a faster chip. If any verdict above fails, that capability remains unestablished at the first recorded failing stage.
"""
    path.write_text(text)
    return str(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path(__file__).resolve().parents[1]/"runs/monolith-datapath-gate")
    args = parser.parse_args()
    summary = json.loads((args.run_dir/"summary.json").read_text())
    print(write_report(args.run_dir, summary))


if __name__ == "__main__":
    main()
