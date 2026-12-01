"""Rebuild the research report from retained evidence; no EDA or model calls."""
from __future__ import annotations

import json
from pathlib import Path

from .corpus_scaling import DEFAULT_RUN, ARTIFACT_REVISION


def report(run=DEFAULT_RUN):
    run = Path(run).resolve()
    gate_dir = run/f"acceptance-{ARTIFACT_REVISION}"
    gate = json.loads((gate_dir/"summary.json").read_text())
    comparison = json.loads((run/"comparison-status.json").read_text())
    tests = json.loads((run/"audit/tests.json").read_text()) if (run/"audit/tests.json").exists() else {"summary": "pending"}
    resume = json.loads((run/"audit/resume-verification.json").read_text()) if (run/"audit/resume-verification.json").exists() else {}
    rows = []
    for name, row in gate["designs"].items():
        e = row["engineering"]
        timing = e.get("timing") or {}
        metrics = timing.get("metrics", {})
        period = metrics.get("operating_period_ns")
        fixed = e["fixed_clock_latency_ns"]
        rows.append(f"| {name} | {row['verification']['test_case_count']} | {e['latency_cycles']} | "
                    f"{e['mapped_area']:,.3f} | {period if period is not None else 'unavailable'} | "
                    f"{fixed if fixed is not None else 'not eligible'} | {timing.get('measurement_status', 'not run')} |")
    output = f"""# Monolith corpus scaling: acceptance passed; scaling remains unmeasured

The two-design representation/compiler gate **{gate['status']}ed**. Original SNAX and NVDLA datapaths compute the same matrices differently, and the new scheduled graph backend preserves that difference in functioning RTL. **No model was trained and no architecture search was run.** Only two independently reproduced development families qualify; there are no qualified sealed holdouts. This is a completed first-stage deliverable, not a completed two/four/six-family experiment.

## What was actually established

Both original sources passed the same **135 matrices / 2,160 final outputs**. SNAX additionally passed **8,640 intermediate partial sums** and 270 backpressure checks. NVDLA's original generator was rerun and produced byte-identical RTL. Sources are pinned to SNAX `12b52d5629e53bd4d6eae65bda2666543d4ea9b0` and NVDLA `1a65f1f5b48268accaa47c95f95c2601918be095`.

| Source | A/B movement | Partial sums / output |
| --- | --- | --- |
| [SNAX GemmArray → Mesh → Tile](https://github.com/KULeuven-MICAS/snax-gemm/blob/12b52d5629e53bd4d6eae65bda2666543d4ea9b0/src/main/scala/gemm/GemmArray.scala) | Declared 4×1×4 generator configuration; each K beat broadcasts A along rows and B along columns; subtraction inputs tied to zero | Sixteen stationary INT32 accumulators. K=0 replaces, K=1..3 accumulates in the same register. Each accepted beat publishes a partial result. |
| [NVDLA nv_small CMAC](https://github.com/nvdla/hw/blob/1a65f1f5b48268accaa47c95f95c2601918be095/vmod/nvdla/cmac/NV_NVDLA_CMAC_CORE_mac.v) | Four active signed INT8 lanes receive one A row/B column; other four lanes masked off | Whole combinational dot reduces before any register, then traverses three signed19 pipeline registers. No recurrent accumulator in this tested core. K=4 fits signed19 exactly; sign extension to INT32 is lossless. |

For the first common matrix, SNAX's C00 register is **−1 → −11 → 16 → −36** across four K beats. NVDLA computes **−36** combinationally, then moves that value through three pipeline registers. [The source-linked comparison](audit/first-two-comparison.md), [SNAX original RTL trace](source-tests/snax/rtl-trace.json), and [NVDLA original RTL trace](source-tests/nvdla/trace.csv) retain the operands, source lines and cycle evidence.

Each compiled organization independently passed **136 matrix vectors** (8 directed and 128 random), **275 completed transactions**, input stalls, output backpressure and two reset aborts. A separate test matches **64 actual internal register values per compiled design** to original source observations for the first common matrix. This narrower trace test is not being counted as 135-matrix trace coverage. All functional claims are finite simulation, **not formal sequential proof**.

The source-derived graphs have different live bank sharing, operand routes, recurrence and schedules: SNAX has 32 live arithmetic units / 18 banks; NVDLA has 7 / 6. Each performs 112 live arithmetic operations and 64 register writes for one matrix. Exact execution-graph isomorphism distinguishes them; names, hierarchy, dead resources and constant-disabled lanes do not create novelty. The original v0.3 fingerprint missed schedules and counted some cosmetic hierarchy, so it is not used for this gate.

The deliberate negative control switches the first SNAX product's A read to a B read in emitted RTL. It **compiles successfully and fails at cycle 9 with an incorrect output**. [Mutation](acceptance-{ARTIFACT_REVISION}/negative-control/mutation.json) and [verification log](acceptance-{ARTIFACT_REVISION}/negative-control/verification/simulation/tool.log) are retained. No retry or repair hides the failure.

## Hardware estimates under the frozen contract

All designs accept 256 input bits per transaction and publish 512 output bits, with one transaction in flight. The shared adapter adds input snapshots and a final output snapshot; NVDLA additionally needs matrix-result collection storage. Those registers, control, multiplexers and all source-derived storage are included in mapping. Latency is measured from accepted input edge to first `out_valid`, including the adapter. Source throughput in isolation is not substituted for end-to-end matrix latency.

The predeclared cap is **40,000 Nangate45 library-area units**, clock **10 ns / 100 MHz**, common Yosys/ABC constrained mapping, 5 fF loads and common OpenSTA checks. A clocked latency is admitted only if setup, hold and supported library design-rule checks close and the characterized operating period is at most 10 ns.

| Acceptance design | Distinct vectors | Observed cycles | Mapped area | Closed period estimate, ns | Latency at 100 MHz, ns | Timing status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
{chr(10).join(rows)}

These are **pre-layout tool estimates**, not silicon measurements. SNAX is eligible at the fixed clock and cap, with **50 ns** estimated end-to-end latency. NVDLA has **1 slew and 18 capacitance violations** in the independent recheck; positive setup/hold slack does not make it eligible. It receives no clocked latency score. Both mapped netlists separately passed the same 136-vector/275-transaction independent reference simulation; [post-mapping checks](mapped-check/summary.json) are finite tests, not formal equivalence. The table compares two manually audited source-derived acceptance organizations; it does not show that learning discovered either architecture or improved performance. [SNAX reports](acceptance-{ARTIFACT_REVISION}/snax_stationary/result.json) and [NVDLA reports](acceptance-{ARTIFACT_REVISION}/nvdla_pipeline/result.json) retain mapped RTL, complete synthesis/timing logs, source graphs, compiler code and source-to-RTL bindings.

## Corpus, split, and the missing comparison

[Corpus manifest](corpus-manifest.json) and [frozen split audit](split-audit.json) admit **NVDLA and SNAX as development sources only**. Their lineages are separate; modules, lane counts and configurations are not extra families. VTA and ITA are reserved, unqualified candidates, not validated holdouts. Their internals were not used to build the representation. The original Real-1 CPU corpus, generated adapters, verification fixtures and generated graphs remain excluded from training.

Gemmini was attempted first: a bounded standalone build failed to resolve `edu.berkeley.cs:rocketchip_2.13:1.2.+`. Full Chipyard reproduction was not attempted. NVDLA is the reproduced alternative. Other candidates remain rejected or pending for unsigned arithmetic, missing build/correctness evidence, unresolved provenance, or shared lineage. These are admission decisions for this bounded study, not proof that other arithmetic or these repositories can never support authentic training. They need separate correctness tests and faithful source representations before admission. See the [rejection ledger](audit/corpus-rejection-ledger.json) and [source audit](audit/source-audit.md). Unknowns remain unknown.

| Training families | Qualified development families available | Paired seeds completed | Correct distinct / 100 raw | Active diversity | Best verified generated latency |
| --- | ---: | ---: | --- | --- | --- |
| 2 | 2 | 0 / 3 | not run | not run | not run |
| 4 | 2 | 0 / 3 | unavailable | unavailable | unavailable |
| 6 | 2 | 0 / 3 | unavailable | unavailable | unavailable |

[Per-seed CSV](per-seed-results.csv) and [machine-readable comparison status](comparison-status.json) contain missing values, never fabricated zero-success measurements. There were **0 gradient updates, 0 sampled training examples, 0 raw search proposals and 0 search EDA evaluations**. Acceptance engineering jobs are separate. Sealed-family transfer is unmeasured.

[Protocol](protocol.json) records the planned seeds 11/23/47, two nested orderings, fixed 32-example batches × 200 updates = 6,400 examples, uniform family-first sampling, unchanged model width/layer limits, raw cap 100 and expensive cap 20 per method, trained/untrained/recombination controls, fixed reference set, and masked-route/accumulator transfer task. Six-family runs would be shared across orderings. Those are planned budgets, **not executed results**. A training/search runner for the new scheduled backend is still needed; the incompatible Real-1 local netlist-edit decoder was not relabeled as architecture generation. No claim of a fair learning comparison is made.

## Reproduction and validation

From `/Users/timon/Documents/ChatGPT/Monolith`:

```bash
.venv/bin/python -m monolith.corpus_scaling smoke
.venv/bin/python -m monolith.corpus_scaling full
.venv/bin/python -m monolith.corpus_scaling resume
.venv/bin/python runs/monolith-corpus-scaling/audit/verify-mapped.py
.venv/bin/python -m monolith.corpus_scaling_report
.venv/bin/python -m pytest -q
```

`smoke` reruns/checks source evidence, both compiled designs, trace preservation and the negative control without synthesis. `full` adds sequential mapping/timing and writes an explicit `not_run` scaling status. `resume` verifies hashes and reuses jobs. These commands do not silently train. The original source build commands, workspace-local ARM64 Java/sbt/firtool provenance and cache-integrity probes are in [source-audit.md](audit/source-audit.md); NVDLA regeneration uses `.venv/bin/python runs/monolith-corpus-scaling/audit/nvdla_regenerate.py`. Downloads and build dependencies are retained under this run.

Validation: **{tests['summary']}**. [Test log](audit/pytest.log) and [test summary](audit/tests.json). Resume: **{resume.get('summary', 'pending')}**. Code/input hashes reject changed inputs and corrupted caches. [Measurement correction](audit/measurement-correction.json) documents an earlier orchestration error that skipped STA; the earlier artifacts remain under `acceptance/`, with no clocked-performance claim. Corrected evidence is in `acceptance-{ARTIFACT_REVISION}/`. Historical v0, v0.1 and Real-1 results were not overwritten.

## Decision

**What changed when Monolith saw more independently designed hardware?** We have not measured that change: the two-, four- and six-family learned conditions have **0 completed seeds each**, and their success/diversity/latency outcomes are unavailable. More source inspection exposed a real representation limitation; the added compiler now preserves and executes two different active organizations, with observed 5- and 20-cycle transactions. That is representation evidence, not a scaling result.

The supported next decision is **collect more qualifying independent families**. The scaling result remains **inconclusive**. At least two more development families would enable a smaller 2-versus-4 comparison, alongside independently qualified sealed evaluation families. The target remains six development and two sealed families. Finish the architecture learner/search integration under the frozen equal-compute/equal-budget rules before fitting; do not increase model size or fill missing families with synthetic examples.
"""
    (run/"research-report.md").write_text(output)
    print(run/"research-report.md")


if __name__ == "__main__":
    report()
