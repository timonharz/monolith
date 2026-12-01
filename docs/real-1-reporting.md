# Monolith Real-1 reporting

`monolith.real_report.build_real_report(run_dir)` reads the saved
`real1_index.json` and writes `report.html`, `summary.md`, `summary.json`,
`sources.csv`, `learning_metrics.csv`, `candidate_outcomes.csv`,
`eda_measurements.csv`, `simulation_checks.csv`,
`static_timing_measurements.csv`, `cost_measurements.csv`, and
`verified_edits.csv`. It never
trains a model or invokes an EDA evaluator. Rebuilding a report cannot improve a
candidate, consume extra evaluator budget, or replace a failed proof.

Rebuild saved results with:

```bash
.venv/bin/python -m monolith real1-report --run-dir runs/monolith-real-1
```

The HTML contains embedded PNG figures and inline CSS, with no JavaScript, CDN,
or server dependency. The Markdown companion uses relative figure references so
the run folder can move together. Exact source data stay in JSON/CSV; large
record arrays are not dumped into the readable summary.

## Evidence distinctions

- Authentic upstream RTL: pinned repositories, commits, licenses, and source
  hashes. Selected module tops share their parent-design identity.
- EDA-derived evidence: elaboration, synthesis, functional proof, finite
  simulation tests, and optional library-mapped estimates. Generic cell counts
  are not physical area; critical-path timing is not workload execution time.
- Physical measurements: only separately supplied measurement records. The
  report does not infer manufactured-chip results from an RTL project or its
  tapeout history.
- Generated candidates: proposed local edits with explicit method and source
  provenance. A no-op, duplicate, failed proof, or inconclusive proof is not a
  new verified circuit.

Parent families/designs, module definitions/tops, graph views, and node appearances
are counted separately. Multiple windows from the same processor are correlated
training observations. Shared motifs across held-out families are reported by
the extraction split audit; they do not become independent architectures.

## Input contract

Each index stage (`sources`, `extraction`, `training`, `candidates`) can contain
its saved summary directly or reference a JSON path through `summary`,
`summary_path`, `manifest`, or `manifest_path`. Extraction should provide
`views_path` and optional `designs` containing `graph_path`, `family`, `design_id`,
and `top`. The full graph preserves module hierarchy; diagram subsets and
bounded training-view diagrams are labeled explicitly.

Training controls expose `by_split` / `by_family` node and edge metrics. Their
`masked_test_fingerprint` values must match before a comparative control chart is
drawn. Unknown held-out types remain visible and missing metrics remain missing.
Candidate summaries retain per-target, per-method outcome counts and original
EDA specifications/log paths. Synthesis comparisons are displayed with their
recorded library/constraint provenance; absent timing, power, or workload values
stay null.

Optional `simulation` and `timing` stages use the same path-or-summary contract,
with fallbacks to `simulation/summary.json` and `timing/summary.json`. Simulation
tables read explicit known-answer counters rather than a process exit code.
Shared vectors reused across interfaces are not counted as distinct test vectors.
Timing summaries expose `records` with `design_id`, `top`, `method`, `proposal`,
and `result` from `run_static_timing`. A numeric delay is displayed only when
`result.measurement_status` is `measured`. Library hashes, OpenSTA version, input
slew, output load, and wire-load constraints remain inspectable. This pre-layout
estimate is separate from mapped cell area and from workload runtime.
When there is no separate timing stage, candidate `baseline.timing` and
`synthesis_comparisons[].timing` are read directly. No-op timing references stay
in CSV and are not counted as additional tool evaluations. Additional independent
source-extraction controls can be supplied through `independent_validation`.

The readable comparison states the actual trained, untrained and frequency
control metrics for each held-out split. It does not count ties as advantages or
treat correlated accuracy metrics as independent replication. Offline source
processing, model training, candidate checks and authentic workload checks are
reported separately; cached work is distinguished from new tool calls.

Verified edits are inspected from their saved candidate JSON. The report shows
their exact changed cell types and bus widths, and recognizes the elementary
one-bit add/subtract identity when those exact widths are recorded. Global
counts use the experiment's distinct `(target, circuit digest)` pairs; per-method
successes are not summed into a global discovery total. Area and timing changes
are compared only where both the candidate and its source have recorded values.

Missing stages produce a partial report even when a hand-written index claims
completion. The report records the source index digest, making its evidence
snapshot auditable. Tests cover no-op accounting, unknown measurements, corpus
counting, mask comparability, local embedded assets, and safe HTML escaping.
