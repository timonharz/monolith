# Real-1 local circuit proposals

`monolith.real_candidates.run_candidate_experiment` samples actual cell-type
substitutions and bus rewires in independently elaborated, human-written RTL.
These are **local circuit edits**, not newly generated processors. Generated
candidates and combinational cuts never enter the authentic training corpus.

```python
from monolith.real_candidates import run_candidate_experiment

summary = run_candidate_experiment(
    run_dir="runs/monolith-real-1",
    checkpoint="runs/monolith-real-1/training/checkpoints/best.pt",
    designs=[{
        "design_id": "source-catalog-id",
        "family": "held-out-source-family",
        "top": "original_module_name",
        "netlist_json": "/absolute/path/to/elaborated-hierarchical.json",
        "views": source_views,  # alternatively views_path: JSONL filename
        "files": ["/absolute/path/to/original.v"],
        "parameters": {}, "include_dirs": [], "defines": [],
    }],
    budget=24, seed=11, device="auto",
    liberty=".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib",
)
```

The integrated CLI supplies real paths; the example describes the Python
contract rather than an additional command that fabricates a source design.
`budget` is the number of **raw proposals per method per target**, including
invalid proposals, unchanged proposals and duplicates. A budget of 24 with
two targets and four methods produces exactly 192 proposal records.

## Matched controls and edit grammar

The methods are `trained`, `untrained`, `frequency`, and `random`. Trained and
untrained use the same model architecture and training-fitted vocabulary;
the untrained control loads the saved initial checkpoint. The learned method
samples softmax logits for a masked cell type or masked input-port source.
Frequency control uses only training-cell and training-source-type counts,
with add-one smoothing; random control is uniform over the same legal choices.
Target contexts are seeded and paired across methods. Choice sampling uses
separate deterministic streams. No performance or correctness labels from
the target feed training or proposal selection.

Type substitutions are limited to documented common-interface operator
groups: bitwise operators, add/subtract, unary not/positive/negative, equal/
unequal, ordered comparisons, and compatible one-bit logic gates. Rewires
replace one complete input bus with an existing cell-output bus of exactly
the same width. Clocks, resets, and unknown ports are excluded. The original
choice is retained where representable, so reconstruction/no-op behavior is
measured rather than suppressed. Boundary-input drivers are not synthesized
as artificial source nodes; this first candidate grammar only rewires actual
cell output buses represented by the learner.

Every proposal consumes its budget slot. There is no rejection-resampling,
random fallback, template substitution, repair, or target-score feedback.
Unrepresentable edits are invalid. Legal-width rewires can still create
cycles; independent Yosys `check -assert` rejects such circuits, and they
remain unproven rather than passing vacuously. A failed tool run, unsupported
proof, and timeout are never an equivalence pass.

## Exact combinational cuts from stateful sources

The formal engine proves two-state combinational equivalence. Stateful or
hierarchical targets therefore use `derive_combinational_target`: a bounded
connected region of actual combinational cells, excluding state elements,
memories, hierarchy instances, opaque cells and tristate logic. Selection is
fixed before model/EDA scoring: an editable high-degree seed followed by
breadth-first neighbors, at most 24 cells.

Every input driven outside the region becomes an independent boundary input.
Every internal output consumed outside the region or exposed as a parent
output becomes a boundary output. Cell types, parameters, port directions,
bus connections and source attributes are retained exactly. Multipledriven
signals are rejected. Port aliases are kept consistent with Yosys netnames.

Universal equivalence across all defined boundary inputs proves the local
function is preserved for any environment supplying those inputs. It does
not prove a complete sequential processor, initialization protocol, workload
latency, or correctness of the source architecture. The artifacts retain the
original full hierarchical netlist, source files, selected source-cell names,
boundary-bit bindings, parent hash, and explicit derivation scope. Derived
views have `sample_kind="eda_derived_evaluation_region"`, `trainable=False`.

## Independent evaluation

Before evaluating edits, each target runs an independent baseline proof and
an intentionally wrong output-inversion control. For full combinational
modules, the baseline compares original RTL with its elaborated JSON. For
derived regions, it checks the exact cut against itself and its wrong-output
control; source-to-netlist validation remains a separate source audit.
The wrong output's port and same-named alias are both changed, preventing
Yosys from silently restoring the original binding.

Icarus Verilog additionally compares exported circuits with deterministic
zero, all-one, and random input vectors (32 by default). It runs the same
negative control. This finite combinational simulation is supplementary;
it is not a workload benchmark or universal proof. The separately recorded
upstream AES known-answer tests exercise real original RTL workloads.
When simulation is requested, an explicit Icarus pass is required for a
verified local edit; missing or unavailable simulation cannot count as a pass.
The baseline also requires a successful positive simulation and the deliberately
wrong circuit's actual runtime mismatch marker. A compiler failure on the
negative control is insufficient; failed controls leave the experiment partial
and prevent candidate acceptance, including after resuming saved results.
With `simulation_vectors=0`, simulation is explicitly disabled and the recorded
verification scope is formal equivalence plus successful synthesis.

Only formally proven circuits are synthesized. Baseline and candidates use
the same Yosys/ABC flow, Liberty library, and constraints. Reports distinguish
generic cell counts from mapped standard-cell count and library-area units.
When OpenSTA and a Liberty path are available, timing uses the same 0.05 ns
input slew, 5 fF output load, and `5K_hvratio_1_1` statistical wire-load model.
Only `measurement_status="measured"` supplies a critical path in ns.
This is pre-layout propagation estimation, not routed timing, workload
execution speed, power, silicon measurement, or chip area in mm².

A changed equivalent circuit can be an alternative spelling of the same
function, a redundant rewrite, or a harmless change to inactive logic.
Neither a new exact circuit hash nor a passing proof establishes meaningful
architectural novelty. No-op and duplicate counts are explicit; the script
does not turn them into discoveries. `performance_improvement_established`
remains false in the absence of workload evidence; measured area/delay
differences are reported separately with their scopes.

## Artifacts and resuming

Under `<run-dir>/candidates/`:

- `manifest.json` binds source/model/tool/options hashes to the run.
- `summary.json` contains controls, per-method counts, metrics and costs.
- `proposals.jsonl` contains every raw proposal, exact edit, proof, synthesis,
  simulation, timing and artifact references.
- `derived/<id>/` retains parent JSON, derived JSON, extracted graph, and
  `derivation.json` with the complete boundary mapping.
- Per-target `baseline.json`, per-method `proposal_plan.json`, immutable
  `results/0001.json`, and circuit-digest directories retain tool logs and
  reusable exact-input evaluations.

The cost ledger separates unique jobs, recorded tool-process invocations,
and new tool calls made by this invocation. Duplicate candidates share EDA
cache entries across methods. Reloading a complete run requires zero new
expensive calls. Changes to the model, source, tools or experiment settings
refuse to overwrite a completed run. Preserve the old run and choose a new
directory. Interrupted jobs are handled by the EDA journal; ambiguous tool
attempts are not silently rerun.

Counts distinguish raw proposals, invalid edit proposals, no-ops, changed
proposals, duplicates, formal proven/disproven/inconclusive outcomes, changed
unique proven circuits, and unique verified local edits. All positive counts
remain scoped to these selected local target contexts. They do not establish
generalization to arbitrary processors, independently discovered design
families, or practical search superiority.

Focused verification:

```bash
.venv/bin/python -m pytest tests/test_real_candidates.py -q
```

These tests include explicitly labeled synthetic circuit fixtures for
software correctness only. They never enter the real-design training data.
