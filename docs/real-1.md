# Monolith Real-1

Real-1 introduces authentic hardware data and independent engineering checks in
the existing repository. The historical graph VAE and analytical studies remain
available unchanged. The new compact graph model reuses Monolith's directed
message-passing layer, supports cyclic graph regions, and learns masked cell
types and driver relationships from actual elaborated RTL. It does not use an
LLM or increase model scale.

The first full run is complete. Read the
[research assessment](../runs/monolith-real-1/research-assessment.md) for measured
learning gains, negative engineering results, validation and limitations.

## Run locally

From the repository root, after installing the Python environment and the
[native EDA tools](real-1-eda.md):

```bash
.venv/bin/python -m monolith real1-run \
  --run-dir runs/monolith-real-1 --device auto --seed 11 --epochs 20 \
  --candidate-budget 24 \
  --liberty .tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib
.venv/bin/python -m monolith real1-report --run-dir runs/monolith-real-1
```

The optional [OpenSTA installation](real-1-timing.md) supplies constrained
combinational timing. Without a Liberty file, synthesis reports resource counts,
not mapped area. No timing, power or workload labels are fabricated when a tool
or measurement is unavailable. `auto` selects MPS when available; `mps` explicitly
requires it. Training runs serially on the M2 Pro.

`real1-fetch`, `real1-extract`, `real1-train`, and `real1-evaluate` use the same
options and stop after the indicated stage. Defaults match `real1-run`; repeat
the same scientific options when continuing a run. `real1-report` only rebuilds
the local report and makes no training or EDA calls.

Completed stages and tool jobs resume from checked artifacts. Source bytes,
graph contents, model configuration, proposal budgets and tool/library identities
are bound to saved results. Changed scientific inputs require a separate run
directory. A job interrupted without a committed result is retained as an
unknown outcome rather than silently repeated. A per-run lock prevents concurrent
writers. `--no-resume` refuses an existing completed run.

The small end-to-end preflight uses real sources, real gradient updates, both
candidate targets, and all independent validation stages:

```bash
.venv/bin/python -m monolith real1-run \
  --run-dir runs/monolith-real-1-smoke \
  --source-dir runs/monolith-real-1/sources \
  --device auto --epochs 1 --max-cells 16 --views-per-module 2 \
  --candidate-budget 2 \
  --designs ibex__ibex_alu picorv32__picorv32_pcpi_div \
            serv__serv_alu aes__aes_encipher_block \
  --liberty .tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib
```

Use another run directory to repeat that smoke experiment from scratch. The
earlier recorded `monolith-real-1-preflight` retains its original extractor hash
and a preserved boundary-serialization failure; it is not silently overwritten.

## Corpus and separation

The first manageable corpus contains four independent upstream source families:
Ibex and PicoRV32 for training, SERV for validation, and secworks AES for test.
The source manifest pins revisions, Git blob identities, SHA-256 values, licenses,
compilation dependencies and configurations. Forty-one module tops are selected
from these four parents. Gates, modules, overlapping windows and repeated
elaborations are not counted as independent processor architectures.

The [source catalog](real-1-sources.md) distinguishes the downloaded sources from
CircuitNet3, OpenABC-D, Gemmini and CVA6, which are catalogued but not silently
included in this corpus. Large published instance counts must not be confused
with original independent designs or unaugmented examples.

[Extraction](real-1-extraction.md) retains the complete attributed Yosys graph,
hierarchy, port bit bindings, memory, sequential cells, parameters and source
locations. Bounded training views come only from real connected regions.
Nonphysical verification/debug cells are retained in the full representation but
excluded from hardware training views. Structural identity uses bit-aware
fingerprints followed by exact isomorphism checks. Within-family duplicate views
are collapsed with every origin retained. Shared motifs across held-out families
are explicitly marked, not advertised as new structures.

The [learner](real-1-learning.md) fits vocabulary and normalization on training
families only. Trained, initial untrained and frequency controls share evaluation
masks. Unknown held-out cell types remain explicit. There are no measured
performance labels in this initial pretraining corpus. Optional supervised EDA
heads accept only trustworthy complete-module labels with matching technology
and measurement context. Local windows never inherit an entire chip's area.

The neural representation is narrower than the lossless archived graph: it uses
operator, width and connectivity features, not a complete encoding of parameter
values, constants or bit ordering. Self-supervised accuracy does not establish
functional understanding, architecture invention or workload performance.

## Candidate and engineering evidence

[Candidate generation](real-1-candidates.md) compares the trained model, its
untrained initialization, a training-frequency control and random local edits.
Each method receives exactly 24 raw proposals per target. Invalid proposals,
unchanged proposals, duplicates, disproven edits and inconclusive proofs remain
visible; there is no hidden retry budget or fallback generator.

For the stateful SERV ALU and AES encipher parent modules, the first experiment
extracts exact bounded combinational regions with explicit boundary bindings.
These are dependent EDA-derived regions of authentic parents, not new independent
architectures. An all-boundary-input SAT proof checks the local replacement;
it is not a whole-processor sequential proof. Changed, formally proven candidates
receive identical library synthesis and timing constraints. Mapped area is
summed library cell area; OpenSTA delay is pre-layout combinational propagation.
Neither measures matrix multiplication, AES throughput, physical chip area or
fabricated silicon.

[Original upstream AES testbenches](real-1-simulation.md) independently exercise
20 distinct known-answer vectors at both the core and bus interface. A deliberately
wrong output must fail those same checks. These finite source-level workload
checks are reported separately from local candidate proofs and do not establish
the performance of generated full accelerators.

## Artifacts and interpretation

Each run keeps source manifests, full graphs, split audits, JSONL views,
checkpoints, training controls, proposal plans, independent tool logs, generated
RTL, measured metrics and a self-contained `report.html`. CSV/JSON and Markdown
summaries accompany the report. No external server or CDN is required.

Historical run-file SHA-256 inventories and a legacy source archive are under
`runs/monolith-real-1/audit/`. Engineering preflights and deliberately invalid
controls are separate from the scientific proposal budgets. Actual process
invocations, training time and resource measurements are recorded; cached jobs
do not count as new evaluations.

Read the generated report for actual outcomes. Four parent families and one
training seed provide a small foundation experiment. They cannot establish
general hardware-design competence. No post-layout, power or physical-silicon
measurement is included in Real-1.
