# Monolith Real-1 implementation plan

The user's real-hardware foundation brief is the accepted direction. This
milestone extends the existing repository and preserves the v0/v0.1 experiment
artifacts. It does not enlarge the model to compensate for weak evidence.

## Chosen implementation

Use pinned authentic source RTL from Ibex, PicoRV32, SERV and secworks AES for a
manageable local corpus. Preserve upstream licenses, commits, source hashes,
parameters, parent-design identities and tool logs. CircuitNet, OpenABC-D,
Gemmini and CVA6 are catalogued separately; unimported, augmented or unelaborated
sources never count as authentic training records.

Three alternatives were considered: ingest large preprocessed datasets first;
force RTL into the old small abstract architecture vocabulary; or retain actual
RTL semantics and hierarchy while learning from bounded real graph regions.
The third is the initial implementation because it allows independently checked
source provenance and engineering validation on this Mac. Large corpus ingestion
can subsequently use the same provenance and representation contracts.

Yosys's SystemVerilog frontend produces a full hierarchical representation with
instances, typed cells, exact ports, widths, bit connectivity, parameters,
sequential/control semantics and source attributes. The full graph is retained.
Connected training regions are explicitly dependent views of their parent
designs, not independent processor architectures. The existing abstract DAG
schema is not used to invent memory systems or performance labels for real RTL.

A compact masked graph model reuses Monolith's directed message-passing layers.
It learns cell types and connectivity from authentic graphs, with explicit
training-only vocabularies/statistics and independent held-out family metrics.
The initial split trains on Ibex/PicoRV32, validates on SERV and tests on AES.
Common primitive motifs are counted separately from duplicated parent designs
and source files. Supervised EDA targets require matching measurement scope;
missing labels remain missing, and whole-module area is not assigned to a small
partial region as if it were that region's area.

Generation initially proposes local compatible cell and connection edits to real
modules. Trained, paired-untrained, empirical and random controls receive bounded
proposal budgets. No-op, duplicate, invalid, inequivalent, inconclusive and proven
candidates are recorded separately. Formal equivalence and simulation are
independent of the neural model. Synthesis comparisons use the same technology
and constraints. Library-based cell area and timing, generic cell counts,
workload execution and silicon measurements remain different measurement types.

## Execution and deliverables

1. Record legacy artifact/source hashes and run the existing tests.
2. Install a pinned project-local native EDA toolchain and acquire authentic RTL.
3. Elaborate real designs, preserve hierarchy, build provenance-aware graph views
   and audit family/source/duplicate separation.
4. Run a lightweight end-to-end check, then train the compact model on MPS.
5. Generate bounded candidate proposals and execute independent engineering
   checks, including positive round-trip and negative functional controls.
6. Produce self-contained HTML, Markdown, JSON/CSV, graphs and exact reproduction
   commands under `runs/monolith-real-1/`; verify resume and legacy preservation.

Root owns CLI, orchestration and integration. `real_sources` owns acquisition;
`rtl_graph` owns extraction/split auditing; `real_learning`/`real_model` own neural
training and masked edit scores; `real_candidates` owns candidate controls;
`real_eda` owns independent tools; `real_report` owns reporting.

The final assessment must state which sources, tool flows and measurements
actually ran. A local circuit edit is not a newly invented processor. Passing
equivalence does not establish better hardware; synthesis estimates do not
constitute fabricated-silicon measurements or workload-speed measurements.
