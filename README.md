# Monolith

Monolith is a research codebase for generating compute architectures from
graphs and RTL, then checking their behavior and mapped hardware cost. The
current research question is whether a learned architecture policy can produce
better **real hardware designs** than conventional search under the same
evaluation budget.

> **Research status:** Architecture generation, typed edits, graph models, and
> hardware evaluation flows are implemented. The verified real-design dataset
> is still small, some sequential proofs remain unresolved, and the learned
> policy has **not** demonstrated an advantage over uniform or evolutionary
> architecture search. This repository does not claim silicon PPA or a
> production-ready chip design tool.

## What is here

| Path | Contents |
|---|---|
| [monolith/](monolith/) | Graph schemas, architecture compiler, models, search, RTL and EDA interfaces |
| [tests/](tests/) | Unit and integration tests; some require local RTL and EDA artifacts |
| [docs/](docs/) | Design contracts, experimental methods, and historical stage reports |

The hardware workflow pins source RTL and hashes, extracts a hierarchical
graph, proposes a typed architectural edit, compiles RTL, checks behavior, maps
to a technology library, measures timing, and records the outcome with its
provenance. A candidate becomes a training label only when the required
verification and measurement gates pass.

## Quick start

Use Python **3.11 or newer**. The basic code and source-only tests do not need
an EDA installation.

~~~sh
git clone https://github.com/timonharz/monolith.git
cd monolith
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m monolith doctor --device cpu
python -m pytest -q tests/test_graph.py tests/test_evaluator.py tests/test_data.py
~~~

The source-only test selection above passed **42 tests** in the release
workspace. The full test suite also exercises flows that need pinned external
RTL, the local EDA toolchain, or experiment artifacts.

On an Apple Silicon Mac, check the exact Python environment you intend to use:

~~~sh
python -m monolith doctor --device mps
~~~

An explicit MPS request fails if MPS is unavailable; neural training does not
silently switch to CPU. The current native arm64 Python 3.11 environment
detects MPS, but the data-quality gate still prevents a new architecture
ranking training campaign.

## Current evidence

- The v1 baseline is a Graph Transformer with a constrained typed-edit
  decoder. It can generate and evaluate candidate RTL, but its previous policy
  did not beat uniform valid architecture selection.
- Real-source comparisons have separate provenance tiers for unchanged
  upstream RTL, narrowly repaired source, and generated diagnostics. The
  local verified-comparison dataset is too small for a credible held-out
  learned-ranking or search-advantage claim.
- Nangate45 Yosys/ABC and OpenSTA results are **pre-layout estimates**.
  Valid timing requires clean setup, hold, and electrical checks under the
  same constraints. Power, placement, routing, extracted parasitics, and
  silicon performance are outside the current measurements.
- New candidate results are kept out of training when source-to-map proof,
  functional equivalence, or timing qualification is incomplete.

## Methods and background

- [Architecture compiler contract](docs/architecture-compiler.md)
- [v0.3 architecture generation workflow](docs/v0.3-workflow.md)
- [Real-hardware source and EDA workflow](docs/real-1.md)
- [Architecture Intelligence v1 preparation](docs/monolith-architecture-intelligence-v1-preparation.md)
- [Graph schema](docs/graph-schema.md) and [evaluation assumptions](docs/evaluator.md)

Earlier v0 and v0.1 results use an analytical evaluator and are separate from
the real-hardware outcome dataset. The v0.3 search campaign is frozen at
40/45 completed searches by instruction; it must not be resumed or presented
as a completed learned-search win.

## Reproduction boundary

This public repository includes the implementation, tests, and method
documents. Large experiment workspaces under **runs/**, **staging/**, and
**output/**, third-party RTL snapshots, local EDA installations, model
checkpoints, and raw receipts are excluded from Git. Therefore, cloning this
repository alone does **not** reproduce the reported real-hardware outcomes.
The local research report records exact tool versions, source hashes,
commands, failures, and receipt paths for the workspace where those
experiments were run.
