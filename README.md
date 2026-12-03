# Monolith

**Graph-guided architecture search for real RTL.** Monolith extracts hardware
graphs from processor and accelerator source code, proposes architectural
changes, emits candidate RTL, and evaluates candidates with functional checks
and standard-cell tools. The research goal is to learn a policy that finds
better hardware than conventional search under the **same specifications,
technology, proposal count, and evaluation budget**.

> **Research status (December 2026):** The generation and evaluation pipeline
> works, and a three-seed MPS campaign completed **15,800 optimizer updates**.
> Some trained rankings improved a previously examined SHA3 search replay,
> but attribution controls do **not** establish a learned advantage on unseen
> hardware. The typed decoder underperformed conventional search. Monolith is
> a research prototype, not a chip implementation or silicon PPA claim.

See the [training results and limitations](docs/encoder-training-campaign-2026-12.md)
for the dataset, checkpoints, matched budgets, failures, and reproduction commands.

## How it works

```mermaid
flowchart LR
    A["Pinned real RTL"] --> B["Hierarchical hardware graph"]
    B --> C["Typed edit or search proposal"]
    C --> D["Candidate RTL"]
    D --> E["Simulation and formal checks"]
    D --> F["Synthesis and timing"]
    E --> G["Provenance-tracked outcome"]
    F --> G
```

Verified outcomes pair source identity and correctness evidence with the
relevant measurement receipts. A timing label also requires valid constraints
and clean electrical checks. Structural graphs without PPA are useful for
representation learning; they are not performance labels.

## Quick start

The public checkout needs Python **3.11+**. These commands exercise the code
and source-only tests; they do not require RTL downloads or EDA tools.

```sh
git clone https://github.com/timonharz/monolith.git
cd monolith
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m monolith doctor --device cpu
python -m pytest -q tests/test_graph.py tests/test_evaluator.py tests/test_data.py
```

The selected tests passed **42/42** in the release workspace. The complete
suite includes tests that require pinned external RTL, EDA installations, or
local experiment artifacts.

For neural work on Apple Silicon, check MPS in the environment you will use:

```sh
python -m monolith doctor --device mps
```

An explicit MPS request fails when MPS is unavailable; it does not silently
switch to CPU. MPS availability alone does not clear the data-quality gate for
architecture-ranking training.

## What is verified so far?

| Area | Current evidence and limit |
|---|---|
| RTL representation | Hierarchical graphs can be extracted from pinned real source. Graph-only records have no PPA label. |
| Candidate generation | Typed edits and search can produce compilable candidate RTL. Each proposed change still needs its own correctness and hardware checks. |
| Functional verification | Some candidate comparisons are qualified; sequential multi-transaction proof coverage remains an active research task. Incomplete proofs are excluded from verified outcomes. |
| Area and timing | Qualified results use Nangate45 Yosys/ABC synthesis and OpenSTA with electrical checks. These are **pre-layout estimates**, not routed or silicon measurements; power is not measured. |
| Learned search | Small Pareto-coverage gains in a 120-proposal development replay; a post-hoc count-based control matches or exceeds them. No established advantage on unseen hardware. |

Earlier v0/v0.1 studies used an analytical evaluator and are separate from
real-hardware outcomes. The historical v0.3 search campaign is frozen at
**40/45** completed searches and is not a completed learned-search win.

## Repository map

| Path | Contents |
|---|---|
| [monolith/](monolith/) | Graphs, architecture compiler, models, search, RTL, and EDA interfaces |
| [tests/](tests/) | Source-only and tool-dependent regression tests |
| [docs/](docs/) | Design contracts, methods, and historical research reports |
| [v1 research drivers](runs/monolith-architecture-intelligence-v1/training/encoder_campaign/) | Versioned MPS training, source-aware execution, policy freezing, and evaluation scripts |

Start with the [architecture compiler contract](docs/architecture-compiler.md),
[graph schema](docs/graph-schema.md), and
[real-hardware workflow](docs/real-1.md). The
[source catalog](docs/real-1-sources.md),
[EDA setup](docs/real-1-eda.md), and
[timing method](docs/real-1-timing.md) describe the external inputs and
measurements. The [Architecture Intelligence v1 preparation
note](docs/monolith-architecture-intelligence-v1-preparation.md) explains the
research direction.

## Reproducibility boundary

This repository contains source code, tests, method documents, and a small
allowlist of first-party research scripts under `runs/`. Large experiment
outputs (`runs/`, `staging/`, and `output/`), third-party
RTL snapshots, EDA binaries, technology files, model checkpoints, and raw
receipts are not committed. **A clone can run the quick start, but cannot by
itself reproduce the reported hardware measurements.** Those measurements
require the pinned sources, matching tools and library, constraints, and
recorded verification receipts described in the research workflow.
