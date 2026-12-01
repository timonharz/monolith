# Monolith

This repository contains the Monolith implementation, tests, and research
methods. Experiment workspaces under `runs/`, `staging/`, and `output/` are local
artifacts and are excluded from Git; links to those artifacts in historical
sections below resolve only in a checkout that has run the corresponding
experiments. Do not treat their absence from GitHub as a reproduced result.

**v0.3 architecture generation:** a separate hierarchical neural model learns
from pinned accelerator RTL. Its executable graphs specify arithmetic units,
register banks, routes and schedules, and compile into signed matrix-multiply
hardware checked by independent simulation, Yosys/ABC and OpenSTA. See the
[v0.3 commands and experiment protocol](docs/v0.3-workflow.md),
[source admission audit](docs/v0.3-sources.md), and
[compiler contract](docs/architecture-compiler.md).
The initial corpus contains two independent training families and one held-out
family. Generated candidates are never admitted as authentic training data.
Results are recorded separately under `runs/monolith-v0.3/`.

The original v0.3 campaign is now **frozen at 40/45 completed searches** by user
instruction. Do not resume or finalize it. Subsequent bounded studies have their
own directories: see the [frozen diagnostic index](staging/FROZEN_DIAGNOSTICS.md)
and the [current evidence audit](runs/monolith-v0.3-completion-audit/report.html).
They preserve the original proposals, checkpoint and failures; they do not add
new source families or establish a learned search advantage.

**Real-1 hardware data foundation:** authentic pinned RTL now feeds a separate
hierarchical graph-learning workflow, with family holdouts, trained/untrained
controls, local circuit proposals, and independent Yosys/ABC, Icarus and OpenSTA
checks. Read the [Real-1 workflow](docs/real-1.md) and
[local experiment report](runs/monolith-real-1/report.html).
Original designs, extracted regions, generated edits and EDA estimates carry
separate provenance. This stage does not establish a better processor or measured
silicon performance. Historical v0/v0.1 datasets and checkpoints remain intact.

The completed Real-1 study trained 605,600 parameters for 20 epochs on MPS from
four real source families. Held-out wiring recovery improves over the controls,
but 192 proposals produce no measured area/timing improvement. Read the
[evidence-based assessment](runs/monolith-real-1/research-assessment.md).

**v0.1 research validation:** the unchanged model now has a resumable five-seed,
five-method validation workflow, workload/family holdouts, architecture ablations,
simulator sensitivity and a self-contained HTML report. See
[v0.1 commands and methodology](docs/v0.1-research.md).
The evaluator audit corrected impossible matmul operand reuse; historical v0
results below remain preserved and are not pooled with corrected v0.1 results.

The full v0.1 study is complete: all five seeds, 161 passing tests, and a verified
resume with no new training or evaluations. Read the
[research assessment](runs/monolith-v0.1/research-assessment.md) or the
[offline HTML report](runs/monolith-v0.1/report.html). Learning helps proposal and
ranking quality, but the three inspected winners reuse known active graph
patterns, and an overall search-efficiency advantage is not established.

Monolith v0 is a local graph-generative research prototype for acyclic compute
architectures. It learns from synthetic hardware graphs, proposes new topologies,
and compares them with random and evolutionary search under an analytical
evaluator. It is not an LLM or a physical chip design tool.

The experiment asks whether a generator trained from scratch can propose useful
typed topologies absent from its training corpus and compete with model-free
search under the **same online evaluator-call budget**. Pretraining evaluations
are accounted for separately. A negative result is a valid result.

[Observed validation results](docs/results.md): 61 tests pass; CPU and MPS smoke
tests pass; the 10,000-configuration dataset and full 20-epoch MPS run are complete.
In one 200-call-per-method benchmark, Monolith has the lowest best-feasible
latency on elementwise and reduction; random search wins matmul. This is a
single-seed analytical result, not evidence of a general advantage.

## Setup on an M2 Pro

Use a native arm64 Python 3.11 or newer. The legacy v0/v0.1 commands need no CUDA,
pretrained weights, external training corpus, cloud service, or EDA toolchain.
Real-1 additionally uses the pinned public RTL and local tools documented below.

```bash
cd /Users/timon/Documents/ChatGPT/Monolith
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
python -m monolith doctor
python -m pytest -q
python -m monolith smoke-test --device auto
```

`auto` prefers MPS. Explicit `--device mps` fails if unavailable; it never silently
falls back. `--device cpu` is supported for every training and sampling workflow.
The tested dependency versions are in [requirements-tested.txt](requirements-tested.txt).
To reproduce those versions, install `-r requirements-tested.txt` before `-e '.[dev]'`.

The defaults use float32, batch size 32, three directed message-passing layers,
hidden width 128 and latent width 64. The 10–12 GB training-memory figure is a
**target**, not a measurement. Reports record process peak RSS separately from
current MPS allocations; neither is an isolated peak training-memory measurement.

## Run the experiment

```bash
python -m monolith generate-data --count 10000 --seed 42
python -m monolith train --epochs 20 --device auto --seed 42
python -m monolith generate --workload matmul --count 50
python -m monolith discover --workload matmul --budget 200
python -m monolith benchmark --budget 200
```

All commands share `runs/monolith-v0/` by default, except `smoke-test`, which uses
`runs/monolith-v0/smoke/` to protect a full experiment. Set `--run-dir PATH` after
any command to select another experiment. Train requires a generated dataset;
model generation/discovery/benchmark require a trained checkpoint. Failures are
reported, never replaced with random or template samples.
When using `--checkpoint`, novelty and held-out comparisons verify that the run's
training records match the checkpoint's recorded training digest.

The smoke test generates 64 configurations, performs real gradient updates,
checks a nonzero weight change, saves and exactly reloads the checkpoint, samples
256 learned proposals, and requires at least one feasible matmul architecture.
It writes a stage-specific failure report if any step fails. This is a functional
acceptance test, not evidence that the model beats search.

Expose workload dimensions and resource constraints directly:

```bash
python -m monolith discover --workload matmul --m 96 --n 128 --k 64 \
  --max-nodes 24 --max-area 2000 --offchip-bandwidth 32 \
  --objective energy --budget 200 --device mps
python -m monolith generate --workload elementwise --size 8192 --precision 32 --count 50
python -m monolith generate --workload reduction --size 16384 --count 50
python -m monolith benchmark --single-workload --workload matmul \
  --m 96 --n 96 --k 96 --budget 200
```

Area and energy are normalized analytical units, latency is estimated cycles,
and bandwidth is bytes/cycle. No physical units such as joules or square
millimeters are claimed. `--max-nodes` is configurable (24 by default); training
and generation must use a compatible checkpoint capacity.

Default benchmark workloads reserve matmul 96×96×96, elementwise 6,144, and
reduction 12,288. The benchmark rejects overlap with training workloads. It gives
**each of three methods 200 online calls per workload**: up to 1,800 calls total.
The methods have different proposal distributions within the shared graph schema.
Retries are capped, rejected/duplicate proposals are counted, and budget
shortfalls are explicit. The model screens a larger proposal pool with its
predictor; only the analytical evaluator determines final ranking.

For a family holdout, generate a separate run with
`--holdout-family systolic`. All topology classes containing that source family,
including compositions and parameter variants, are assigned to test. Lineage
holdout is a practical distribution shift, not proof of holding out a distinct
computational principle. `generate-data --single-workload` selects exactly the
specified dimensions instead of the default training-size mixture.

## Continue training safely

`--epochs` is the total target, so this continues a 20-epoch checkpoint to 30:

```bash
python -m monolith train --epochs 30 --resume --device auto
python -m monolith augment-data \
  --candidates runs/monolith-v0/search/monolith_matmul/candidates.jsonl
python -m monolith train --epochs 40 --resume --device auto
```

Feedback only admits evaluated feasible examples from the training workload
domain. It rejects held-out topology classes, renumberings, duplicate
configurations, held-out family lineage, and unseen benchmark sizes. Validation
and test rows remain unchanged. Resume verifies their digest and preserves the
original training-fitted normalizers, optimizer state and RNG state. Checkpoints
are Python/PyTorch artifacts: load only checkpoints you trust.

## What is implemented

- Typed directed acyclic graphs with numeric-tile and readiness-token ports,
  bounded component/link attributes, stable JSON, and separate structural,
  executable and resource-feasibility checks. Fingerprints shortlist potential
  duplicates; exact typed graph isomorphism determines identity.
- Five seed families, mutation/composition and arbitrary DAG proposals.
  Configuration count and typed-topology count are reported separately. Splits
  keep all parameter variants of a topology together.
- An analytical mapper for matmul, elementwise arithmetic and reductions. It
  routes input/output transfers, accounts for finite storage, compute precision,
  shared links/ports and off-chip bandwidth, and records placements/loads.
- A conditional graph VAE with a graph-based performance predictor, learned size,
  type, attribute and connectivity distributions, masked stochastic decoding,
  KL warm-up, reconstruction/prediction losses and train-only normalization.
- Random search, evolutionary search and predictor-screened model discovery,
  three-objective Pareto frontiers, shared-reference hypervolume curves,
  prediction error, topology/configuration novelty and nearest-training diagrams.

Read [graph and port semantics](docs/graph-schema.md),
[evaluator assumptions](docs/evaluator.md), [model/training details](docs/model.md),
and [benchmark methodology](docs/benchmark.md) before interpreting performance.
The evaluator is replaceable through a small backend interface.

## Outputs

Each run contains inspectable sources for its plots and summaries:

| Path | Contents |
| --- | --- |
| `data/dataset.jsonl` | Graphs, conditions, workload, lineage, evaluation and split |
| `data/summary.json` | Configurations/topologies, rejection counts and offline calls |
| `checkpoints/latest.pt`, `best.pt` | Weights, optimizer, RNG, schema, vocabularies and normalizers |
| `training/` | Loss history, learning curve, held-out prediction metrics, training summary |
| `generated/` | Learned architecture JSON, evaluations and top diagrams |
| `search/monolith_matmul/` | Proposal log, evaluated candidates, Pareto set, diagrams and comparisons |
| `benchmark/` | Three-method results, per-call curves, shared Pareto metrics and comparison plot |
| `smoke_summary.json` | Stage-by-stage acceptance result and observed memory scope |

Every interpretation must distinguish **new parameter configuration**, **new typed
topology relative to training**, and **better under this evaluator**. None alone
establishes a new computational principle or a manufacturable chip. The evaluator
does not model timing closure, placement, thermal effects, instruction sets or
arbitrary programs. Its deterministic mapping heuristic is not an optimal compiler.
