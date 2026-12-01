# Discovery and benchmark protocol

`discover` and `benchmark` rank feasible designs using evaluator results. The
prediction head only orders which model proposals receive evaluator calls. A
model checkpoint is mandatory; missing or broken model inference fails visibly.
No template/random fallback and no post-generation graph repair are used.
Before learned search or benchmarking, the saved training-corpus digest must
match the supplied training reference. Using a checkpoint from another run can
otherwise turn training examples into false discoveries or hide seen workloads.
After appending feedback, resume training before using the expanded corpus as
that checkpoint's novelty reference.

All three methods share node/edge vocabularies, bounded attributes, maximum graph
size, resource budget, workload and analytical backend. Random proposals mix
direct bounded-DAG draws with the dataset generator's mutated/composed seed
designs. Direct draws cover the learned decoder's 3..max_nodes graph-size range,
all bounded attributes and legal forward data/control edges. Evolution uses an
85% mutation / 15% fresh-proposal mixture, evaluator-only tournament selection
and a 32-member best-feasible population. Monolith stochastically decodes graphs
and ranks pools with its predicted objective (penalizing predicted area excess).
The default shortlist is one quarter of the unique valid model pool. These
proposal distributions and structural priors differ, as expected for the three
search methods; no method receives different component capabilities or limits.
Benchmark preflight rejects a maximum graph size larger than the trained
decoder's capacity; reduce the common limit or train a matching decoder. A
smaller common resource limit masks the learned graph-size logits as well as
limiting both model-free methods.

Every call to `evaluate`, including a non-executable or over-budget design,
consumes the online budget. Structural rejection and attributed-isomorphism
duplicate detection do not. Reports retain raw proposal, invalid, duplicate,
unique-valid, predictor-screened, executable, feasible and evaluator-call counts.
Retries stop after `max(100, 30 * evaluator_budget)` proposals unless overridden.
Any unused evaluator budget is an explicit shortfall, not an implied successful
search. Every evaluated candidate is saved in JSONL with its graph, workload,
resource limits, evaluator version, seed and both novelty classifications.

Training corpus generation calls are reported separately as offline cost;
pretraining is not free. Random/evolutionary search do not inspect training
performance. Training data are only their novelty reference. The default test
workloads use 96x96x96 matmul, length-6144 elementwise arithmetic and length-12288
reduction, outside the generator's training size set. A semantic workload-feature
check refuses a benchmark workload already represented in training. Dataset
topology splits and an optional held-out family provide complementary tests;
these are not the same as unseen workload sizes.

The Pareto frontier minimizes latency, normalized energy and normalized area.
Benchmark curves use an exact three-dimensional dominated hypervolume with one
fixed common reference per workload: 1.1 times the maximum feasible coordinate
across all methods (at least 1). Hypervolume is divided by reference-box volume.
The full reference is saved so results are reproducible. It is a retrospective
comparison reference; do not compare normalized hypervolumes across different
benchmark runs without recomputing them under one common reference. The online
curve counts all calls, including infeasible results. When no feasible candidate
exists, the best objective is JSON null and hypervolume is zero.
Objective curves use a logarithmic vertical scale when all observed objectives
are positive, so improvements near the end are visible beside initial outliers.

The Python `run_benchmark(..., resume=True)` interface can reuse completed
per-method searches after an interruption. It validates workload, budget, seed,
evaluator version and model-checkpoint identity, recomputes training-relative
novelty if the reference corpus changed, and reports reused versus new evaluator
calls separately. Unfinished per-method searches are not resumable and should be
accounted as interrupted calls separately; they are never silently treated as
completed results.

Novelty uses order-independent fingerprints to find potential matches, then
typed graph isomorphism to decide. Configuration matching also compares bounded
node attributes and link bandwidths. Three claims remain separate:

- A new parameter configuration differs from the training configurations.
- A new topology differs from the typed training graphs, beyond node renumbering.
- Better under this evaluator requires a lower feasible evaluated objective.

None establishes a new computational principle or a manufacturable chip. The
benchmark explicitly allows random or evolutionary search to win. One seed is
useful for integration, not statistical evidence. Run repeated independent seeds
on the same held-out workloads and aggregate per-seed differences before claiming
that learning improves discovery.

Each top candidate includes architecture JSON, a directed topology diagram and
its closest training example. "Closest" means L1 distance between node-type and
directed typed-edge count histograms, not an optimal graph edit distance. Both
graphs and attribute dictionaries are saved, with signed type/edge count changes,
so this heuristic's limitations remain inspectable. Renumbering never qualifies
as novel. Model prediction errors on the evaluated shortlist are labeled as
selection-biased; held-out predictor errors from training are a separate result.
