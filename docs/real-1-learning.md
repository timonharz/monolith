# Real-1: learning from authentic RTL graphs

Real-1 adds a compact masked graph-completion model alongside the existing v0
graph VAE. The v0/v0.1 network, checkpoints, simulator, and numerical code are
unchanged. The new model reuses `DirectedMessageLayer`, device selection, and
RNG utilities. With hidden size 128 and three message-passing
layers it has approximately 0.6 million parameters, depending on the observed
training vocabulary.

## Representation and scope

The inputs are connected regions extracted from elaborated, provenance-tracked
RTL. Directed adjacency may contain feedback; no acyclic v0 primitive graph is
substituted. Full module hierarchy, cell parameters, source locations, and exact
pin/net connectivity remain in extraction artifacts. Learning views contain at
most the configured number of cells and retain their parent design and family.
Thousands of regions from one CPU still count as one parent design.

Learned features are semantic Yosys cell classes, generic port roles, widths,
port counts, sequential state, and connectivity. Source file/module/cell names,
family identifiers, raw net numbers, and source hashes are not model features.
Hierarchical module instance names collapse to a generic module-instance token.
The cell and port vocabularies and feature normalizer are fitted on the training
split only. Unknown held-out cell classes are reported explicitly and cannot be
emitted by the learned vocabulary.

This model generates **local circuit completions and edits**, not complete new
processors. A completion can be syntactically plausible while changing the
function; independent EDA verification is mandatory for every candidate.

## Objectives and controls

Two self-supervised objectives use targets already present in the real graph:

1. Mask 20% of cell types, at least one per view, and reconstruct those types.
   The masked cell's numerical attributes and incident edge attributes are also
   hidden. Connectivity context remains visible.
2. Mask all incoming connections to one destination port and predict its unique
   in-region source node. The hidden net identifiers are never input features.
   Ports with multiple in-region drivers are not used as source-classification
   targets; boundary-driven ports remain visible in the full source artifacts.

The trained model, exact paired untrained initialization, and train-frequency
baseline receive identical hash-seeded evaluation masks. The saved mask digest
allows comparison. Results report node accuracy both over known classes and
over all masked targets; unknown targets count as misses in the latter. Edge
metrics include source accuracy, cross-entropy, reciprocal rank using average
ranks for ties, and binary AUC/AP over candidate driver nodes. Positive class
prevalence is included so graph-size imbalance is visible. These are graph
completion metrics, not workload speed, hardware validity, or statistical
evidence from independent chips.

## Trustworthy engineering labels

Optional supervised heads accept labels only when all these conditions hold:

- The view is explicitly marked `complete_module: true`.
- Each label has a finite `value`, `scope: "complete_module"`, `unit`, and
  `source_evaluation_id`.
- `evidence_class` is `eda_derived`, `eda_measurement`, or
  `physical_measurement`; EDA values additionally name the `tool`.
- A target uses one consistent measurement context across training records:
  evidence class, tool, unit, technology, and `conditions_id`.

For example, a measured library area of a whole module cannot supervise every
partial graph region from that module. Missing, unverifiable, partial-scope, or
incompatible-context labels are not converted to zero. A corpus without eligible
labels trains the two self-supervised objectives only. The checkpoint states
this explicitly; it does not invent latency, energy, power, or physical area.

Complete-module label metrics report MAE, RMSE, and R² where target variance is
nonzero, separately by split and family. The frequency control predicts the
training-label mean. These diagnostics retain the label's engineering unit and
do not turn structural labels into workload performance claims.

## APIs and reproducibility

```python
from monolith.real_learning import train_real_model, edit_scores

summary = train_real_model(
    "runs/monolith-real-1/data/views.jsonl", "runs/monolith-real-1/model",
    epochs=20, device="auto", seed=11, hidden=128, batch_size=32, resume=True,
)
scores = edit_scores(
    summary["checkpoint"], view, node_id,
    mask_kind="edge", dst_port="A", device="auto",
)
```

`train_real_model` accepts JSONL or a list of view records. Each trainable record
needs an explicit `train`, `validation` (`val` is accepted), or `test` split and
family/parent provenance. A parent or family crossing splits is rejected.
Common circuit motifs may occur naturally in independent families; extraction
reports exact overlap separately instead of pretending that every small gate
pattern is an independent architecture.

The model saves `checkpoints/initial.pt`, `checkpoints/latest.pt`, epoch history,
control metrics, and a training summary. Dataset and configuration digests guard
resume. Every epoch saves optimizer state and independent shuffle/masking RNG
states; MPS execution remains subject to device nondeterminism. A completed
resume performs no optimizer steps. The latest checkpoint records the initial
checkpoint's hash so the untrained control cannot silently change. An exclusive
run-directory lock prevents concurrent training writers.

`edit_scores` returns raw learned logits, masks the requested target, and makes
no EDA calls. The candidate module supplies compatible-cell/port constraints and
tracks rejected proposals. `load_real_model` and `evaluate_real_model` support
independent reload and evaluation. Evaluation uses no test-fitted vocabulary,
normalization, or label statistics.

Tests use explicitly artificial, provenance-flagged fixture graphs only for
software verification. Such fixtures are not part of the research training
corpus.
