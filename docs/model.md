# Monolith v0 learning system

Monolith is trained from scratch on locally evaluated graphs. It is not a language
model, uses no pretrained weights, and does not interpret architecture names or
seed families as performance targets.

The default conditional graph variational autoencoder has three directed
message-passing layers, hidden width 128, and latent width 64. Incoming and outgoing
messages are distinct. Node types and categorical component attributes, plus link
bandwidth and edge kind, enter the encoder. Mean and max pooling feed the Gaussian
posterior and a separate graph-conditioned performance predictor. The actual
default parameter count is **1,251,277**; every run records its own count.

The decoder predicts size, internal node types, all four bounded attributes, edge
presence, link bandwidth, and data/readiness edge kind. Learned slot embeddings
allow different connectivity decisions for each position. A Gaussian prior and
categorical/Bernoulli samples supply stochasticity. It never selects a stored
template or falls back to random architecture generation after model failure.

## Conditions and reconstruction

There are 13 conditioning features: workload type, log dimensions and precision
(eight features), log area allowance, maximum nodes, log off-chip bandwidth, and
latency/energy objective one-hot. The dataset assigns each evaluated graph a
workload, a resource envelope, and a sampled requested objective; both objective
labels use the measured evaluator targets. This does not constitute reinforcement
learning or prove that the decoder has learned to favor an objective. Discovery
uses the trained predictor to screen samples for the requested objective and ranks
final candidates using the evaluator.

Condition means/scales and log1p latency/energy/area target normalization are fitted
only on training records, stored in the checkpoint, and kept unchanged on resume.
Constant training features use unit scale, so a previously unseen budget cannot
explode because of division by a tiny empirical variance.

Graphs use the graph module's consistent topological order with typed attributed
neighborhood refinement. Symmetric node permutations are immaterial; rare
nonautomorphic nodes indistinguishable by the refinement can still produce
different reconstruction order. This is a v0 modeling limitation, not a novelty
loophole: exact graph isomorphism separately governs corpus splits and discoveries.

Training uses size and node cross entropy, averaged attribute cross entropy, edge
binary cross entropy, bandwidth and edge-kind cross entropy, Gaussian KL, and
smooth-L1 prediction loss. Padding is excluded from every reconstruction term;
link attributes are trained only for present edges. KL weight warms linearly over
ten epochs to 0.05. AdamW, float32, default batch size 32, and gradient clipping at
norm 1 are used. Validation loss is observed every epoch. Held-out prediction
MAE, RMSE, MAPE, and R² are saved, including explicit empty-set results where a
small dataset has no examples.

## Decoder grammar

Source and sink I/O occupy the first and last slots. Size is sampled in 3..N;
all internal node types are sampled from learned logits. Capacity is masked to
zero for nonmemory components and positive categories for memory. Acyclic
direction and port legality are masked. Each data node samples a predecessor
from legal earlier data nodes, and nodes lacking a successor sample one from
later data nodes. Controls sample readiness links. Optional legal links and their
kinds are then sampled. These are constrained decoding decisions, not repair of
an already generated graph. They guarantee source-to-sink structural connectivity
but do not guarantee sufficient memory, compatible precision, executable routing,
or resource feasibility. All sampled proposals are returned to the caller and
all failures are counted there.

The grammar's required links are part of the sampling distribution; the independent
edge reconstruction likelihood is an approximation to that constrained distribution.
This mismatch and possible posterior collapse are reasons to test larger datasets,
learning curves, and baseline performance before interpreting novel samples.

The predictor scores the **actual re-encoded sampled graph**, not just its latent
vector. The generator never calls the evaluator internally, and predicted metrics
never replace measured evaluator values in final ranking.

## Checkpoints, resume and hardware

`checkpoints/latest.pt` contains weights, model configuration, full graph schema
and ports, type/attribute vocabularies, normalizers, evaluator version, optimizer,
random states, epoch history, and train/held-out corpus digests. `best.pt` is
selected by validation loss. Load only trusted local checkpoints, since optimizer
and random-state restoration uses PyTorch's general checkpoint loader.

`--resume --epochs 30` trains an epoch-20 checkpoint for ten additional epochs.
Appending approved training records is allowed, but changing any held-out record
raises an error. The trainer also rejects exact typed topology overlap between
splits, including differently attributed versions. Existing normalizers remain fixed. Seeding controls Python,
NumPy, PyTorch and MPS; cross-device bitwise reproducibility is not promised.

`auto` prefers MPS when available. An explicit unavailable MPS request fails.
Sampling discrete actions on CPU avoids accelerator-specific categorical operator
gaps; neural network work stays on the selected device. A default four-thread CPU
pool can be changed with `MONOLITH_TORCH_THREADS`.

The 10–12 GB figure is a memory **target**, not a claim of measured training peak.
Reports separately record process-lifetime peak resident memory and, on MPS,
current allocated memory. Neither isolates peak training-device usage.
