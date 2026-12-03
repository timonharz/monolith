# Graph Transformer training campaign

December 3, 2026. **Training completed on native Apple Silicon MPS. Additional
training improved structural reconstruction, but did not establish a reliable
learned architecture-search advantage.** The source-aware PPA model transferred
poorly to UART, and the typed decoder underperformed conventional search.

## Data and training

The campaign reused 360 provenance-qualified structural views, with 288 for
training and 72 SERV views for validation. These carry no PPA labels. Structural
objectives mask operation type, role and direct features, and reconstruct
dependencies removed from the input graph. Genuine source views remain together
by family; port positions, primitive parameters and memory declarations are
preserved. The six architecture-only observations explicitly mask missing
primitive geometry. No new source repositories were downloaded.

The campaign reuses the previously validated source-circuit adapter: all 16 AES
programs have distinct inputs, including variants with identical operator counts.
Its existing controls cover 12 harmless RTL changes across AES, UART and CRC
(comments, formatting, internal renaming and declaration reordering). These are
representation controls, not additional performance-training examples.

Verified PPA data contains **82 relative outcomes over 98 architectures**:
76 transaction comparisons, one arbiter comparison and five combinational
comparisons. The split uses 61 training and 21 UART validation outcomes.
Related edits share parent/provenance groups. Combinational propagation delay
has its own target; absent latency, throughput and power are never invented.
The 41 source measurements without paired verification remain excluded as
new PPA targets. Historical warm-start checkpoint ancestry is retained.

Three seeds—11, 23 and 37—compare the original frozen model (A), supervised
continuation (B), legacy structural pretraining plus continuation (C), and
source-aware structural pretraining plus continuation (D). Principal dimensions
remain 256 hidden units, eight heads, four node blocks and two hierarchy blocks.
The two-layer typed decoder retains its dimensions with an explicit source-edit
argument catalog. Total trainable parameters are 8,371,214 for B/C and 8,461,196
for D, including the decoder and new prediction heads.

| Arm | New structural updates | PPA updates by seed | Selected PPA steps |
|---|---:|---|---|
| A | 0 | Frozen historical model | Historical checkpoint |
| B | 0 | 1,100 / 1,000 / 1,700 | 700 / 500 / 1,300 |
| C | 1,000 per seed | 1,500 / 1,500 / 1,500 | 1,200 / 1,400 / 1,500 |
| D | 1,000 per seed | 500 / 500 / 500 | **0 / 100 / 0** |

The completed campaign totals **6,000 structural and 9,800 PPA updates**.
All six encoder blocks were optimized. Two microexamples contribute to each
PPA update. Parent context is recomputed with the current encoder, with gradients
stopped on the reference branch; candidate graphs train the encoder. PPA uses
complete graphs, including the largest 5,182-node CRC design.

Stopping uses UART validation only. For two D seeds the pre-fine-tuning
checkpoint performed best; those results are retained. The trained decoder is
selected separately by validation edit likelihood. Source-aware structural
dependency accuracy reached approximately 88–89% on SERV, but this is stopping
evidence from one historically examined family, not a fresh generalization test.

![Structural training and validation losses](research/encoder-structural-losses.png)

Solid lines show validation; dashed lines show the training objective. The
source-aware operation vocabulary is richer, so absolute C/D losses are not
directly comparable. D retains a substantial train/validation gap.

![PPA training and validation losses](research/encoder-ppa-losses.png)

These curves compare the shared regression, feasibility and Pareto prediction
loss. Training also includes ranking and edit imitation, which are excluded from
this plotted comparison. Lower training loss did not reliably lower UART loss.
The [underlying histories](research/encoder-loss-curves.json) retain every saved
validation checkpoint without smoothing.

| UART validation, mean of three seeds | Area MAPE | Period MAPE | Pairwise Pareto accuracy | Timing Brier score |
|---|---:|---:|---:|---:|
| B | 52.55% | 16.75% | 35.26% | 0.2508 |
| C | 49.99% | 15.42% | 6.84% | 0.2539 |
| D | 48.74% | 14.43% | 5.79% | 0.2601 |

The requested **minimum-width heuristic** ranks the 20 legal UART widths with
98.95% area and 95.24% period pairwise accuracy. Its one area-first proposal,
width 4, is the measured area minimum (175.028 units, 0.541 ns). Eight of nine
trained policies choose the same width; D seed 11 chooses width 23 (377.454 units).
Width 5 has the best measured period, 0.521 ns, showing that minimum area and
minimum period differ. This is a
[post-hoc validation diagnostic](research/encoder-minimum-width.json), since UART
already controlled checkpoint selection. It provides no independent search win.

## Hardware-search result

Each method receives four raw proposals for each of three seeds: **120 slots**
total. Checkpoints and static orders were frozen before this campaign opened
candidate PPA receipts. The SHA3 family had already been examined in earlier
work, so this is a **development replay**. All methods use the same specification,
Nangate45 constraints and receipt cache. Twenty-two distinct edited designs and
the common parent were independently checked against their existing evidence;
no new physical evaluations were required.

| Method | Mean area/period Pareto hypervolume |
|---|---:|
| Uniform | 0.29941214 |
| Evolutionary | 0.29930105 |
| Operator count / logic cost | 0.30853159 |
| Existing GNN | 0.29629657 |
| A: frozen Graph Transformer | 0.28007831 |
| B: supervised continuation | **0.30943665** |
| C: structural + supervised | 0.30898412 |
| D: source-aware + supervised | 0.30898412 |
| D: typed-decoder likelihood | 0.27967776 |

Hypervolume uses normalized area and qualified period with reference (1.5, 1.5);
the common parent scores 0.25. B beats uniform in all three trials, but its mean
gain over the count heuristic is only about 0.29%. A post-hoc, untrained heuristic
that alternates both extremes of operator count selects `[31, 1, 15, 2]` and
scores **0.30988917**, matching or exceeding the trained policies. Preserved
initial-checkpoint controls also reproduce several learned orders. These
controls do not change the sealed primary result; they limit its attribution
to learning.

On the 26 previously measured SHA3 variants, prediction quality is mixed:

| Mean of three seeds | Area MAPE | Period MAPE | Area rank accuracy | Period rank accuracy | Timing Brier score |
|---|---:|---:|---:|---:|---:|
| Frozen A | 6.87% | 4.12% | 50.00% | 50.00% | 0.2692 |
| B | 5.31% | 3.00% | 63.13% | 46.54% | 0.2554 |
| C | 4.66% | 1.58% | 63.13% | 39.62% | 0.2573 |
| D | 3.34% | 1.95% | 86.36% | 49.48% | 0.2476 |
| Existing GNN | 4.01% | 1.44% | 10.62% | 46.54% | 0.2501 |

D improves area ordering in this selected development subset; timing ordering
remains near chance. The subset is not a random sample of all legal programs.
Per-seed results and Pareto metrics remain in the machine-readable summary.

The selected known hardware includes an area reduction from 19,140.562 to
17,291.596 Nangate45 library units (9.66%) with a qualified period of 0.745 ns
versus 0.758 ns for the parent. Another selected design reaches 0.743 ns with
18,862.592 area units. These are existing verified modifications of one registered
Keccak round, with one-cycle latency and initiation interval one. They are
pre-layout estimates, not power, routed-silicon, or complete-hash throughput claims.

## Runtime, failures and validation

All accepted neural updates used MPS, without CPU fallback. A controlled
source-encoder update benchmark measured 445.8 ms on CPU and 305.0 ms on MPS
(1.46× speedup); benchmark weights were discarded. Query-chunked attention
preserves the source model's two-hop mask and complete graph. Forward and gradient
parity controls pass. Its largest-graph MPS update took 8.21 seconds in a separate
check; that timing may include concurrent legacy training.

PPA throughput ranged from 10.59–11.58 updates/s for B/C and 2.20–2.51 for D.
Sampled MPS driver allocation peaked at 12.05 GB; this includes cached memory
and is not an exact allocator high-water measurement. Policy checkpoints are
approximately 33.5–33.9 MB. Per-seed metrics, checkpoint hashes, calibration,
latency/throughput errors and runtimes are in the
[machine-readable summary](research/encoder-training-2026-12.json).

Accepted optimizer loops total 2,126.20 seconds (35.44 minutes), excluding data
preparation, validation, benchmark and discarded-attempt overhead.

One early sparse D-11 attempt was discarded after slow Metal execution. Its
artifacts were retained; fewer than 100 uncheckpointed updates have an unknown
exact count and are excluded from the accepted total. No weights from that
attempt were reused. Preparation attempts also exposed a source-schema mismatch,
missing memory declarations and absent geometry in architecture-only views;
the corrected, versioned inputs were used for the completed runs.

**79 regression tests passed.** Rechecked hardware evidence covers 23 source
function proofs, 23 mapped transition proofs, 46 rejected formal mutants,
46 source/gate oracle simulations and 23 rejected simulation mutants. Timing
checks retain setup, hold, slew, capacitance and fanout requirements.

The final [artifact audit](research/encoder-artifact-audit.json) checked **1,826
pinned references**, all 98 complete PPA graph caches, all 15 native MPS runs,
and the 120 charged proposal slots. The earlier stopping-protocol text is retained
in a content-matching archive for its pre-optimization SERV split amendment.
An exported copy of the exact published source passed **54 tests**, with two
optional local-fixture skips. No campaign training processes remain active.

## Reproduction

The [source manifest](research/encoder-source-manifest.json) lists the published
first-party research drivers. Datasets, third-party RTL, tools, technology
libraries, model binaries and raw receipts remain local and excluded from Git.
A public clone can inspect the methods and run source-only tests; reproducing
this measured campaign requires the pinned v1 workspace artifacts.

From that workspace, the principal commands are:

```sh
T=runs/monolith-architecture-intelligence-v1/training
python "$T/encoder_campaign/train_structure_v3.py" \
  --manifest runs/monolith-architecture-intelligence-v1/dataset/encoder-structural-training-v5/manifest.json \
  --representation source --seed 11 --out /tmp/monolith-structural-replay-D11
python "$T/encoder_campaign/train_ppa_v2.py" \
  --arm D --seed 11 --out /tmp/monolith-ppa-replay-D11
python -m pytest -q tests/test_encoder_campaign.py tests/test_typed_edit_decoder.py \
  tests/test_v1_training_device.py tests/test_rtl_graph.py
```

Repeat training with seeds 23 and 37; B/C use `train_ppa.py`. Existing output
directories are never overwritten. The versioned policy-selection, sealing,
evaluation and post-hoc attribution scripts preserve their respective boundaries.
Fixed RNG seeds aid reproduction; bit-identical MPS results across runtime
versions are not claimed. The next research requirement is stronger PPA transfer
and a genuinely fresh family, rather than a larger parameter count.
