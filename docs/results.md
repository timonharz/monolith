# Monolith v0 observed validation — 2026-11-01

This records actual local execution, not projected performance. The prototype
has **1,251,277 parameters**. Python 3.11.15, PyTorch 2.15.0,
float32, batch size 32; training used MPS and the final benchmark used CPU
inference from the same trained checkpoint. In this execution environment MPS
was accessible outside the sandbox but not consistently inside it. Explicit
unavailable MPS requests failed clearly; automatic selection chose CPU when needed.

## Executed checks

- `python -m pytest -q`: **61 passed** in 4.10 seconds.
- Full dataset: **10,000 configurations**,
  **7,296 typed topologies**, 16,005 raw proposals,
  1,006 structurally invalid, and **14,999 offline evaluator calls**.
  No generation shortfall. No topology group crosses train/validation/test.
- Train/validation/test records: 8,130 / 959 / 911.
- Full training: **20 epochs, 5,100 gradient updates**, MPS,
  332.9 seconds, final training loss 3.3192.
- Process-lifetime peak RSS: **1.19 GiB**.
  This is not peak GPU allocation or isolated training memory. The 10–12 GB figure
  remains a target; current MPS allocation at report time is not a peak measurement.
- MPS smoke: 8 real updates, nonzero weight change,
  exact checkpoint reload, 256/256 structurally valid learned samples,
  **99 feasible**. CPU smoke: **76/256 feasible**.
- Resume: exact uninterrupted-vs-resumed CPU weights/history; successful MPS
  continuation from epoch 4 to 5. Feedback appended four feasible discovery
  records, kept held-out rows unchanged, preserved normalization, and resumed training.
- All requested CLI workflows were executed, including 50-sample generation,
  200-call discovery, and the full 1,800-call benchmark.

## Equal-online-budget comparison

Seed 42; each method receives 200 evaluator calls on each unseen workload size.
All nine searches completed their full budgets: **1,800 online calls**, reported
separately from **14,999 offline corpus evaluations**. The resource limits were
24 nodes, normalized area ≤10,000 and off-chip bandwidth 32 bytes/cycle. Below,
lower estimated latency is better; these are **analytical cycles**, not timings
measured on manufactured hardware.

| Held-out workload | Random | Evolutionary | Monolith | Lowest latency |
| --- | ---: | ---: | ---: | --- |
| Matmul 96×96×96 | 4,263 | 16,392 | 8,725 | random |
| Elementwise 6,144 | 5,795 | 4,074 | 2,370 | monolith |
| Reduction 12,288 | 3,273.25 | 1,728.5625 | 1,646 | monolith |

The trained model achieves the lowest best-feasible latency on elementwise and
reduction, but random search wins matmul. The reduction latency improvement over
evolution is only about 4.8%. A single seed does not establish a repeatable
learning advantage. The smoke-trained model won none of the three workloads.
The full model also does not dominate the baselines in all Pareto comparisons:
evolution has better reduction hypervolume despite Monolith's lower best latency.

| Workload | Method | Feasible designs | Unique feasible topologies | Novel feasible topologies | Pareto size | Normalized hypervolume |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| matmul | random | 139 | 123 | 94 | 19 | 0.955722 |
| matmul | evolutionary | 191 | 159 | 149 | 21 | 0.951014 |
| matmul | monolith | 191 | 191 | 190 | 17 | 0.950057 |
| elementwise | random | 121 | 115 | 87 | 10 | 0.283230 |
| elementwise | evolutionary | 189 | 166 | 160 | 18 | 0.285377 |
| elementwise | monolith | 190 | 190 | 189 | 9 | 0.288897 |
| reduction | random | 109 | 103 | 78 | 9 | 0.332984 |
| reduction | evolutionary | 177 | 151 | 139 | 13 | 0.336993 |
| reduction | monolith | 175 | 175 | 175 | 5 | 0.333668 |

Hypervolumes use a saved common retrospective reference per workload. They are
comparable within that workload's benchmark, not across workloads or runs.
Monolith draws 800 proposals per workload, screens out 600 with its predictor,
and evaluates 200. Raw validity was 100%; no repair or random fallback was used.
All three best model candidates have both new configurations and new typed
topologies relative to the **8,130 training records**. Novelty is resolved with
exact typed isomorphism after fingerprint bucketing, not node IDs.

## Prediction accuracy and wiring

On 911 held-out topology-split records (at training-domain workload
sizes), latency R² is 0.827 and MAPE is
50.5%; energy R² is 0.866,
area R² is 0.893. These are distinct from prediction
errors on the search shortlist, which are selection-biased. Substantial latency
error can make learned screening discard good candidates.

The identical-inventory wiring test predicts **34,884 cycles** when both branches
share a narrow ingress versus **2,372 cycles** when the wide route feeds compute.
The shared link is charged the combined 32,768 input bytes, so both branches
cannot independently consume its full capacity. Bottleneck changes from input
link to compute. Renumbering tests protect both novelty and deterministic routing.

## Saved artifacts

The complete local run is `runs/monolith-v0/`:

- `data/dataset.jsonl`, `data/summary.json`: corpus, lineage, splits and offline accounting.
- `checkpoints/latest.pt`, `checkpoints/best.pt`: full model and resume state.
- `training/history.json`, `learning_curve.png`, `prediction_metrics.json`, `summary.json`.
- `generated/`: 50 learned proposals, JSON/evaluations and top diagrams.
- `search/monolith_matmul/`: 200 evaluated candidates, 187 feasible designs,
  187 novel feasible topologies, Pareto and nearest-training comparisons.
- `benchmark/summary.json`, `baseline_comparison.png`: full three-method results.
- `benchmark/*/*/top/*_comparison.json`: signed typed graph changes plus source/candidate JSON.
- `smoke-mps/`, `smoke-cpu/`, `resume-mps/`, `feedback-check/`: acceptance and continuation evidence.
- `wiring-demonstration/`: identical-inventory architecture diagrams and load accounting.

Diagrams include PNG and scalable SVG versions; numeric sources are saved beside
plots. See [README](../README.md) for exact setup and reproduction commands.

## Limits and the next experiment

A **new parameter configuration**, a **new typed topology relative to training**,
and **better under this evaluator** are separate claims. None establishes a new
computational principle, physical correctness, or a manufacturable chip.

The evaluator remains uncalibrated and uses heuristic placement/routing and an
idealized bulk-synchronous schedule. Physical timing, power, area, thermals and
manufacturability were not tested. Multi-seed statistical replication and a full
held-out-family training/benchmark run have not been performed. Family holdout,
energy objectives, and feedback protections have implementation tests; the full
reported benchmark optimized latency. The objective bit is assigned randomly in
training, so the decoder has no direct optimal-policy supervision: useful
objective guidance currently comes from predictor screening and evaluator ranking.

**Next experiment:** freeze the dataset split and unseen workloads, then repeat
20-epoch training and the 200-call benchmark across five independent model/search
seeds, adding an untrained-decoder control. Compare paired best objective and
Pareto hypervolume with uncertainty intervals. This tests whether the observed
gains are repeatable and attributable to learning rather than the decoding grammar.
