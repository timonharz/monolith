# Execution-only amendment for subsequent D PPA seeds

The exact sparse full-graph MPS backward took 26.261 seconds on the 5,182-node CRC graph. Exact query-chunked attention took 8.211 seconds plus 1.259 seconds to expand the cached topology, with 5.302 GB of MPS driver allocation. The latter benchmark may overlap a small legacy fit, so it is an execution choice rather than a precise speedup claim.

Use the query-chunked backend for subsequent D PPA seeds, retaining the existing v8 two-hop mask and complete graph. Input neighborhoods expand to dense arrays; distances beyond two hops become the same masked-out value. No model dimensions, training examples, optimizer settings, early-stopping conditions or budgets change. The source structural runs and historical checkpoints remain untouched. Only the outer scheduler was stopped; C-11 had finished and D-11 had already started in the scheduling race. Preserve D-11's active sparse run rather than discard work. D-23/D-37 use train_ppa_v2.py. B/C continue the already executed train_ppa.py for consistent reproduction. Report this exact-backend difference and do not claim identical runtime across seeds.

## Final execution outcome

The paragraph above records the initial scheduling decision. The sparse D-11
attempt was subsequently stopped after slow Metal execution. Its native sample
shows a command-buffer wait, but advancing CPU time does not establish a permanent
deadlock. The retained `encoder-ppa-mps-v1/D-11/attempt-status-v2.json` supersedes
the first status description. Fewer than 100 uncheckpointed updates may have run;
their exact count is unknown, and no weights were reused.

All three accepted D runs use `train_ppa_v2.py` and the query-chunked backend in
`encoder-ppa-mps-v2/`. Each completed 500 updates. Their selected validation
checkpoints are steps 0, 100 and 0 for seeds 11, 23 and 37. The accepted campaign
total excludes the discarded sparse attempt; its cost and artifacts remain
separate. B/C and the completed structural runs were not restarted.
