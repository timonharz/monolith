# Inspecting saved v0.3 discoveries

`monolith.architecture_inspection.inspect_architecture_discoveries(run_dir, campaign_name="main")` analyzes saved proposal journals. It performs no generation, training, simulation, synthesis or timing work, and never mutates a candidate. Its outputs are under `architecture-inspection/<campaign>/`.

For each matrix size it selects two candidates, when available:

1. The trained candidate with the lowest eligible execution-time estimate.
2. The trained candidate with the lowest eligible execution-time estimate whose conservative computation-strategy class is absent from the audited training observations.

Eligibility requires complete evaluation, passed functional verification, successful mapping, a passed mapped-resource budget, closed sequential timing, and a consistent execution time equal to observed cycles × operating period. A transaction cannot finish before its explicit schedule. Cached search ranking flags are insufficient. Selection across search seeds is descriptive and does not replace paired, multi-seed performance analysis.

The strict competitive selections remain in `summary.winners`. Timing failure does not erase independently verified computational structure: `summary.structural_analysis` separately counts **all** valid, functionally verified, mapped and resource-admissible trained proposal records. It splits closed timing from unclosed or unknown timing, records competitive eligibility separately, and counts candidates with the exact mixed-computation witness and an absent audited source strategy class. A separate body-digest count prevents repeated proposals from being mistaken for distinct architectures. The full per-candidate witness audit is `structural-candidate-analysis.json`.

The additive `method_structural_analysis` applies the same witness test to all five search methods, with per-size and per-method record counts, distinct bodies and timing-closure counts. This distinguishes combinations enabled by the common constructive grammar from evidence attributable to neural learning. Body identity is not an isomorphism class or an independent source family.

When a matrix size has no competitive trained winner, `summary.structural_examples` exports the trained structural candidate with the fewest recorded transaction cycles (missing observations sort last, ties use the saved record path). This is an explicit inspection selection, **not fastest execution**: without electrical closure a cycle count has no supported clock-period conversion. These examples include full/active graphs, source comparisons, program/resource facts and the entire saved timing evidence, including electrical violations. They never enter `winners`, the competitive novelty summary, or execution-improvement percentages. Structural witnesses alone receive no promising-discovery verdict.

Each selection exports the unchanged full attributed graph, an active analysis projection, the nearest observed source region, the strongest conventional generated graph, and a structured `inspection.json`. The projection preserves contributing nodes, transfers and original operation indices; it is an inspection artifact, not a repaired independently executable design.

Nearest-source ranking uses a weighted normalized histogram distance: component kinds (35%), typed transfers (35%), hierarchy kinds (15%), and degrees (15%). This is explicitly a **structural-distance surrogate**, not exact graph-edit distance or functional distance. The report separately checks exact labeled graph isomorphism where meaningful. A generated active static graph can be compared with an observed source region's static graph, but that does not establish source activity or execution equivalence. Differences in abstraction, precision, capacity and matrix dimension are retained as comparison limitations.

Program analysis records operation dependencies, unit utilization, bank capacities, unique-address reads, broadcast savings, writes, transferred bits, port saturation and fixed-trace cycle bounds. These facts identify where time or resources are consumed. Saturation is not a counterfactual ablation proving a bottleneck, and schedule bounds do not replace saved static-timing evidence.

Component presence and unit utilization refer to declared IR resources and their instantiated RTL, followed by the explicit program's use and contribution. They are not a per-unit census of surviving mapped gates: synthesis can simplify arithmetic, merge logic or remove constant behavior. Actual mapped cell/flip-flop counts and area are reported separately; this analysis does not reconstruct high-level unit provenance after mapping or claim a placed physical implementation.

A meaningful active-organization difference receives positive evidence only when the saved, verified candidate has an unseen audited strategy class **and** an explicit output dependency witness combines a multi-cycle MAC chunk with distinct partial sums consumed by separately instantiated addition hardware. The witness lists operation indices, cycles, units and partial-sum storage. Parallel chunk execution is reported only when recorded cycles actually overlap. Dead units, dimension changes, precision changes and a new topology hash cannot establish this finding. An unseen class without the required within-output witness remains `unknown`.

The conclusion is limited to the small audited training corpus. It is neither a claim of global architectural novelty nor a new computing principle, and it does not establish that neural learning improves search. Source execution activity stays unknown; no matrix program is invented for a human reference.

The strongest conventional generated comparison uses random, evolutionary and empirical search candidates. Performance improvement percentages require matching saved library, mapping, toolchain, resource and timing settings. Original external sources and separately saved adapter evaluations remain distinct reference metadata; they are not converted into fabricated execution graphs.

`summary.json` records input hashes, unavailable selections, source-audit failures, eligible counts, winner paths, structural-example paths, and the qualified novelty finding. `meaningful_active_novelty` retains the timing-closed winner scope; `structural_analysis` is the separately labeled all-candidate structural census. Repeated selection of one candidate in both competitive categories counts as one witnessed candidate. Missing source evidence produces partial or unknown novelty results rather than treating the missing corpus as empty.

Baseline metadata comes directly from `architecture-baselines/summary.json` when available, and that file is bound in `input_artifact_sha256`. For older fixtures without this file, only the parsed `architecture_index.json#/baselines` value is bound in `input_json_context_sha256`; a referenced baseline file is additionally hashed in full. The mutable index itself is never a whole-file input hash because refreshing it embeds this inspection. Candidate, campaign and source artifact hashes remain unchanged by that refresh.

Run an inspection directly with:

```bash
python -c "from monolith.architecture_inspection import inspect_architecture_discoveries; inspect_architecture_discoveries('runs/monolith-v0.3', 'main')"
```
