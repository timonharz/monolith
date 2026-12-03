"""Render the completed source-aware milestone from its immutable receipts."""
import hashlib
from pathlib import Path
from build_n4_verified_v18 import read

RUN = Path(__file__).resolve().parents[1]


def main():
    study = read(RUN / "search/sha3-theta-analysis-v1/result.json")
    confirmation = read(RUN / "search/sha3-theta-confirmation-v1/result.json")
    dataset = read(RUN / "dataset/verified-generated-search-outcomes-v3/summary.json")
    regression = read(RUN / "regression/source-aware-regression-v3/result.json")
    assert study["status"] == confirmation["status"] == "passed" and dataset["status"] == "qualified"
    assert regression["returncode"] == 0
    base = study["metrics"]["0"]
    front = study["prospectively_observed_pareto"]
    metrics = study["metrics"]
    best = min((int(k) for k, v in metrics.items() if v), key=lambda k: (metrics[str(k)]["area"] * metrics[str(k)]["operating_period_ns"], k))
    best_m = metrics[str(best)]
    area_gain = 100 * (1 - best_m["area"] / base["area"])
    throughput_gain = 100 * (best_m["rounds_per_second"] / base["rounds_per_second"] - 1)
    neural = ("old_transformer", "source_transformer", "source_edit_conditioned", "gnn_and_counts")
    conventional = ("uniform", "evolutionary", "operators", "logic_cost")
    best_neural = max(neural, key=lambda a: study["summaries"][a]["mean_hypervolume"])
    best_conventional = max(conventional, key=lambda a: study["summaries"][a]["mean_hypervolume"])
    neural_hv = study["summaries"][best_neural]["mean_hypervolume"]
    conventional_hv = study["summaries"][best_conventional]["mean_hypervolume"]
    conclusion = (f"No neural search advantage was demonstrated. The best neural arm, {best_neural}, scored {neural_hv:.8f} mean hypervolume, below or equal to {best_conventional} at {conventional_hv:.8f}."
                  if neural_hv <= conventional_hv else
                  f"The best neural arm, {best_neural}, scored {neural_hv:.8f}, above the best conventional mean {conventional_hv:.8f} on this single family; broader transfer remains unestablished.")
    ranking_table = "\n".join(line for line in (RUN / "training/source-aware-ranking-analysis-v1/report.md").read_text().splitlines() if line.startswith("|"))
    search_table = "\n".join(line for line in (RUN / "search/sha3-theta-analysis-v1/report.md").read_text().splitlines() if line.startswith("|"))
    diagnostic_table = "\n".join(
        f"| {arm} | {100 * v['area_mean_relative_absolute_error']:.2f}% | {100 * v['period_mean_relative_absolute_error']:.2f}% | {100 * v['area_ranking_tolerance_1e-08']:.2f}% | {100 * v['period_ranking_tolerance_1e-08']:.2f}% | {v['timing_brier']:.4f} |"
        for arm, v in study["reserved_family_prediction_diagnostics"]["by_arm"].items())
    pareto_table = "\n".join(f"| {k} | {metrics[str(k)]['area']:.3f} | {metrics[str(k)]['operating_period_ns']:.3f} | {metrics[str(k)]['rounds_per_second']/1e9:.6f} |" for k in sorted({0, *front}))
    body = f"""# Source-aware Graph Transformer milestone

The representation failure is repaired: all 16 AES programs now have distinct structural inputs, and harmless source changes preserve the resulting representations within measured numerical tolerance. The bounded MPS study does **not** establish transferable learned search superiority. The held-out SHA3 search evaluates actual hardware under matched budgets; the strongest observed area-delay candidate is mask {best}, with {area_gain:.4f}% lower area and {throughput_gain:.4f}% higher round throughput than its registered parent. Its discovery must be attributed to the methods that actually selected it, as shown below.

This report supersedes the representation-limit conclusions in historical sections 61–62 only where new evidence is cited. The exact preceding report is [archived](report-archives/pre-source-aware-v1/research-report.md), with an explicit [path/hash relocation receipt](report-archives/pre-source-aware-v1/relocation.json). Earlier datasets, checkpoint files, proof failures and experiments have not been replaced.

## 63. Diagnosis and structural repair

The old extractor's `_extract_hierarchy` contracts primitive Boolean and mux cells into a routing node for each module region. The model adapter then omits the region's internal witnesses. Slang/Yosys still contained the real distinctions: the original frontend is not the collision's source. All 16 old architecture graphs are isomorphic to the parent and have one architecture fingerprint and one model-input tensor class. Counts recover only five classes; primitive source evidence recovers 16. Hashes are diagnostic checks, never predictive inputs. [Reproduced audit](regression/source-aware-representation-audit-v1/result.json)

The new source view retains every elaborated primitive, directed input/output port-bit incidence, individual operand order and signedness, bit widths, slices and concatenation geometry, constants and semantic parameters, hierarchical ports and module membership. Register cells retain their data/control edges. Declared memory banks retain read/write dependencies and semantic port order. Constants `0`, `1`, `x` and `z`, and undriven symbolic inputs, are represented explicitly. One existing undriven source bit is preserved rather than silently made constant. Combinational, register, memory and interface roles remain distinct. Exact literals and bit witnesses remain in the graph even though the numerical summaries supplied to the model are deliberately finite and lossy. This is not a lossless embedding claim.

The current corpus is [verified-circuit-inputs-v5](dataset/verified-circuit-inputs-v5/index.json), using schema `yosys-source-semantic-view-v4`. It contains 89 graphs, with a largest graph of 5,182 nodes. An independent raw-hierarchy enumerator checked **87,194 primitive cells, 650,152 physical port-bit incidences and five declared memory banks**, plus module-instance coverage. Graph-to-RTL reconstruction is not implemented; structural fidelity is established against independently enumerated RTL/netlist evidence. [Semantic audit](regression/source-semantic-fidelity-v1/result.json)

No filename, candidate identifier, architecture hash, source-line number or candidate PPA is used as a model feature. Per-operation edit arguments are attached to the actual affected source subgraph; source selectors and IDs are retained only as audit evidence. Operand-specific geometry prevents two differently sliced operands on the same bus from collapsing. Swapping which local CRC stage receives an edit changes local conditioning even when the global operation multiset is identical.

| Structural gate | Measured result |
|---|---|
| AES source programs | 16 distinct inputs; no remaining campaign collision |
| Equal-count AES variants | Minimum embedding difference 1.263618469e-5 |
| Name/permutation numerical control | Maximum difference 7.152557373e-7 |
| Actual harmless RTL transformations | 12: comments, formatting, internal renaming and declaration reordering across AES, UART and CRC |
| Controlled structural changes | Six detected; two equivalent rewrites proved, four semantic mutations rejected |
| Different affected regions on one AES parent | Four distinct regions; minimum proposal-embedding difference 0.0014448166 after removing the numeric column cue |
| Reserved SHA3 programs | Old input: one class; source-aware and edit-aware inputs: 32 classes each |

The final model also passes the actual-source invariance and sensitivity checks, with embedding roundoff below 1e-6 for harmless transformations. Synthetic controls supply no performance labels. These gates completed before performance fitting. [Source invariance](regression/source-transformations-v3/result.json) · [Sensitivity](regression/circuit-sensitivity-v2/result.json) · [Final model checks](regression/final-source-model-v1/result.json) · [Native MPS preflight](training/circuit-mps-preflight-v8/result.json)

## 64. Model compatibility and bounded MPS learning

The encoder retains **256 hidden channels, eight attention heads, 1,280-wide feedforward layers, four primitive blocks and two module blocks**. All 72 Transformer-block tensors remain byte-identical to the original checkpoint in this diagnostic. Primitive attention is restricted to two directed graph hops, followed by module context. Explicit primitive types, semantic features, wire geometry and per-operation local conditioning extend the existing input path. Initialization, vocabulary conversion and normalization-weight conversion are recorded. Checkpoint loading rejects mismatched feature names, schemas, attention radius and operation-region semantics.

| Component | Exact parameters |
|---|---:|
| Historical encoder | 6,042,434 |
| Final source-aware encoder | 6,126,905 |
| Original typed matrix decoder, unchanged | 2,320,131 |
| Source encoder plus original decoder | 8,447,036 |
| Each performance readout | 8,291 |
| Source encoder plus readout used in SHA3 ranking | 6,135,196 |

The small encoder increase comes from input semantics and vocabularies, not greater depth or hidden width. Fold-specific vocabularies yield encoder counts from 6,118,578 to 6,126,889; the all-development final encoder has 6,126,905 parameters. The original matrix decoder is preserved and is **not** represented as having learned to emit SHA3 programs. The search ranks a finite constrained typed sharing grammar. [Checkpoint audit](regression/source-aware-checkpoint-audit-v1/result.json) · [Versioned model](training/wire_graph_transformer_v8.py) · [Final frozen encoder and heads](training/source-final-policies-mps-v1/result.json)

The diagnostic uses **76 relative outcomes from 89 qualified architectures**: 13 authentic alternatives and 63 verified UART/CRC/AES descendants. Four conservative provenance groups keep parents, descendants and shared authors together. The original eligibility flags are unchanged; a separate manifest admits development use. Each fold fits metadata on its training components, reserves the next component for validation without hyperparameter tuning, and reports the excluded component. AES influenced the representation and is development evidence throughout. The reserved FreeCores family was excluded from vocabulary fitting, normalization, optimizer updates and earlier checkpoint ancestry. [Development manifest](training/source-aware-development-manifest-v1/manifest.json) · [Independent source reservation](source-expansion/heldout-freecores-sha3-reservation-v1/reservation.json)

Five arms use identical 8,291-parameter readouts, three seeds (11, 23, 37), and 32 AdamW updates (learning rate 0.001, weight decay 0.01). They separately predict log area ratio, log period ratio and timing feasibility at the reference clock. The loss combines normalized regression, 0.25-weighted within-parent pair ranking and 0.25-weighted feasibility cross entropy. Provenance components and parents receive balanced weights. Full latency, cycle-count and throughput measurements remain in the manifest; area/period dominance is not mislabeled full throughput Pareto superiority for mixed-cycle tasks. Operator-count and width-weighted structural rules are also reported without fitting.

**Only the readouts were optimized.** Encoder and decoder optimizer updates are zero; no large training or RL campaign ran. This isolates useful signals in repaired frozen features under a matched head budget. It does not demonstrate an end-to-end learned circuit encoder, and the changed local-attention rule is not separated from the input repair by an additional attention-only ablation.

All 60 fits ran on native **MPS with CPU fallback disabled**. Float64 normalization was computed on CPU before float32 tensors moved to MPS. Encoding took 243.199 s; readout fitting took 2.504 s; the complete study took 253.959 s. Means across the three initialization seeds follow; errors are absolute relative errors, and ranking scores use within-parent pairs with half credit for ties.

{ranking_table}

The new source representation improves AES development ordering but worsens its area error and feasibility calibration. UART timing ordering improves while area ordering reverses. Processor/multiplier/CRC and matrix results are also mixed. Matrix has only two relative examples from different reference parents and therefore no within-parent ranking pairs. These results do not meet the intermediate criterion of reliable transferable prediction improvement. Full per-seed errors, dominance classifications, pair counts, calibration bins and descriptive ranges are preserved in the [analysis](training/source-aware-ranking-analysis-v1/result.json) and [training receipt](training/source-aware-ranking-mps-v2/result.json).

Independent MPS replay compared 60 heads and 1,140 predictions. Maximum prediction difference was 4.28121e-7, maximum weight difference 3.91155e-8, and maximum loss difference 4.76837e-7. One near-tied AES timing pair changes half credit because the original 1e-8 tie threshold is smaller than the measured numerical variation. The result is numerically reproduced within 1e-6, not bit-identical; no improvement claim relies on that pair. [Replay comparison](regression/source-ranking-replay-v1/result.json)

The requested discarded full-encoder training benchmark used identical initial weights and one real AES graph: CPU median **43.321 ms** versus MPS **22.968 ms** per forward/backward/AdamW step, a **1.886×** MPS speedup. Eight optimizer steps per backend were discarded. Policy training did not use those weights. Current v8 inference across the 16 AES programs was near parity: CPU median **14.968 ms**, MPS **14.799 ms**; these are small, workload-dependent samples, not a universal GPU speedup. The largest 5,182-node graph passed MPS inference in 0.817 s. [Backend benchmark](training/source-backend-benchmark-v1/result.json) · [Inference receipt](training/circuit-mps-preflight-v8/result.json)

That optimizer benchmark uses authentic node-kind cross entropy, with dropout disabled equally on both backends. It is not a CPU-versus-MPS speed comparison for the much smaller performance-readout fits.

A separate versioned runner accepts explicit `--device mps` or `--device cuda`, dispatches synchronization to that backend, and verifies gradient placement. CPU inference remains supported. Its one discarded MPS head replay differed from the original predictions by at most 7.74443e-8; CPU/MPS inference differed by 9.53674e-7. The original study and sealed policies remain unchanged. CUDA hardware was unavailable, so only its dispatch and rejection of unavailable devices were tested; no CUDA performance or numerical-equivalence claim is made. [Portable runner](training/run_source_aware_ranking_v3.py) · [Backend parity receipt](regression/source-portable-backend-v1/result.json)

## 65. Prospective hardware search on an independent family

The held-out source is [FreeCores SHA3](https://github.com/freecores/sha3), Apache-2.0, Homer Hsing, commit `c25a5befc75e8f8392fdbff040165428b2f54bfd`. The measured boundary is its actual **1600-bit Keccak round**, with a declared common one-stage output-register adapter, not an entire SHA3 accelerator. Throughput means **rounds/s, not hashes/s**. Inputs and round constants are arbitrary; reset and valid may vary on every edge; accepted transactions remain ordered and can be consecutive. The interface has no output backpressure. Every design has latency one edge and initiation interval one.

The upstream function uses round-constant bits 0, 1, 3, 7, 15, 31 and 63. Other bits of the 64-bit constant port are ignored, as in the actual source and independent oracle; proofs permit arbitrary values on all port bits.

The finite menu consists of 31 nonempty typed column-parity-sharing programs plus the unedited parent. All 32 source functions passed full 1600-output equivalence before physical evaluation. A wrong parity source and three malformed scripts were rejected. A separate temporal-induction harness proves the common transaction wrapper with arbitrary reset/valid sequences and rejects data/valid mutations. [Menu](search/sha3-theta-source-v1/result.json) · [Inductive contract](search/sha3-theta-source-contract-v1/result.json)

Final policies were fit on the same 76 development examples and frozen before any held-out PPA. Seed 11 was fixed prospectively. Static neural and heuristic orders and seeded random starts were sealed; adaptive evolution was restricted to its own earlier charged results. Parent PPA context was unavailable when sealing, so every neural arm used the fixed training mean for those two context channels. This is an explicit limitation, not measured candidate information. Policy replay reproduced input hashes, scores and orders exactly. [Protocol](source-expansion/sha3-theta-search/search-protocol.md) · [Original seal](search/sha3-theta-policies-v1/sealed.json) · [Seal replay](search/sha3-theta-matched-v1/policy-replay.json)

Eight arms, five seeds and four raw slots produced **160 charged decisions** and **{study['distinct_candidate_physical_calls']} distinct edited physical evaluations**. Repeats and parent proposals consume slots; caching never grants more proposals. The common parent is equally available. An independent audit reconstructs every adaptive choice and verifies each request preceded its physical evaluation. No post-search menu completion was used to improve policy scores. Hypervolume is the exact area union in parent-normalized area/period space against (1.5, 1.5), with the parent included; the parent alone scores 0.25.

{search_table}

![Verified hardware and matched-budget search](search/sha3-theta-figure-v1/sha3-search.png)

**{conclusion}** The edited physical evaluations consumed {study['physical_runtime_seconds']:.3f} s in aggregate; the recorded campaign artifact interval was {study['observed_campaign_wall_seconds']:.3f} s, including driver overhead. The latter is a filesystem-observed interval, not a separate monotonic timer. These runtimes exclude final confirmation, common-parent diagnosis and model fitting.

Five seeds on this one family are not five independent hardware families, and static methods repeat the same order. Their ranges describe search randomness only. Per-seed proposal lists, complete verified metrics, Pareto fronts, exact rational hypervolumes, raw qualification rates and paired win/tie/loss counts appear in the [matched-search analysis](search/sha3-theta-analysis-v1/result.json). The original search ledger remains [available](search/sha3-theta-matched-v1/result.json).

The edit-conditioned arm selected program 28, which measures **17,943.030 area units at 0.751 ns**: **6.2565% less area and 0.9321% higher round throughput** than the parent. Its frontier exceeds the original Transformer on this family, but loses to uniform in all five trials, to evolution in three of five trials, and to both structural heuristics in all five trials. This is a real verified improvement over the parent, not the requested advantage over conventional search. That learned selection was also rebuilt independently. [Learned-choice confirmation](search/sha3-theta-neural-confirmation-v1/result.json)

Post-hoc prediction diagnostics on the 26 prospectively measured edits follow. This union was selected by the search methods, so it is not an unbiased full-menu test. No policy was changed after this analysis. There are 325 non-tied area pairs, 318 non-tied period pairs and seven true period ties. Prediction-tie tolerances of 1e-8 and 1e-6 produce the same scores here.

| Method | Area error | Period error | Area ranking | Period ranking | Timing Brier |
|---|---:|---:|---:|---:|---:|
{diagnostic_table}

The source-aware models rank area substantially better than the collapsed old inputs, and edit conditioning improves area prediction error on this measured subset. Timing errors and calibration worsen, and the completed hardware search still favors conventional methods. These partial gains do not establish reliable multi-objective transfer.

| Program (mask) | Area, library units | Qualified period, ns | Billion rounds/s |
|---|---:|---:|---:|
{pareto_table}

The observed global frontier is **{front}**. The strongest observed area-delay candidate is mask {best}. This frontier is over prospectively measured candidates, not an exhaustive physical census of all 31 legal edits. The simple operator/logic-cost rules explicitly test complete sharing first; any corresponding improvement is engineering-rule success, not neural invention. A numerical neural advantage is reported only if the completed conventional-search comparisons support it; the detailed method table is authoritative.

Every admitted final Nangate45 map has nonnegative setup/hold slack, zero max-capacitance/max-slew/max-fanout violations and valid clock checks. BUF_X1 drive, 5 fF output load, the same uncertainty/I/O assumptions and the 5K wire-load model remain unchanged. The qualified period is rechecked, not just inferred from a loose 100 ns reference clock. This is pre-layout generic-library timing, not routed silicon frequency; no power or energy label is available.

Physical verification covers all 1,601 state bits. A structural check requires one common positive-edge clock, no state feedback or combinational clock dependency, no hidden state and registered outputs independent of current inputs. A universal SAT miter then compares the complete next output state, valid and ready against the actual upstream function. This composes for arbitrarily many transactions after the first sampled edge; it is not a short zero-initialized bounded proof. Both intentional data and valid corruptions are rejected for every final map. Source and mapped simulations use the same independent mathematical round oracle over 256 cycles, 198 accepted transactions, 144 consecutive accepts and reset interruptions. The oracle itself reproduces three complete SHA3-256 hashes against Python hashlib. [Qualification checker](source-expansion/sha3-theta-search/verify_outcome.py)

The parent and every reported observed Pareto point were freshly synthesized, proved, simulated and timed in separate confirmation directories. Sources, raw/final netlist bytes and every reported metric reproduced exactly. These extra calls are confirmation only and never add search slots. [Independent confirmation](search/sha3-theta-confirmation-v1/result.json)

## 66. Data release, failures and remaining limits

The new generated-outcome release contains **{dataset['records']} records**, adding **{dataset['new_records']} qualified SHA3 edits** to the earlier 63 UART/CRC/AES rows. The earlier JSONL is preserved as an exact byte prefix. Each new record pairs original-source provenance, explicit wrapper, typed edit, hierarchy and primitive graph, complete verification, exact mapped netlist, area/period, latency/throughput and evaluation runtime. This adds one independently reserved source family to the generated search evidence, not one family per edit. The authentic v22 corpus remains 13 pairs / 26 architectures; no generated wrapper is relabeled an authentic architecture pair. Current SHA3 benchmark training flags remain false. [Dataset](dataset/verified-generated-search-outcomes-v3/summary.json) · [Admission audit](dataset/verified-generated-search-outcomes-v3/quality-audit.json)

Failed attempts remain inspectable. Early graph preflights exposed representation insensitivity; the source-renaming control initially damaged numeric literals; memory and operand-specific geometry required explicit later schema revisions. The first ranking attempt failed on a GNN loader adapter before any optimizer update. Initial SHA3 proof plumbing used positional ports after JSON ordering changed them; named ports and `check -assert` fixed the harness. A Yosys debug-only `$scopeinfo` cell is allowed only with zero hardware connections. Mapped Icarus simulation timed out at 30 and 120 seconds; identical models/workloads passed Verilator. A first Verilator negative-control harness printed success after `$finish`; the final parser gives any counterexample precedence and requires all 198 accepted responses. One campaign startup passed an integer subprocess argument and failed before launching EDA; the corrected driver reused that same charged request with zero additional proposal credit. All unqualified parent receipts and failed controls remain separate from the final qualification.

The complete relevant regression suite passed **211 tests and nine subtests**. New tests reject faulty transition assumptions, contradictory simulation logs, incorrect rectangle-union scores and six forms of provenance/measurement corruption. [Regression](regression/source-aware-regression-v3/result.json) · [Checkpoint validation](regression/source-aware-checkpoint-audit-v1/result.json) · [Frozen replay preflight](regression/source-aware-reproduction-preflight-v1/validation.json) · [Exact reproduction commands](source-expansion/sha3-theta-search/reproduce.md)

**Minimum success is achieved:** meaningful circuit differences reach the existing Transformer and its edit-conditioned representation. **Intermediate success remains unestablished:** development ranking gains coexist with larger errors and failures in other families. The strong criterion requires learned selections to beat conventional methods under matched hardware budgets; this report does not infer that from observable inputs or better surrogates. The current model ranks a small sharing grammar and does not invent an unrestricted processor architecture.

The next justified milestone is more independently qualified parent/edit campaigns, followed by a bounded encoder fine-tuning ablation that separates topology, attention locality and edit conditioning while preserving provenance groups and an untouched final family. The finite constant/wire summaries, small number of independent groups, frozen new embeddings, missing held-out parent context, near-tie numerical sensitivity, fixed technology and pre-layout timing remain explicit limitations. Larger parameter counts or expensive RL are not supported by this evidence.
"""
    destination = RUN / "source-aware-milestone-report.md"
    if destination.exists():
        raise FileExistsError(destination)
    report = RUN / "research-report.md"
    old = report.read_bytes()
    relocation = read(RUN / "report-archives/pre-source-aware-v1/relocation.json")
    assert hashlib.sha256(old).hexdigest() == relocation["sha256"]
    assert old == (RUN / "report-archives/pre-source-aware-v1/research-report.md").read_bytes()
    destination.write_text(body)
    report.write_bytes(old + b"\n\n" + body.replace("# Source-aware Graph Transformer milestone", "## Source-aware milestone update", 1).encode())
    print("Wrote completed source-aware milestone and preserved historical report prefix", flush=True)


if __name__ == "__main__":
    main()
