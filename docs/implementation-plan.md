# Monolith v0 implementation plan

The supplied implementation brief is the accepted specification. Implement a local,
analytical research prototype; results are hypotheses under the evaluator, not
physical chip performance or evidence of a new computational principle.

1. Typed acyclic hardware graph, serialization, isomorphism, workload and budgets.
2. Explicit workload placement and routed-transfer analytical evaluator; verify
   connectivity sensitivity and aggregate shared-link load before model claims.
3. Seeded generation, mutations/composition, topology-grouped dataset splits.
4. Conditional graph VAE and predictor, train-only normalization, checkpoints.
5. Model discovery, equal-online-budget baselines, novelty and Pareto reports.
6. CLI integration, tests, actual gradient-update/reload/sample/evaluate smoke run.

Design choices: pure PyTorch padded tensors avoid graph-library accelerator
dependencies. A constrained stochastic decoder generates types and edges rather
than selecting templates. Analytical evaluation keeps all work local; the backend
interface allows later replacement. Parameter and topology novelty are separate.

## Shared interfaces

`monolith.graph`: dataclasses `Node(id: int, kind: str, attrs: dict)`,
`Edge(src: int, dst: int, bandwidth: int = 16, kind: str = 'data')`,
`Architecture(nodes: list[Node], edges: list[Edge], metadata: dict = {})`.
`Architecture.to_dict()/from_dict()`, `to_json()/from_json()`, `to_networkx()`.
`validate_graph(graph, max_nodes=24) -> list[str]` (empty means valid).
`canonical_order(graph) -> Architecture` returns topologically ordered IDs 0..n-1.
`topology_fingerprint`, `configuration_fingerprint`, `isomorphic(a,b, attributed=False)`.
`GraphIndex(attributed=False).add(graph) -> bool` true for new, `.contains(graph)`.
`NODE_TYPES`, `ATTR_VALUES` (lanes, precision, capacity, bandwidth), `default_attrs(kind)`.
Kinds: io_in, io_out, scalar, vector, mac, matrix, reduction, register,
scratchpad, router, transfer, control. Data edge streams carry typed numeric
tiles; control edges carry readiness tokens. Structural, executable and budget
checks are independent.

`monolith.workload`: `Workload(kind='matmul', m=64, n=64, k=64, size=4096,
precision=32)` with `to_dict/from_dict`, `features() -> list[float]`,
`ResourceBudget(max_area=10000., max_nodes=24, offchip_bandwidth=32.)`
with `to_dict/from_dict`.

`monolith.evaluator`: `EVALUATOR_VERSION`, `Evaluation` with `.to_dict()` and
fields `valid`, `executable`, `feasible`, `latency`, `energy`, `area`, `throughput`,
`utilization`, `bottleneck`, `reasons`, `details`.
`evaluate(graph, workload, budget=None) -> Evaluation`.
`check_executable(graph, workload) -> list[str]`,
`check_budget(graph, budget) -> list[str]`, `estimate_area(graph)`.
Rejected records use null metric values in JSON rather than NaN/Infinity.

`monolith.data`: `random_architecture(rng: random.Random, max_nodes=24,
family=None) -> Architecture`, `mutate(graph, rng, max_nodes=24)`.
`generate_dataset(count, seed, run_dir, max_nodes=24, smoke=False,
holdout_family=None) -> dict` writes `data/dataset.jsonl`, `data/summary.json`.
Each record has `architecture`, `workload`, `budget`, `evaluation`, `split`,
`seed`, `lineage`, `evaluator_version`, `condition` (objective latency or energy).
`load_records(path, split=None) -> list[dict]`.
Training sizes exclude benchmark workload sizes. Splits group typed isomorphism
classes; no parameter variant crosses splits. Count targets distinct configurations,
with distinct typed topology count separately reported.

`monolith.learning`: `train_model(run_dir, epochs=20, device='auto', seed=42,
batch_size=32, resume=False, max_nodes=24, hidden=128, latent=64) -> dict`,
`load_model(checkpoint, device='auto') -> (model, checkpoint_dict)`,
`sample_candidates(checkpoint, workload, budget, count, device='auto', seed=42,
objective='latency') -> list[dict]` with `architecture` (Architecture) and
`prediction` (dict). `resolve_device(device)`, `parameter_count(model)`.
Checkpoint path `checkpoints/latest.pt`. Sampling is learned stochastic decoding
only. Expose raw sampling invalids; never substitute random/template designs.

`monolith.search`: `run_search(method, workload, budget, evaluator_budget,
run_dir, seed=42, objective='latency', checkpoint=None, device='auto',
training_records=None) -> dict`; writes candidates JSONL and summary in
`search/{method}_{workload.kind}/`. `run_benchmark(run_dir, budget=200,
seed=42, device='auto', objective='latency', resource_budget=None,
checkpoint=None) -> dict`. Methods random/evolutionary/monolith use identical
schema, resource/evaluation limits; track proposal/invalid/duplicate counts and
offline training cost. Pareto uses latency, energy, area. No repair in v0.

Root owns CLI, packaging and integration. Subsystems own unit tests and module
documentation. All interfaces may be extended with optional keyword arguments.
