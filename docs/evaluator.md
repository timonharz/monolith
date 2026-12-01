# Analytical evaluator v0.2

Monolith v0.1 uses backend `monolith-analytical-v0.2`. This corrects a mandatory
matmul operand-traffic bound in the backend used by Monolith v0. The old formula
is retained only as `evaluate_legacy_v01` for auditable comparisons; saved v0
datasets, checkpoints and results are unchanged. See
[the correction audit](v0.1-evaluator-correction.md).

The evaluator is a deterministic, inspectable approximation. Latency is in model
cycles; throughput is arithmetic operations per model cycle; energy and area are
dimensionless normalized costs. No value is calibrated to joules, watts, square
millimeters, a fabrication process, or a real M2 implementation. These scores are
suitable for testing a search procedure within this model only.

`EvaluatorBackend` is a small protocol accepting an `Architecture`, `Workload`,
and `ResourceBudget` and returning `Evaluation`. `AnalyticalEvaluator` is the
default implementation. A future simulator can replace it without changing graph
identity, training records, or search accounting; its version must differ.

## Three separate checks

`validate_graph` checks the schema, typed ports, acyclicity, and data reachability.
`check_executable` maps the workload to sufficiently precise compatible compute
units and real input/output routes. `check_budget` checks node and normalized area
limits. A connected DAG without storage, or a reduction-only DAG for matrix
multiplication, can be structurally valid and unable to execute. An executable
graph can exceed its area limit. Evaluations expose all three outcomes. Invalid
or unmappable graphs have null performance values, never fabricated scores.

## Arithmetic semantics and placement

Scalar units execute one arithmetic operation per cycle. Vectors execute `lanes`
operations per cycle. MAC units execute `2 × lanes` matmul operations per cycle
(multiply plus add); matrix units execute `2 × lanes²`. For elementwise binary
addition, vector, MAC and matrix units all execute `lanes` additions per cycle.
Scalar, vector and reduction units can execute associative sum reductions;
reduction/vector capacity is `lanes` additions per cycle. Horizontal reduction
adds `ceil(log2(min(lanes, local input count)))` cycles. The workload precision
must not exceed the arithmetic unit's configured precision. No conversion,
approximate arithmetic or precision-dependent correctness is inferred.

Matmul is `C[M,N] = A[M,K] × B[K,N]`, counting `2MNK` operations. Output elements
are independent tasks divided among routable compute nodes in proportion to their
arithmetic rates, with deterministic largest-remainder integer allocation. Each
node completes the entire K reduction for its output elements. Elementwise
addition similarly divides vector elements. This is a fixed mapper, not an
optimal placement solver: adding a slow route can hurt because work is still
assigned to it. That is a limitation to investigate, not a property of hardware.

Reduction partitions input values across workers. Each worker computes a partial
sum. Multiple workers are used together only when they can route partials to a
real compatible final compute node. It executes `workers - 1` additional adds and
routes one result to output. Total mapped operations equal `size - 1`. The
evaluator tries each possible final node and selects the lowest-latency mapping.
Without a merge route it chooses one unit (whose internal lanes may operate in
parallel); I/O never performs arithmetic for free.

## Legal routing and storage

A selected compute node needs an input route `io_in → memory → compute`, and a
result route to `io_out`. Only register, scratchpad, router and transfer nodes
can be interior nodes of an operand route. Another compute unit cannot silently
forward unrelated operands. Reduction partial routes explicitly permit worker
and merge compute endpoints. Routes minimize the sum of reciprocal link and
destination-node bandwidth, with deterministic tie breaking by attributed
structural refinement rather than raw node IDs. Diagnostics retain original IDs.
As with reconstruction ordering, rare non-automorphic refinement ties retain an
ID tie-break; exact isomorphism, not that order, always determines novelty.
The algorithm does
not adapt routes to traffic or solve multicommodity flow.

Capacity is bytes, and link/node bandwidth is bytes per cycle. Storage must hold
at least three workload values. A storage node's capacity is divided among
concurrent workers. If that division cannot hold a minimal tile, compute is
serialized into enough storage batches. For matmul the square tile dimension is
`floor(sqrt(bytes_per_worker / (3 × bytes_per_value)))`, limited by M, N and K.
Input traffic per output partition starts from `2 × output_elements × K / tile`
values and its proportional share of global inputs. It is also bounded below by
`K × min(r + c)` values, where `1 ≤ r ≤ M`, `1 ≤ c ≤ N`, and
`r × c ≥ output_elements`. A worker producing distinct output positions must
receive the full A rows and B columns those positions reference. The proportional
share alone was insufficient for small worker shards and incorrectly implied
free cross-worker operand reuse. This necessary bound is optimistic: independently
optimal worker shapes need not form a disjoint global output partition. The
mapper still does not construct a globally consistent tiled partition, so this
is not a conservative physical-performance guarantee. Outputs are written once.
Larger storage can improve
reuse. Elementwise reads two values and writes one per element. Reduction reads
each input value once, sends one value per partial, then writes one final value.

There is no multicast, shared cache reuse across workers, cache coherence,
virtual memory, deadlock model, fabrication layout, analog timing, thermal model,
or compiler. Register and scratchpad differ in cost/capacity, not cache policy.
All local capacities and bounded links are checked in graph schema validation.
Control edges are readiness-token channels; workload scheduling supplies readiness
and v0 does not assign separate control traffic. Unused channels can therefore
change typed topology without changing runtime; novelty alone is not utility.

## Shared resources and cycle accounting

The aggregate tiled schedule has input, compute, optional partial-transfer,
merge-compute, and output phases. This is aggregate service accounting across
tiles, not an assertion that the whole input resides in memory at once. Each
phase sums bytes on every traversed link before dividing by link bandwidth.
A transit node's shared service port handles received plus forwarded bytes.
All input/output transfers also share the configured off-chip interface.

Transfer phase cost is the maximum of link, node and off-chip service times,
plus one startup cycle per hop along its longest active path. Compute phase cost
is the maximum worker arithmetic time, including storage batching. Phases are
added; overlap between input, arithmetic and output is not modeled. This
conservative schedule avoids promising ideal overlap, but cannot resolve packet
timing, queue occupancy, arbitration, or fine-grained stalls. Utilization is
mapped arithmetic divided by total compatible arithmetic capacity times latency;
unused compute lowers utilization. `details` records every assignment, path,
phase's link/node byte totals, service times, storage partition and energy term.

Area is a sum of compute lane costs (quadratic in matrix width), SRAM capacity,
port bandwidth and link bandwidth. Energy adds arithmetic work, link byte-hops,
memory service bytes, off-chip bytes and area-times-latency static cost. Constants
are deliberately visible in `evaluator.py`, arbitrary and monotone; they are not
training labels based on a template family. Metadata never affects evaluation.

## Wiring acceptance example

`wiring_demonstration()` returns two architectures with the exact same component
inventory and edge-bandwidth multiset. Both have two vector units, a scratchpad,
two routers, and I/O. In the first, both vector branches consume a shared one-byte
per-cycle ingress link; the wide router feeds an unused bypass. In the second,
the wide router feeds both vector branches and the narrow link feeds the bypass.
For 4,096 elementwise additions at 32-bit precision with 256-byte/cycle off-chip
bandwidth, this version predicts:

| Wiring | Latency (cycles) | Dominant phase/resource |
|---|---:|---|
| Shared narrow ingress | 34,884 | Input / link 1 → 2 |
| Wide ingress feeds compute | 2,372 | Compute |

Each branch needs 16,384 input bytes. The shared link is charged 32,768 bytes and
32,768 service cycles; the branches cannot each receive its full capacity.
`tests/test_evaluator.py` asserts both the wiring distinction and this aggregate
capacity constraint. These examples validate the stated model's behavior, not
its physical accuracy.
