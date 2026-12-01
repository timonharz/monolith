# Hardware graph schema

Schema identifier: `monolith-graph-v0`. An architecture is an attributed directed
acyclic graph with one `io_in` and one `io_out`. It describes available components
and routes. The workload is a separate object containing operation type, sizes
and precision; an architecture does not embed a workload program.

| Component | Meaning | Numeric input/output ports |
| --- | --- | --- |
| `io_in` | Off-chip operand stream source | Output only |
| `io_out` | Off-chip result stream sink | Input only |
| `scalar` | Scalar arithmetic, including software-style multiply and accumulate | Input and output |
| `vector` | Independent arithmetic across `lanes` lanes | Input and output |
| `mac` | Multiply-accumulate arithmetic across lanes | Input and output |
| `matrix` | Dense tile multiply-accumulate; nominal capacity scales with lanes squared | Input and output |
| `reduction` | Associative accumulation across lanes | Input and output |
| `register` | Small local byte storage and stream transport | Input and output |
| `scratchpad` | Explicitly managed local byte storage and stream transport | Input and output |
| `router` | Stream forwarding between connected links | Input and output |
| `transfer` | Stream movement between connected components | Input and output |
| `control` | Readiness-token transport; no arithmetic or numeric operand transport | None |

The analytical backend documents exactly which workload operations it maps to
each arithmetic component. Compute nodes are not general-purpose transit routers:
the evaluator routes operands and results through transport components only.

Every component except `io_in` also accepts a control readiness-token input; every
component except `io_out` can emit a readiness-token output. An edge has kind
`data` or `control`. Data edges carry ordered numeric tile streams. A component
input can accept multiple streams; the workload mapper determines their operand
roles and counts. Control edges carry readiness tokens and cannot carry numeric
operands. Numeric precision is specified by the workload and supported component
precision; a graph path alone does not establish precision compatibility.

There is at most one edge for a source/destination pair. Port names are implicit
in edge kind (`data` means numeric output to numeric input; `control` means
readiness output to readiness input). Edges into `io_in`, out of `io_out`, self
loops and cycles are illegal. Every non-control component must occur on some
complete data path from `io_in` to `io_out`, and the whole graph must be weakly
connected. These rules do not require a compute or memory component: such a
graph can be structurally valid yet unable to execute any supported workload.

All node attributes have bounded discrete vocabularies:

| Attribute | Permitted values | Units and interpretation |
| --- | --- | --- |
| `lanes` | 1, 2, 4, 8, 16, 32, 64 | Arithmetic parallelism; interpretation depends on component |
| `precision` | 8, 16, 32 | Supported arithmetic bits |
| `capacity` | 0, 64, 256, 1024, 4096, 16384, 65536, 262144, 1048576 | Bytes; positive for storage and zero otherwise |
| `bandwidth` | 1, 2, 4, 8, 16, 32, 64, 128, 256 | Component transfer bytes per cycle |

Edges independently select bandwidth from the same bandwidth vocabulary.
Unused universal node attributes do not automatically imply evaluator speedups.
Defaults are 32-bit precision and 16 bytes/cycle; compute lane defaults are eight
for vector/MAC/matrix/reduction and one otherwise. Default storage capacity is
256 bytes for registers and 16384 bytes for scratchpads.

Three independent checks answer different questions:

1. `validate_graph`: Are types, attributes, ports, connectivity and DAG structure valid?
2. `check_executable`: Can the evaluator place this independent workload and route its data?
3. `check_budget`: Do the resource counts and normalized area fit the stated limits?

## Identity and reconstruction ordering

Stable JSON sorts nodes by ID, edges by source/destination/kind/bandwidth and
dictionary keys; it includes the schema version. Metadata stores provenance but
is excluded from identity. The topology identity includes node types, edge
directions and edge kinds. Configuration identity additionally includes all node
attributes and edge bandwidths. Increasing SRAM capacity therefore changes the
configuration without changing typed topology.

A versioned directed Weisfeiler-Lehman fingerprint selects candidate matches.
Exact typed directed graph-isomorphism checks resolve every fingerprint match,
including hash collisions. Node IDs never establish novelty, and metadata such as
template family is not a performance or topology label. Tests explicitly verify
that renumbering and shuffling a graph cannot create a discovery.

Reconstruction uses topological ordering with attributed directed-neighborhood
refinement before ID tie breaking. Symmetric interchangeable nodes have equivalent
representations. Rare non-automorphic nodes that remain indistinguishable under
refinement can retain an ID-dependent final tie break; this is a reconstruction
limitation, never the identity test. Canonical labeling by exhaustive permutation
search is deliberately avoided for the 24-node prototype.
