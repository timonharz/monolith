# Monolith v0.3 architecture representation

`monolith.architecture_graph` is separate from the earlier resource DAG and RTL graph. Its schema is `monolith-architecture-v03`.

An **observed** graph records authentic source hierarchy, arithmetic, storage, pipeline boundaries and witnessed transfers. It has no invented matrix workload or executable program. An **executable** graph specifies a signed 8-bit square matrix product with 32-bit accumulation, wrapping modulo 2³². Its physical graph and cycle schedule are separate objects.

## Physical structure and execution

`hierarchy` contains `{id, kind, parent}` groups. Physical `nodes` reference a group through `parent`. Executable nodes are banks or one-cycle `mul`, `mac` and `add` units. Banks declare `width`, `depth`, `read_ports`, `write_ports`, `role`, and optional `tensor` and `tensor_indices`. The latter maps decimal address strings to row-major A, B or C indices. Every tensor entry has one binding in this initial scope; hidden operand replication is forbidden.

Edges declare `src`, `dst`, `port`, and `width`. Unit inputs `a` and `b` require signed 8-bit banks for multiplication/MAC, and signed 32-bit banks for addition. MAC input `c` is signed 32-bit. Results use a 32-bit `write` link. Constants are explicitly `{const: 0}`.

Each program operation contains `cycle`, `unit`, `op`, operand references `{bank, addr}`, and `dst`. Reads observe the state at the start of a cycle; writes become available in the following cycle. A unit executes at most one operation per cycle. A bank's read budget counts **distinct addresses**, allowing explicit broadcast. Write conflicts and excessive write ports are errors. Input tensor banks are read-only during execution. Output collection and the external transaction protocol are handled, measured and documented by the RTL compiler.

`validate_architecture` returns validity, errors, cycles, storage and activity. `require_valid_architecture` raises on invalid input. No validator repairs a graph. The symbolic checker propagates exact polynomials modulo 2³² and requires each C entry to equal the corresponding sum of A×B products. This establishes the explicit schedule's arithmetic contract; it is not an RTL correctness or protocol proof. `execute_architecture` provides a separate integer interpreter for tests.

## Inference-only composition

`build_architecture(workload, decisions, constraints=None)` requires explicit per-output `chunk_sizes`, physical `unit_counts`, and `bank_counts`. It supports K permutations, arbitrary binary reduction trees, per-operation unit assignment, per-value bank assignment, and learned hierarchy membership. There is no architecture-template selector.

For each row-major output, a chunk of length one emits one multiplication. A chunk of length L>1 emits L MAC operations, beginning with a zero accumulator. Binary reduction nodes emit additions in postorder. Every nonfinal operation receives a temporary storage address; the final operation writes C. Unit assignment lists follow this creation order separately for each opcode. Bank assignment lists follow row-major A/B/C order and global nonfinal-operation order for temporary storage. Hierarchy bank membership lists concatenate A, B, C and temporary banks.

Omitted optional decisions are recorded as explicit deterministic defaults. The dependency-ready scheduler delays operations to honor declared ports and physical links; it does not create additional resources. An impossible operation is rejected. Graphs retain the original decisions, transformations, constraints and an explicit `authentic_source=False`, `inference_only=True` provenance marker. They must never enter authentic-source pretraining.

Resource constraints accept `max_compute_units` (`max_units` alias), `max_register_bits` (`max_storage_bits` alias), `max_banks`, and `max_cycles`. The composer checks necessary bank-storage and scheduled-cycle bounds. The compiler additionally counts its output holding registers/controller and complete transaction latency. Standalone composition has no implicit experimental resource cap; discovery supplies explicit comparable limits.

## Activity and novelty

Each physical component is classified as present, structurally connected, used by the schedule, and contributing to final C. Dead-result computations remain physically accounted for but are excluded from active graph novelty. Observed graphs have unknown dynamic activity rather than guessed activity.

`architecture_fingerprint` is a structural shortlist; `architectures_isomorphic` performs exact, renaming-aware checks. Both support executable active graphs. `algorithmic_signature` separately classifies active MAC accumulation, multiplication/reduction, mixed chunk/reduction strategies, tree shape, operand-bank partitioning and unit reuse. It excludes precision, dimension and component-count-only changes. Observed signatures describe source-defined static motifs and explicitly lack execution evidence. Neither a hash difference nor this coarse signature proves a new computing principle.

## Authentic source abstraction

`monolith.architecture_extraction.extract_architecture_corpus` writes `corpus/architectures.jsonl`, full graphs, provenance and a summary. Source modules form hierarchy. Original `macs_i_j` signal regions are grouped without creating new circuits. Named FIFO storage is contracted using its observed words and ports; arithmetic and registers retain their actual widths and latency boundaries. Remaining combinational glue retains its exact source-cell inventory and boundary port/bit witnesses, with the original netlist as authority for internal behavior. A contracted routing node does not claim every input affects every output.

All original source hashes, commits, licenses, preparation/manifest hashes and elaborated-netlist hashes remain attached. Unknown or bidirectional cell-port semantics are rejected rather than guessed. Source-defined hierarchy views are correlated observations, never additional independently designed architectures. Exact within-family duplicates retain their lineage.

The initial admitted corpus has two training families (NVDLA and Voldemoriarty) and one held-out family (Alex Forencich DSP), with no validation-family model selection. TMS is an external reference only under the conservative admission policy. Six distinct observations remain from thirty correlated source regions. This small corpus cannot support broad foundation-model claims. No source precision is silently retargeted to the executable signed8/32 contract: lowered operand widths, distinct payload bits, signedness, 19-bit NVDLA sums and 16-bit DSP/FIFO operands remain explicit.
