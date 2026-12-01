# Monolith v0.3 architecture-to-RTL compiler

`monolith.architecture_compiler.compile_architecture(graph, run_dir,
resume=True)` lowers an executable `monolith-architecture-v03` graph to
synthesizable structural Verilog. It uses the graph's exact physical units,
banks, typed routes, hierarchy, operand addresses, dependencies and cycle
assignments. It does not choose a reference accelerator or repair a failed
architecture.

## Opt-in v1 register-bank read mux

The default `compiler_variant="legacy"` retains the v0.3 primitive source.
The v1 pilot can opt into
`compiler_variant="v1_range_complete_read_mux"`. That variant computes each
asynchronous bank read from every declared address, with zero as the default
for unused address encodings. Reset, storage writes, schedules, routes, and
resource accounting are unchanged. The variant is recorded in the compile
receipt and cache identity, so v1 artifacts cannot reuse legacy RTL caches.

`evaluate_architecture(..., compiler_variant="v1_range_complete_read_mux")`
passes the same selection through compilation, evaluation identity, and saved
receipts. The default evaluation path remains legacy.

The supported backend vocabulary is deliberately small:

| Graph kind | RTL primitive | Behavior |
|---|---|---|
| `mul` | `monolith_mul8(a,b,y)` | Signed 8×8 product, explicitly sign-extended to 32 bits |
| `mac` | `monolith_mac8x32(a,b,acc,y)` | Signed 8×8 product plus signed 32-bit accumulator, modulo 2³² |
| `add` | `monolith_add32(a,b,y)` | Signed 32-bit addition, modulo 2³² |
| `bank` | `monolith_register_bank` | Registered storage, declared asynchronous read ports and synchronous write ports |

Compute primitives are combinational. One program cycle reads already
registered operands, computes, and writes destination registers on the next
rising edge. A result produced during that edge cannot be consumed by another
operation assigned to the same cycle. `mac` and `mul` inputs are exactly eight
bits; `mac.c` and `add` inputs are exactly 32 bits. There are no implicit
32-to-8-bit casts. An explicit constant-zero operand is supported.

Banks are flip-flop/register arrays, **not SRAM macros**. Reset clears them.
Their parallel transaction initialization path is separate from their
scheduled write ports and is retained in the trace and emitted RTL. It is a
real hardware cost, not a claim that a one-port SRAM can accept an entire
matrix simultaneously.

## External transaction contract

For matrix size `N` in 2, 4 or 8, the top module `monolith_accelerator` has:

| Port | Width / meaning |
|---|---|
| `clk`, `rst` | Rising-edge clock; synchronous active-high reset |
| `in_valid`, `in_ready` | Input transaction handshake |
| `a_flat`, `b_flat` | N²×8 bits, row-major elements, first element in least-significant byte |
| `out_valid`, `out_ready` | Output transaction handshake |
| `c_flat` | N²×32 bits, row-major signed results, first result in least-significant word |

The design accepts inputs on a rising edge with `in_valid && in_ready`, unless
reset takes precedence. That edge initializes the declared A/B bank slots
from the input buses and clears all other slots. Subsequent input changes do
not affect the accepted transaction. Program cycle zero executes during the
following cycle and writes on its ending edge. Gaps in supplied cycle numbers
remain idle cycles; the compiler does not reschedule them.

After the last program write, the interface collects C through the declared
bank read ports. Each bank contributes at most `read_ports` words per
collection cycle, with banks operating in parallel. No hidden full-bank read
bus is used. The holding buffer retains all N²×32 output bits. `out_valid`
becomes high when its last words are collected; data and valid remain stable
until a rising edge with `out_ready`. A new transaction cannot be accepted on
the same edge that consumes a previous result.

Reset aborts both an active computation and a completed output waiting under
backpressure. It clears valid, state and holding data. Testbenches must allow
ordinary simulator delta-cycle settling after changing reset before sampling
combinational `in_ready`.

## Faithful lowering and resource accounting

Every physical graph node becomes a primitive instance. Hierarchy groups
become nested named generate scopes, with the complete source-to-instance
mapping retained. Grouping does not imply a physical placement constraint,
additional pipeline, or separate clock domain.

Every declared edge has an explicit wire and trace entry. A bank-to-unit route
selects among the bank's existing read-port outputs; unit-input muxing only
chooses declared sources. The compiler assigns addresses to existing ports
deterministically for each supplied cycle. Reads of the same bank/address may
broadcast one port's value to multiple consumers. Distinct addresses consume
distinct ports. Write conflicts, excessive ports and missing routes are
rejected. Inactive instances and routes remain visible in the structural RTL;
synthesis may subsequently optimize them away. Static active-contribution
analysis is separate from declared physical presence.

`lowering-trace.json` records:

- Parallel transaction initialization and storage implementation.
- Every typed data route and its RTL wire.
- Every scheduled read/write port assignment.
- Output collection cycles and exact output-word mappings.
- Hierarchy containment and primitive instance paths.
- Output holding registers and fixed transaction controller.
- Zero compiler-added compute units, zero added program bank ports, and zero
  rescheduled operations.

`resource_accounting` includes bank storage, the N²×32 output holding buffer,
controller state registers, and total declared register bits. The compiler
enforces `graph.constraints.max_compute_units`, `max_register_bits`, and
`max_cycles`. `max_storage_bits` is an alias for the **total** register-bit
budget, including interface/controller storage. `max_cycles` includes output
collection, not only arithmetic program cycles. These static quantities are
not substituted for mapped cell area, measured utilization or timing results.
The supported `max_units` alias and `max_banks` limit are also enforced on
physical counts; when multiple aliases are present, every stated limit applies.
Malformed constraint dictionaries are rejected before RTL is generated.

## Validation, results and caching

The shared architecture validator checks the scheduled program and exact
symbolic matrix-multiplication function. Backend checks additionally reject
unknown primitives, incompatible widths/latencies, malformed hierarchy,
unsupported routes, invalid addresses and resource conflicts. This static
validation does not prove that the RTL compiler is correct; independently
simulating and synthesizing its output remains mandatory for discovery claims.

Successful compilation returns `status="complete"`, `rtl_files`, `top`,
`artifact_hashes`, `static_analysis`, `lowering_trace`, `resource_accounting`,
and source-to-instance mappings. `expected_schedule_cycles`,
`output_collection_cycles` and `expected_latency_cycles` are implementation
metadata. The independent verifier measures actual transaction cycles; the
compiler does not label its predictions as measurements.

Rejected graphs return `status="rejected"`, explicit errors, their original
graph artifact, and no RTL files. No fallback or repaired architecture is
generated. Completed compilation binds the graph, compiler and validator
source hashes to the directory. Resume checks all artifact hashes. Changed
inputs/code or modified artifacts require a new directory, preserving prior
results.

Artifacts are `architecture.json`, `primitives.v`, `architecture.v`,
`lowering-trace.json` and `compile.json`. Generated graphs are inference or
software-test artifacts and must never be added to authentic training data.

Run the focused checks with:

```bash
.venv/bin/python -m pytest tests/test_architecture_compiler.py -q
```

The native tests exercise MAC chains and multiply/reduction graphs, N=2/4/8,
signed arithmetic extremes, zero/identity/random inputs, input latching,
consecutive transactions, backpressure and reset during computation/output
stall, including simultaneous writes through multiple declared bank ports.
A separate SAT regression proves the actual emitted MAC primitive against an
independent arithmetic reference for all 48 input bits, including 32-bit
overflow. This primitive proof is not a whole-accelerator formal proof.
Software graph fixtures and randomized stimuli are explicitly test-only.
