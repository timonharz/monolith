# MONOLITH v1 complete register-bank read mux

## Approved scope

Add an opt-in compiler variant for v1 architecture candidates. The selected
variant lowers each register-bank read port with a range-complete combinational
selection over every declared storage address. Valid addresses preserve the
existing asynchronous read behavior; unused binary encodings return zero.
Reset, writes, schedule, latency, initialization, resource accounting, and the
legacy compiler output remain unchanged.

The existing compiler remains the default. A new explicit compiler-variant
value selects the v1 lowering and participates in compilation and evaluation
cache identities and receipts.

## Validation

- Regression-check that the default compiler still emits the legacy primitive
  source and preserves its existing cache behavior.
- Exercise v1 compilation for bank depths that are and are not powers of two.
- Run the compiler's native transaction simulations, then strict Yosys
  `check -assert` on both previously novel N=2 candidates.
- Rerun bounded arithmetic/protocol checks and mapped synthesis/timing for both
  regenerated candidates. Keep all prior receipts immutable and report proof
  scope and any metric changes.

## Out of scope

No change to compiler scheduling, generated candidate architecture graphs,
training labels, legacy compiler selection, or emitted arithmetic/control RTL.
No claim of unbounded sequential equivalence, routed PPA, or power measurement.
