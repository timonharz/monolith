# Two-multiplier control for frozen Trained 002

The user authorizes building and evaluating one straightforward, non-learned
two-multiplier implementation against frozen Trained 002. This is a separate
integration experiment, with no changes to the 24-candidate or 90-candidate runs.

Use two output-column lanes. Each lane has one signed 8x8 multiplier and one
32-bit feedback accumulator. On each compute edge they share A[i,k], read
B[k,j] and B[k,j+1], and advance k together. Four compute edges form two dot
products; one store edge writes both results and clears the accumulators.
Eight output pairs require 32 compute and eight store edges. The existing
one-multiplier reference's input/output adapter and snapshot/store protocol
are retained, with only the core module/instance names changed. The anticipated
latency is 42 cycles including the adapter; this is a prediction to verify.

Alternatives considered: two products of one output per edge need an additional
combining adder; separate even/odd-K accumulators need a final reduction step.
Two output lanes are simpler and directly extend the existing sequential MAC.

Freeze the new RTL and protocol before any native evaluation. Evaluate one
implementation; do not tune architecture or constraints after observing PPA.
Re-run frozen Trained 002 byte-for-byte in the new experiment directory.
Use the previous frozen Yosys/ABC, Icarus and OpenSTA runtime and binaries,
Nangate45 typical library, BUF_X1 driver, 5 fF load, all I/O delays, uncertainty,
wireload and electrical/clock checks. Only the area ceiling changes to exactly
30,334.374 summed Liberty area units. No retiming or post-mapping repair.

Run the same 136 correctness cases / 275 transactions on source and mapped RTL,
including reset, stalls, changed inputs and consecutive transactions. Trace the
same dense input. Sample both lanes' operands/products, accumulator before/after,
result stores and published matrix. Check 64 unique products, 48 non-seed adds,
32 edges of two independent MAC lanes, and all 16 final outputs. Useful activity
requires the observed compute state; idle combinational toggling does not count.

Report area, timing and electrical outcomes, exact rejection evidence, observed
latency and interval, and qualified execution time only when timing and source/
mapped correctness pass. Compare all resources and storage, not only multiplier
count. Preserve source hashes, raw native logs, traces and a reproducible report.
The conclusion is limited to this fixed-task implementation control.

Implementation sequence: write the small core; add signal-based trace checks;
snapshot the existing evaluator with a two-lane trace dispatch; freeze inputs,
tool identities and runtime; run both designs; audit common constraints, output
hashes, source/mapped cycles and trace arithmetic; write and verify the comparison.
