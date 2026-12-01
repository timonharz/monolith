# Frozen-DAG zero-seed assignment feasibility

Use the original broad 53-cycle policy-B replay, not the later regrouped design.
Freeze all 80 semantic tasks, grouping, K order, dependency edges, logical value
destinations, bank membership/ports, unit mix, arithmetic widths and publication
boundary. Only the twenty MAC tasks with an explicit constant-zero third input
may choose mac0 or mul0. All other bindings remain fixed. No learned model runs.

Count actual scheduled writes independently from physical slots. There are 39
temp1 writes through one port, and every such intermediate has a later consumer.
This proves at least 40 compute edges plus publication: 41 total cycles. Verify
the necessary offload counts for the 42-cycle reference and 37-cycle target.

Use a bounded non-learned Boolean scheduling model in the already installed Z3.
Each task executes once, all dependencies are strictly inter-edge, each unit
issues at most once per edge, each bank respects write capacity and distinct-word
read capacity with broadcast. Freeze the solver binary, formula and time budget.
First validate the model against the fixed known 52-compute-cycle schedule.
Then seek 40 compute cycles (the analytic lower bound), followed by 41 if needed;
60 seconds per query. A SAT witness must pass a separate procedural checker.
An UNSAT result is scoped to the exact frozen constraints; UNKNOWN/timeouts are
search failures, never infeasibility proofs. Preserve every result.

If a witness at 41 compute cycles or better exists, compile just the first such
candidate. Preserve semantic tasks separately from physical lowering: a selected
zero-seed MAC on mul0 lowers from signed8 product plus constant32 zero to the same
signed8 product sign-extended to32, with unchanged dependencies and destination.
No grouping, reassociation, partial-sum splitting or general MAC reassignment is
allowed. The frozen validators, bridge, policy-B lifetime allocator and RTL
backend remain unchanged. Physical slot reuse/depth follows the new schedule;
each logical value stays in its original bank with the original ports.

Before synthesis, validate the concrete schedule and complete arithmetic graph.
Use the original mapping and 10 ns electrical/timing policy and the requested
13,480.348 summed-cell-area cap. Preserve failures without candidate replacement
or repair. Report scheduling feasibility separately from physical qualification.
No training, corpus admission, new unit mix, bank changes or parameter updates.
