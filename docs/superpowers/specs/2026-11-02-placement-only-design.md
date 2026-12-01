The user-authorized experiment starts from the sealed 41-cycle fixed-grouping
candidate. Verify its native receipt and preserve the sixteen offloads and all
80 task-to-unit bindings. Only the bank label of the 64 intermediate values may
change between temp0 and temp1. All operands continue to name the same producer;
logical address renumbering is mechanical SSA bookkeeping, and policy B owns
physical address allocation. Inputs, final stores, arithmetic, dependencies,
bank count/ports/width, unit mix and transaction behavior remain fixed.

Keep the existing Z3 4.15.5 scheduling formula byte-identical. Add assertions
pinning all twenty offload booleans to the 41-cycle receipt; do not supply issue
cycles. Use the unchanged bridge, compiler, storage policy B, symbolic checker,
RTL verification and physical evaluation runtime from that experiment. Freeze
all sources, executables and the search protocol before evaluating placements.

Search 512 distinct placements, below the authorized 10,000 maximum. Use seed
110237, eight independent workers, and stable candidate-index processing. Include
the original placement as a control and a comparator placing MAC and standalone
multiplier writes in opposite banks. Add systematic near-baseline moves,
unit-separated variants, balanced random placements, and seeded mutations of
both the fastest and smallest-storage placements in earlier batches. Rank only
by compiler cycles and exact B-allocated temporary slots, never by predicted area.

For each placement, use the unchanged scheduler at ascending compute horizons
from the analytic lower bound through 40, with a five-second timeout and a fixed
five-million Z3 resource limit per query. If no witness is found, query a loose
80-compute horizon with the same limits so slow designs can still be measured.
Timeout/UNKNOWN is explicitly unresolved, never an infeasibility proof. Record
all native query statuses and inputs. Compile every solver witness through the
unchanged backend, without synthesis, and record actual compiler latency, bank
write counts, peak liveness and B-allocated depths. Independently validate every
task, dependency, port and binding before it can enter selection.

The floor is 36 MAC issues plus publication = 37 cycles. All 28 standalone
products must then overlap MAC issues. Every intermediate has a later consumer,
so a bank with w writes needs at least w+2 total cycles. The original 39 writes
therefore require a net movement of at least four out of temp1 to reach 37.
Verify these properties from the DAG, not storage slot counts.

After all 512 ledger entries are closed, select new placements with compiled
latency <=41. Fastest ordering is (latency, total B-allocated temporary slots,
placement bitstring). Smallest-storage ordering is (total slots, latency,
placement bitstring). Save and hash both selections before any new synthesis;
evaluate once if they coincide. No replacement after physical results.

Apply the original 10 ns setup/hold/electrical/clock checks, Nangate45 mapping
policy and 13,480.348 area cap. Run source and mapped RTL correctness, reset,
backpressure and observed latency/output-interval tests. Qualified execution time
exists only for a functionally correct design passing timing and area. Stop after
at most two selected physical evaluations. No retraining, continuation, clock
relaxation, physical repair, new units, new ports or hand-written schedules.
