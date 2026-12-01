# Real-1 RTL graph extraction

`monolith.rtl_graph` introduces a separate representation for elaborated real
hardware. The v0 resource DAG, generator, simulator and historical checkpoints
remain unchanged. RTL graphs may contain sequential feedback, memories,
bidirectional ports and module instances; they are not forced into 24-node DAGs.

## Preserved evidence

`extract_yosys_graph(yosys_json, provenance, top=None)` accepts a parsed dictionary
or a JSON path. Required provenance fields are `source_id`, `design_id` and
`family`; the source importer additionally provides the commit, original source
files and checksums, license, `split_group`, and elaboration manifest path.
`authentic_source=True` is retained only when the importer also explicitly records
`augmentation=False`. Extraction cannot establish authenticity by itself.

Each module retains its complete original Yosys dictionary under `yosys_module`.
This includes module parameters, cells, cell parameters and source attributes,
ports, memories, named nets, original vector indexing and future unknown fields.
`restore_yosys_json(graph)` reconstructs the original parsed JSON object exactly.
The derived hierarchy lists every parent module, instance name, child module,
parameter override and connection. A reused module definition is not counted as
a different source architecture for each instance.

The format follows the primary [Yosys JSON backend documentation](https://yosyshq.readthedocs.io/projects/yosys/en/latest/cmd/index_backends.html#write-json-write-design-to-a-json-file).
Cell directions come from the netlist or the retained child's declared interface.
Unknown directions and opaque cells remain explicit diagnostics. No arbitrary
input/output directions, bandwidths, memory capacities, latency, power or area
labels are invented.

Derived module graphs contain cell nodes, exact bit-net incidence and grouped
cell-port edges. Edge widths count actual connected bits. Constants `0`, `1`,
`x`, `z`, repeated bits, pin positions, sequential initial values and cell
parameters remain visible. Clock/reset/enable/select roles are attached to known
Yosys primitive ports; arbitrary user module names do not prove a functional role.
These are structural semantics, not a functional-correctness proof.

## Compact learning views

`extract_training_views(graph, max_cells=32, min_cells=1,
max_views_per_module=128)` deterministically selects bounded connected regions
from existing cell connectivity. The Real-1 orchestration may use a smaller view
cap (16) and a minimum context of two cells. Genuinely complete single-cell
modules remain eligible and carry an explicit minimum-size exception flag.
Verification and debug-metadata cells such as `$scopeinfo` remain in the full
lossless graph but are excluded from hardware training regions. Separate total
and hardware cell counts make this omission visible.

The full graph is retained separately. Each view includes:

- Parent netlist hash, source module, source cell names and provenance.
- Cell type, parameters, ports, exact bus bits, sequential category and widths.
- All original interconnects between selected cells, including feedback.
- Boundary inputs, outputs, constants and unknown connections.
- `complete_module`, `source_module_cell_count`, `independent_architecture=False`.
- Empty `labels`: EDA-derived measurements must be attached by another stage.

Unknown-direction and bidirectional cell ports are retained but mark the view
untrainable for the initial directed graph learner. Opaque types with known port
directions can support structural learning without claiming known functionality.
An excerpt is a real subgraph, not a verified standalone RTL implementation.
Candidate generation must preserve or reconstruct interfaces and then use the
independent engineering evaluator.

## Identity and leakage checks

Fingerprints use a directed cell/pin/net incidence graph. They preserve port
names for primitive semantics, bit position, constants and parameters while
ignoring arbitrary cell names and numeric net IDs. Module names are replaced by
their retained child-definition structural identities. Bit widths are part of
this bus-aware structure, so these metrics are not untyped gate-only hashes.

Weisfeiler–Lehman hashes are only shortlist keys. `views_isomorphic` checks exact
labelled incidence isomorphism within each matching view bucket.
`modules_isomorphic` additionally checks referenced module definitions recursively.
Neither establishes formal functional equivalence; black-box behavior and RTL
correctness still require independent verification.

`assign_family_splits(views, train_families=..., validation_families=...,
test_families=...)` requires an explicit non-overlapping family assignment. All
views inherit their source family's split. `audit_split_leakage(views,
strict=True, parent_graphs=graphs)` rejects family, source-design, source-project,
split-group or exact source-file checksum overlap across splits.

Common circuits and motifs can occur in genuinely different source families.
They are retained and labelled `overlap_to_train` after exact attributed matching;
unseen-only and seen-structure metrics can therefore be reported separately.
Matching full-module hashes are checked against `parent_graphs` when provided,
and returned under `exact_attributed_module_overlap`. If the original graphs are
not supplied, unresolved hash matches remain explicitly unverified. Such module
structure overlap is separate from source identity leakage and is not evidence
of an independently discovered architecture.

The unit tests cover exact source round trips, hierarchy and bit semantics,
feedback and clock roles, unknown ports, name/number permutation, boundary cuts,
shared motifs, family/source leakage, and child-definition-aware identity.
