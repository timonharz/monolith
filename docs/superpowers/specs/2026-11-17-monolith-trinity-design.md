# Monolith × Trinity Phase 1

Approved by the user on 2026-11-17 via the adapter-first design choice.

The approved architecture, alternatives, provenance, and compatibility findings are
in [the inspection report](../../trinity-integration-inspection.md). This document
fixes the implementation boundary:

- Add an isolated harness under `staging/monolith-trinity-001/`, with outputs under
  `runs/monolith-trinity-001/`.
- Bridge the actual pinned Ariane GraphDef and complete PLC records into explicit
  hard/soft/pin roles, immutable geometry, and physical hyperedges.
- Adapt Trinity's normalized overlap gradients and momentum-free Adam coordinate
  refinement. Use explicit canvas containment and pin-aware hyperedge wirelength
  as proposal terms; the native three-component objective determines acceptance.
- Repair proposals onto the original physical grid while retaining a legal
  incumbent. Preserve orientations, dimensions, fixed components, and soft-cluster
  semantics.
- Provide a separately loadable, pinned pretrained Trinity candidate source. Its
  output is a proposal, and its default FloorSet scorer/selector is bypassed.
- Verify source/export identities, geometry, gradients, repair, and failure paths.
  Prepare a guarded native smoke/evaluation command and independent native audit.
- Preserve all prior results and the active continuation. No installation into its
  environment, modification of its files, native workloads in its container,
  long training campaign, or timed benchmark while it occupies the VM.

Phase 1 establishes integration correctness and an evaluation protocol. A neural
placement-quality advantage requires subsequent native measurements with matched
refinement and non-neural controls. Offline proposal energy is never reported as
the Monolith placement cost.
