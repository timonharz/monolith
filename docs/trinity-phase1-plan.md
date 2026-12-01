# Trinity Phase 1 implementation plan

Design approved 2026-11-17. The local writing-plans skill is unavailable, so this
plan records the implementation and review checkpoints directly.

1. Implement a versioned, validated Ariane bridge with pinned input hashes,
   orientation-aware hard geometry, full PLC round trips, physical net ownership,
   and explicit soft-cluster context.
2. Implement shared diagnostic energy and analytical gradients, checked against
   autograd. Adapt Trinity's normalized overlap and Adam procedure, holding hard
   shapes and fixed locations constant. Add absolute canvas bounds and retain
   physical hyperedge pin offsets for the connectivity proposal term.
3. Implement deterministic grid repair from a legal incumbent, including rejection
   of malformed proposals and fixed-node preservation.
4. Expose export, diagnostics, refinement, candidate conversion, and PLC audit
   commands. Export/refinement outputs must refuse overwrite and remain inside
   their experiment directory.
5. Add a lazy optional Trinity release interface with pinned source/config/weight
   identities. Generate raw boxes in a separate interpreter; bypass FloorSet
   candidate selection. Test its bridge without requiring model dependencies.
6. Prepare a native smoke command that refuses to run while the protected
   continuation is active, mounts historical inputs read-only, writes all FD
   artifacts to a fresh experiment directory, compares full native costs, and
   independently reloads/audits the selected PLC in a new process.
7. Freeze an evaluation protocol with same-budget controls, stagewise diagnostics,
   failure accounting, fresh confirmation seeds, and explicit neural attribution.
8. Run focused geometry/gradient/repair/interface tests, then a small CPU-only
   smoke on the real 133-macro Ariane export. Syntax-check native tooling and
   verify its active-training refusal without launching native computation.
9. Recheck the preservation manifest and report completed implementation,
   validations, and unmeasured native/neural outcomes.

The native 90-second suite and any auxiliary-loss training campaign are not run
as part of this phase while the continuation occupies the VM. The native smoke
uses precomputed proposals and makes no timed-comparison claim.
