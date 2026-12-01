# Trinity Phase 1: implementation and validation

The approved isolated adapter is implemented. **No improvement over the 1.088757
native PPO median has been established.** Native FD/scoring and pretrained model
execution were deferred while the protected continuation remained active.

The [harness README](../staging/monolith-trinity-001/README.md) contains runnable
export/refinement/audit commands, the guarded native smoke command, and optional
independent-runtime model setup. The [source inspection](trinity-integration-inspection.md)
records the actual repository, paper, model release, and approved adaptation.

## Delivered

- Source-pinned Ariane bridge with complete PLC rows, physical hyperedges and pin
  offsets, fixed dimensions/orientations, explicit hard/soft/pin roles, and
  exclusive output creation under `runs/monolith-trinity-001/`.
- Trinity-derived normalized overlap gradients and momentum-free Adam
  refinement, with absolute canvas containment and pin-aware hyperedge
  wirelength. The energy is differentiable and separately labeled from native
  placement cost.
- Deterministic grid repair from a legal incumbent, preserving anchors and exact
  hard shapes. The refiner accepts PPO, raw neural, or noise centers.
- Optional frozen original Trinity denoiser interface, pinned release
  configuration/safetensors checks, shared-refiner and no-refiner paths, and a
  seeded normalized-Gaussian candidate control. FloorSet reference-relative
  selection is bypassed.
- Native artifact smoke/evaluation and a fresh-process cost/file audit. Historical
  code, configuration, and inputs are mounted read-only. Private hash-verified FD
  cache copies keep working hard links independent of historical files. The
  launcher refuses active or unreadable protected-training state.
- Exact core and complete-neural-control pilot/confirmation schedules and a
  separately frozen evaluation protocol. The native smoke uses precomputed
  artifacts; a deadline-enforcing 90-second controller remains future work.

## Validation performed

**36 focused tests pass.** They cover geometry/PLC round trips, fixed-node and
orientation preservation, all eight pinned orientation transforms, hard-only
overlap semantics, malformed inputs, absolute containment, grid repair, shared
refiner starts, physical pin effects, seeded controls, release identity checks,
and the native training guard. Analytical gradients agree with independent
autograd and the actual pinned Trinity overlap-gradient implementation.

The real export retains 133 hard macros, 799 soft clusters, 1,231 ports, 12,404
physical nets, and 41,647 net endpoints. All 133 hard dimensions exactly match the
independent historical geometry catalog. Neural conditioning construction was
checked on this real export: 133 fixed-shape tokens, 156 anchored context pins,
1,521 block graph edges, and 1,046 pin-conditioning edges. This checks the data
interface; it does not execute the released model.

Two small CPU-only refinement checks produced complete legal grid PLCs:

| Check | Snapshot | Hard macros moved | Repaired proposal energy | Native cost |
| --- | ---: | ---: | ---: | --- |
| Frozen PPO development incumbent | 0 | 0 | 0.770151456 | Historical 1.088756986 |
| 25-step decay horizon | 25 | 0 | 0.770151456 | Not remeasured |
| 100-step decay horizon | 25 | 41 | 0.756756330 | Unmeasured |
| 100-step decay horizon | 50 | 50 | 0.754797268 | Unmeasured |
| 100-step decay horizon | 100 | 50 | 0.754734760 | Unmeasured |

All reported snapshots pass hard overlap, containment, grid, and fixed-component
checks. A five-step seeded-noise interface smoke also produces a legal repaired
PLC. Decay depends on the full horizon, so step 25 of a 100-step trajectory is a
different calculation from a complete 25-step run. Lower proposal energy omits
native density/congestion and cannot establish placement-quality improvement.

![Historical PPO and new legal proposal](../runs/monolith-trinity-001/report/placement-proposal.png)

The live native launcher returned exit code 75 with the protected continuation
active, before creating or launching native work. Native preparation was checked
offline, including complete input PLCs, implementation hashes, and independent
FD cache copies. No native FD, proxy evaluation, timed benchmark, model weight
download, model inference, dependency installation, or training update was
performed by this phase.

## Preservation and evidence

All 653 files in the preservation snapshot remain unchanged. The original 36
final PLCs passed a fresh geometry and existing-receipt consistency check; their
reported medians are unchanged. The 10,000-episode checkpoint's five saved file
hashes still match the continuation manifest. The continuation progressed during
this work and its launcher, configuration, code, and source checkpoint were not
modified. Its live logs, progress, and new checkpoints are naturally changing and
are outside fixed-hash expectations.

Evidence lives under `runs/monolith-trinity-001/` and
`staging/trinity-inspection-20261117/`: export and refinement receipts,
`neural-interface-check.json`, prepared native input manifests,
`protocol/v1/`, `verification.json`, and `preservation-final.json`.

The remaining empirical work is to run the guarded native artifact smoke after
resources are free, execute the optional pinned denoiser in its independent
environment, and implement/run the preregistered deadline-enforcing comparison.
A learned advantage requires matched learned/noise/refinement controls. No
physics loss was added to the protected PPO campaign.
