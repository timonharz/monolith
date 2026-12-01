# Monolith × Trinity: source inspection and integration proposal

Inspected and adapted on 2026-11-17. **The user approved the adapter-first design, and Phase 1 is implemented. No native placement-cost improvement has been measured.** See the [implementation and validation results](trinity-phase1-results.md).

The protected 10,000→15,000-episode PPO continuation was observed running in container `monolith-alphachip-ppo-continue-015`. No training process, launcher, checkpoint, configuration, dependency environment, or historical research file was changed. This inspection launches no training, native FD, or timed placement comparison.

## Sources and reproducibility

| Source | Pinned identity | Local evidence |
| --- | --- | --- |
| [Trinity repository](https://github.com/Kohaku-Lab/Trinity/tree/51334c5701945fd31f7b7f6797c85f2cb7098a6a) | `51334c5701945fd31f7b7f6797c85f2cb7098a6a` | `staging/trinity-upstream-20261117/`; actual Git clone, no upstream modifications |
| [Trinity model release](https://huggingface.co/KBlueLeaf/Trinity/tree/06efa43c080bca1bf9712083ba7c2aee3863a1dd) | `06efa43c080bca1bf9712083ba7c2aee3863a1dd` | Hub API metadata, model card, and pinned d192/d512/flagship configurations under `staging/trinity-inspection-20261117/sources/` |
| [Trinity paper, v1](https://arxiv.org/html/2610.04957v1) | arXiv `2610.04957v1`, submitted 2026-10-04 | Original HTML and derived searchable text under the same `sources/` directory |

`staging/trinity-inspection-20261117/source-manifest.json` records source hashes. Model weights and datasets were not downloaded or loaded. The API lists nine safetensors releases; d192 is 23,437,552 bytes, d512 is 168,517,608 bytes, and flagship is 371,521,592 bytes. Weight identities are recorded from the Hub's LFS metadata, not independently verified downloaded bytes.

The paper describes a clean-layout rectified-flow generator with geometric losses, a shared analytical refiner, and stagewise scoring. Its reported 26% raw soft-cost reduction and 1.014 validation hard cost concern FloorSet, with RTX 5090 execution and parallel CPU legalization. They are neither Monolith proxy costs nor evidence of an Ariane improvement. Its reported generator/refiner separation motivates the controls below. [Paper, Sections 3–4 and Appendices B, P](https://arxiv.org/html/2610.04957v1).

## Monolith evidence checked

The immutable checkpoint is `runs/monolith-alphachip-exact/ppo-retrain-100x-014-resume-from-9276/checkpoints/batch-2500`. All five checkpoint file hashes match the continuation's `config/resume.json`; the recorded policy tensor identity is `5bba3e60e2446a4838ac8fa16037226e66071afc68beb78c58d281fd6514a84c`.

The historical comparison remains under `ppo-retrain-100x-014-resume-from-9276/evaluations/comparison-90s-episode-10000/warm/`. Read-only checks confirm:

| Method | Verified historical 90-second median | Final placements rechecked |
| --- | ---: | ---: |
| Trained PPO | 1.088756985962391 | 12 |
| Conventional spiral | 1.1430985927581787 | 12 |
| Fresh AlphaChip | 1.6194345243275166 | 12 |

All 36 final PLC files match their saved native-audit hashes. Their 133 hard macros pass direct text-based checks for overlap, canvas containment, grid placement, orientation, fixed coordinates, and node completeness. Existing fresh-process cost-audit receipts report zero discrepancy, and their component arithmetic and medians agree with the summary. **This is a new geometry and receipt-consistency check, not a new execution of the native cost evaluator.** Evidence: `staging/trinity-inspection-20261117/baseline-verification.json`.

A SHA-256 snapshot protects 653 files, including the frozen checkpoint, completed comparison tree, source training history, relevant code/configuration, Ariane inputs, and the continuation's code/configuration/launcher. Live continuation logs, new checkpoints, and progress are deliberately excluded from fixed-hash expectations. Scope and every digest are in `preservation-before.json`; `preservation-after.json` records the later comparison. No claim is made that this snapshot covers every historical run in the workspace.

The audited objective is `wirelength + density + 0.5 × congestion`. For the PPO initializer, its components are 0.1026965454, 0.5440757871, and 0.8839693069 respectively. Density plus weighted congestion contributes approximately 90.6% of its cost. A wirelength-only gain can therefore miss the primary objective.

## What is actually reusable

Paths below are relative to the pinned Trinity clone.

| Component inspected | Relevant behavior | Monolith adaptation |
| --- | --- | --- |
| `src/trinity/losses/constraint.py` | Normalized geometric losses; frozen positions and shapes detached | Reuse hard-macro intersection calculations and normalization; preserve mobility masks |
| `src/trinity/sampling/refine_closed.py` | Analytical gradients; Adam defaults β₁=0, β₂=0.99; 400 steps; linear LR decay; optional eager execution | Adapt position refinement with exact immutable dimensions; retain source attribution and test gradient agreement |
| `src/trinity/conditioning/anchors.py` | Fixed-shape blocks lock aspect; preplaced blocks lock position and aspect | Distinguish fixed *shape* from fixed *location* in Monolith |
| `src/trinity/conditioning/features.py` | Block features, netlist graph bias, pin pull | Provide an explicit graph bridge with persistent node identities |
| `src/trinity/models/` and `src/trinity/sampling/ode.py` | Clean-layout neural prediction and Euler/Heun sampling | Optional separate frozen neural candidate source; checkpoint is unrelated to PPO weights |
| `src/trinity/hub.py` | Pinned release loading from configuration and safetensors | Use a selected scale and exact Hub revision in an isolated environment |
| `src/trinity/solver/diffusion_placer.py` | Candidate generation can be called separately from legalization/selection | Intercept raw candidates before native grid repair and Monolith scoring |

The refiner's default weights are overlap 10 and the other five terms 1. The published flagship training configuration uses all six auxiliary losses at 0.01. These settings are useful reproduction references, not established Ariane hyperparameters. [Physics documentation](https://github.com/Kohaku-Lab/Trinity/blob/51334c5701945fd31f7b7f6797c85f2cb7098a6a/docs/physics.md), [refiner source](https://github.com/Kohaku-Lab/Trinity/blob/51334c5701945fd31f7b7f6797c85f2cb7098a6a/src/trinity/sampling/refine_closed.py).

## Compatibility findings that determine the design

1. **Different geometry semantics.** Ariane's GraphDef contains 133 `MACRO` hard blocks, 799 `macro` soft clusters, 1,231 ports, and macro-pin records. Soft clusters in Monolith are overlapping density proxies positioned by the existing FD schedule. Treating all 932 macro/cluster nodes as mutually exclusive FloorSet blocks changes the problem. The bridge must apply hard-overlap constraints only to actual hard macros.

2. **Exact shapes and grid.** Ariane fixes hard dimensions, orientations, the 356.592 × 356.64 canvas, and a 35 × 33 action grid. Trinity uses continuous lower-left boxes and a three-channel center/aspect latent. The bridge must convert centers correctly, lock physical shapes, preserve orientation and pin offsets, and repair to legal physical grid cells. Soft clusters continue through the existing square-shape preprocessing and FD procedure.

3. **Canvas containment is stronger than an outline size check.** Trinity's `_outline_grad` penalizes bounding-box width/height exceeding an outline. A translated bounding box can meet that test and still lie outside Ariane's canvas. Add explicit left/right/bottom/top containment. Its `scale_pack` legalizer can relax its outline on the final fallback rung and has no Ariane grid constraint, so its output cannot be accepted as Monolith-legal automatically. [Refiner](https://github.com/Kohaku-Lab/Trinity/blob/51334c5701945fd31f7b7f6797c85f2cb7098a6a/src/trinity/sampling/refine_closed.py), [legalizer](https://github.com/Kohaku-Lab/Trinity/blob/51334c5701945fd31f7b7f6797c85f2cb7098a6a/src/trinity/floorplan/legalize/scale_pack.py).

4. **Native scoring must decide.** Trinity's `gap_baselines()` uses the candidate itself when both reference metrics and ground-truth positions are absent. With Ariane's absent FloorSet soft-constraint annotations, this removes wirelength/area discrimination between feasible candidates. Its default candidate selection sorts by this cost. Monolith must select by its existing three-component native objective after common FD; it must never invent FloorSet reference metrics or treat the PPO placement as Ariane ground truth. [Scorer](https://github.com/Kohaku-Lab/Trinity/blob/51334c5701945fd31f7b7f6797c85f2cb7098a6a/src/trinity/floorplan/scoring/cost.py), [candidate selection](https://github.com/Kohaku-Lab/Trinity/blob/51334c5701945fd31f7b7f6797c85f2cb7098a6a/src/trinity/solver/diffusion_placer.py).

5. **Graph connectivity is a proposal approximation.** Trinity's b2b energy uses weighted center-to-center Manhattan distances. Ariane has physical net hyperedges and macro-pin offsets. Keep original hyperedges and pin ownership in the exported record and in native scoring; any pairwise graph used for neural conditioning must be named as an approximation. Soft-cluster context can be represented as anchored endpoints for a hard-macro candidate model, with context changes recorded after FD.

6. **Size transfer is unproven.** The released models were trained on FloorSet cases of 21–120 blocks; even a hard-only Ariane representation has 133. Adding every soft cluster worsens that shift. Pretrained inference is an experimental arm, not evidence of neural transfer. [Pinned model card](https://huggingface.co/KBlueLeaf/Trinity/blob/06efa43c080bca1bf9712083ba7c2aee3863a1dd/README.md).

7. **Keep runtimes separate.** The actual Trinity package requires Python ≥3.13 and Torch ≥2.12 plus SciPy, Shapely, OR-Tools, Lightning, and other dependencies. Monolith's local environment is Python 3.11.15 / Torch 2.15.0; several Trinity dependencies are absent. All 87 Trinity source modules parse under the local Python, but syntax parsing establishes no runtime compatibility. A small attributed geometry port can use existing Torch; full pretrained inference requires a separate environment. No dependency installation occurred. [Package declaration](https://github.com/Kohaku-Lab/Trinity/blob/51334c5701945fd31f7b7f6797c85f2cb7098a6a/pyproject.toml).

## Approaches considered

| Approach | Benefit | Cost or limitation |
| --- | --- | --- |
| **Adapter first, then a separate neural arm — recommended** | Establishes native semantics, common constraints, provenance, and controls before changing learning; supports frozen PPO and Trinity candidates | Requires a graph/geometry bridge and native grid repair; improvement remains an empirical question |
| Pretrained Trinity as the first replacement placer | Exercises the released generator directly | Larger runtime setup and distribution shift; default ranking/legalization does not match Ariane; difficult to diagnose failures without the bridge |
| Add a physics loss directly to PPO | Could eventually internalize geometric improvements | Cannot modify the protected continuation; categorical actions are not differentiable coordinate predictions; needs a separate learning design and campaign |

## Proposed Phase 1 implementation for approval

**Isolation.** Put new harness code under `staging/monolith-trinity-001/` and new outputs under `runs/monolith-trinity-001/`. Leave all current run directories and the root package dependency declarations unchanged. Read historical inputs/checkpoints through read-only mounts when invoking native tools. Never stop/restart/reconfigure the running continuation or run additional placement/training workloads in its container. Until that run releases its resources, use lightweight geometry checks only and prepare commands for later native execution.

**Bridge and physics.** Export stable node IDs, hard/soft/pin roles, exact orientation-aware dimensions, movable/fixed masks, canvas/grid, physical connectivity, and a complete placement. Define normalized hard overlap, fixed-canvas containment, and a documented connectivity proposal energy. Group/MIB/shape objectives are disabled when unsupported by Ariane annotations. Bounding-box compaction is disabled for the initial fixed-canvas study. Expose the same geometry functions for diagnostics, coordinate gradients, and a future auxiliary neural loss; preserve a clear distinction between proposal energy and the native acceptance objective.

**Refinement and repair.** Adapt Trinity's position-gradient/Adam procedure with frozen shapes and anchors, eager CPU execution initially, and bounded snapshots. Convert continuous proposals to legal grid placements using the existing geometry rules and deterministic repair order. Preserve the fully legal incumbent when repair fails. Any accepted candidate must preserve every fixed component and orientation, run the unchanged common FD schedule, pass reload checks, and improve the native proxy under frozen tolerances. Record all failures, candidate counts, stages, and charged time. Restoring a rejected move restores the complete hard and soft state.

**Neural candidate boundary.** After the bridge passes its semantic tests, provide an optional candidate source using the original safetensors/config release in a separate Python environment. Begin with d192 for functional compatibility and make scale an explicit recorded choice. Use raw candidate generation, not Trinity's default FloorSet selector. Anchored soft context and the hard-only graph conversion are documented adaptations. No weight conversion into PPO, PPO fine-tuning, or new long training campaign is included in this Phase 1.

**Verification and attribution.** First verify export/import round trips, fixed coordinates and dimensions, translated/out-of-canvas layouts, hard-only overlap masks, off-grid repair, malformed/nonfinite input rejection, and analytical gradients against autograd away from geometric ties. Check an eager refinement smoke example without running native FD. Then prepare a frozen native smoke command and independent output audit for use after resource contention has ended. A refiner-only result is reported as optimizer improvement. A neural gain requires frozen neural/non-neural candidate controls under a shared refiner, including a no-refiner ablation; later auxiliary-loss training also requires a matched no-physics learning control.

**Evaluation preparation.** Retain the historical results unchanged. Preregister a new paired-seed comparison against frozen 10,000-episode PPO and spiral controls, with fresh seeds for confirmation after any tuning. Each arm pays for import/model load, inference, refinement, repair, FD, scoring, and candidate publication inside the same 90-second wall-clock limit. Rerun every arm under the same idle resource conditions; compare historical numbers only as context. Preserve first-legal and first-scored times, 30/60/90-second costs, all native components, legal-completion counts, paired differences, uncertainty, and all final PLCs. No best-of-N candidate generation is free. A regression or absence of neural advantage remains a valid result.

**Phase 1 completion criterion.** An isolated, tested bridge/refinement adapter, an optional separately loadable neural candidate interface, reproducible launch/audit commands, and a frozen evaluation protocol. A claim that Trinity beats 1.088757 requires new native measurements and is not a completion criterion for source inspection or adapter correctness.

## Work status

- [x] Inspect local project, frozen comparison, checkpoint identities, and active continuation.
- [x] Clone the actual repository and inspect implementation, paper, model metadata/configurations.
- [x] Recheck saved placement geometry and native audit receipts without native recomputation.
- [x] Compare approaches and prepare the concrete adapter-first proposal above.
- [x] Review this inspection for source/proxy-cost confusion, hidden best-of-N work, and training interference.
- [x] Obtain design approval before implementation, as required by the brainstorming skill.
- [x] Write the approved specification and implementation plan; implement and test the isolated Phase 1 scope.

The native smoke and optional pretrained inference were prepared but not executed;
the protected continuation was still active. The exact pilot/confirmation schedules
and code hashes are frozen separately from all historical results. The implementation
includes a shared-refiner/no-refiner neural path and a normalized-noise control.

The source license is Apache-2.0; retain the original LICENSE/NOTICE and identify any modified portions when porting source. No separately licensed baseline ports or FloorSet data were copied into Monolith's training corpus.
