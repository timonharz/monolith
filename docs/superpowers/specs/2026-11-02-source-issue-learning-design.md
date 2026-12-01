# Source-observed issue-choice learning

The user requests actual training on human accelerator issue decisions, with
pre-decision dependencies/resources and interchangeable lane names. The earlier
NVDLA and Voldemoriarty leaf captures qualify temporal roles only; no leaf frames,
generated designs, manual 33-cycle design or counterfactuals become issue labels.

Inspect admitted artifacts first. Their current observations do not establish
whole-controller issue choices. Qualify the pinned SNAX BareBlockGemm controller
and its complete GemmArray path, using unchanged upstream hardware sources and
the documented 4x1x4 generator configuration. This extends observation scope
beyond the already tested SNAX leaf array. Preserve original hashes, license,
generator configuration, emitted RTL, probes, stimuli and simulator logs. Do not
rewrite source RTL to cure a failure; failing captures remain excluded.

Observe controller state, pre-edge operand availability, accumulator/result
occupancy, actual issue/handshake signals, unit identities and pre/post storage.
Check complete matrix results independently, as well as every accepted MAC,
accumulator update, stall and publication. A changing multiplier wire without
accepted issue is not useful work. Distinguish read-before-write accumulation
from seed operations overwriting a previous completed result.

The action corpus stores pre-decision input separately from observed targets.
Inputs contain pending operations, dependency versions, compatible resources,
port capacities/occupancy and indivisible source issue groups. Outputs describe
the observed operation bundle(s), unit bindings and storage-port use. There are
no cycle numbers, sample IDs, post-edge values or current issue signals in model
features. Alternatives are resource/dependency-legal actions on observed states,
not fabricated accelerator architectures or extra positive source examples.

Use a compact shared scorer over name-free action/resource features; equivalent
lane/unit renamings and reordering must yield equal scores and equivalent target
classes. Mask illegal actions before loss/ranking. Train by likelihood of the
observed equivalence class. Freeze configuration and seeds before fitting.
Deduplicate structurally equal decisions so more numeric frames do not increase
their training weight. Preserve family identity: one controller configuration
is one family. Hold out complete transactions/configurations for a bounded
within-family check; do not claim independent-family generalization without a
second qualifying family. Compare with untrained and simple legal-work controls.

Deliver source admission/readiness evidence, native trace verification, JSONL
decision examples, an executable legality/equivalence validator, the trained
checkpoint, held-out results and a concise report. The old graph-VAE checkpoint,
old campaigns, fixed held-out DSP family and 33-cycle benchmark remain frozen.
