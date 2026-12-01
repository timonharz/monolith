# Real-1 independent hardware tools

Real-1 uses actual Yosys elaboration/synthesis, ABC library mapping, SAT-based
equivalence checking, and Icarus Verilog simulation. None of these stages calls
Monolith's neural predictor or its historical analytical simulator.

## Native local toolchain

The recorded implementation uses the official [OSS CAD Suite release
2026-11-01](https://github.com/YosysHQ/oss-cad-suite-build/releases/tag/2026-11-01):

- Yosys `0.70+286`, commit `63eecf3dd`, with the built-in Slang SystemVerilog frontend.
- Icarus Verilog `14.0` development build, commit `dfc800afd`.
- Verilator `5.053` development build, commit `dd8a7d5e4`.
- The matching bundled ABC implementation.

The native macOS arm64 archive is 525,260,512 bytes, with SHA256
`bb0be778d91691bec8406bd7c090db3ebbdbc05d09e52cf8f01a7f560808e1d9`.
It is installed under `.tools/oss-cad-suite-20261101/oss-cad-suite`. Its manifest is
`.tools/eda-toolchain.json`. Installation does not modify Homebrew, system PATH,
or global packages. The unrelated Intel Homebrew installation on this machine
was not usable and was left unchanged.

Explicit setup and diagnosis commands, from the repository:

```bash
.venv/bin/python -m monolith.real_eda --bootstrap
.venv/bin/python -m monolith.real_eda
.venv/bin/python -m monolith.real_eda --audit-installation
```

Setup verifies the pinned download before extraction. Training/evaluation never
silently downloads tools. `MONOLITH_EDA_ROOT` can select another local bundle;
changing the selected tool invalidates an existing job's cache identity.
The pinned installation is treated as immutable during a recorded study. The
offline audit compares installed file bytes and symlink targets to that verified
archive and writes `.tools/eda-toolchain-integrity.json`; it includes the actual
Icarus, `vvp`, Yosys and ABC binaries and their bundled dependencies. The recorded
audit checked 20,418 files/links with no differences. It does not rerun any EDA
evaluation or change the identities of completed jobs. Changes to an installation
in place require a new study/tool identity, even if wrapper filenames stay the
same.

## Preserved elaboration evidence

`elaborate_rtl(files, top, run_dir, ...)` uses `read_slang --keep-hierarchy`, then
`hierarchy -check`, `proc`, `opt_clean`, and `check -assert`. It saves the complete
Yosys hierarchy JSON and an HDL export, before synthesis flattening/technology
mapping. Original cell types, bit widths, directions, instance parameters,
source-location attributes, and child-module definitions remain available to
the extraction pipeline. Declared black boxes are not fabricated into compute
primitives. Successful elaboration means the tool could process the design;
it does not by itself establish functional correctness.

Slang arguments use saved command files. This avoids a verified frontend issue
where quotes in a direct Yosys `read_slang` command are forwarded literally as
part of the filename. Paths containing spaces are tested.

## Independent functional checks

`verify_equivalence(...)` accepts original RTL or Yosys JSON for both sides.
Each side is independently prepared/flattened in an isolated Yosys design,
then compared using an equivalence miter and a SAT proof over all defined
primary inputs. A successful result has `equivalent: true` and
`proof_status: proven`. A failed proof with a concrete SAT witness has
`equivalent: false`; unsupported logic, including sequential state, remains
`equivalent: null` / `not_proven`. This first implementation does **not** claim
sequential equivalence, reset correctness, program execution correctness, or
cycle-level workload performance from a combinational proof.

JSON edits must keep each named port's `bits` identical to its same-name netname.
Yosys can otherwise import the netname connectivity and silently discard a
port-only edit. The API now rejects that ambiguity before any evaluation. This
was found using a full authentic Ibex ALU negative control and is regression
tested. At `RV32B=ibex_pkg::RV32BNone`, the original pinned Ibex source and its
hierarchical JSON roundtrip proved equivalent; deliberately inverting result bit
zero produced a SAT counterexample. Both results and the discarded malformed
JSON probe are retained in
`runs/monolith-real-1/independent-validation/ibex-alu-roundtrip-typed/validation.json`.
The enum-typed parameter requires its symbolic value; numeric `0` is rejected by
Slang, with that failed probe also preserved rather than altering upstream RTL.

`simulate_iverilog(...)` runs an explicit HDL testbench with Icarus and `vvp`.
Tool success and any requested exact output-line marker are reported separately.
The authentic-source simulation workflow also checks upstream case IDs and error
counters. Finite vectors are supplementary evidence, never a replacement for an
all-input proof. Deliberately wrong HDL and nonzero testbench exit statuses are
covered by regression tests.

## Synthesis labels and limits

`synthesize_rtl(...)` creates a separate flattened, mapped netlist. Without a
Liberty file, the output contains generic resource counts only. With the pinned
Nangate45 library supplied, ABC maps into those library cells and Yosys reports
actual summed library cell area. Debug-only `$scopeinfo` cells are excluded.
The library hash, source hashes, synthesis commands, parameters, and logs are
retained for every job.

Nangate45 is a generic open research library, expressly not a manufacturable
foundry platform. Its area numbers are synthesis estimates, not placed/routed
chip area. The optional OpenSTA helper reports timing separately with explicit
slew, output load, and wireload assumptions. Neither cell count nor critical-path
delay is treated as matrix-multiplication latency. Power and fabricated-silicon
measurements remain unavailable unless independently supplied with provenance.
See [the native timing build and constraint documentation](real-1-timing.md).

## Reuse and accounting

Each job is keyed by source/header hashes, selected tool metadata, exact script,
parameters, library, and options. Completed results are reused, including failed
proofs, and cached artifacts are checksum-checked. A durable reservation precedes
each job. An interrupted job with no committed result is not silently repeated;
its unknown outcome/cost must be retained and explicitly investigated.

`tool_calls`/`new_tool_calls` count the EDA job subprocesses (one Yosys process or
Icarus plus `vvp`); lightweight cached tool-version probes are environment
discovery, not synthesis/solver/simulation evaluations. Solver-internal steps
are not presented as separately budgeted architectures. The saved logs and
command files allow reproduction without the model.
