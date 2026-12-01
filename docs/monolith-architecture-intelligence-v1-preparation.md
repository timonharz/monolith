# Monolith Architecture Intelligence v1 — preparation notes

Prepared 2026-11-18. This is repository and source research for the proposed
v1 task. It does not begin implementation, training, source acquisition, or
hardware evaluation.

## Research summary

Monolith already has much of the real RTL evidence path requested in the brief.
The useful starting point is to compose a new, isolated architecture research
track from the existing Real-1 RTL pipeline and the v0.3 hierarchical
architecture/compiler work. The universal architecture IR, constrained edit
decoder, and verified proposals for processor-scale changes still need design
work. Neither existing model is already that system.

The best small source pair for validating ingestion is **Ibex + SERV**. Both
are pinned, licensed, present in the Real-1 archive, and have successful native
Yosys/Slang elaboration evidence. They share the RISC-V ISA family but differ
substantially in organization. Two families can qualify a pipeline; two families
cannot substantiate a useful family-held-out learning result. Retain the existing
Ibex/PicoRV32 train, SERV validation, and AES test separation for the Real-1
baseline, then add an independent source family before making cross-family model
claims.

## Existing Monolith work to reuse

### Real-1: authentic RTL ingestion and independent evaluation

The most reusable path is documented in [Real-1](real-1.md),
[source catalog](real-1-sources.md), [extraction](real-1-extraction.md),
[EDA](real-1-eda.md), [simulation](real-1-simulation.md), and
[candidate protocol](real-1-candidates.md).

- Four pinned parent designs already exist: Ibex (`f4515520…`, Apache-2.0),
  PicoRV32 (`ef203c2b…`, ISC), SERV (`f200eb2e…`, ISC), and secworks AES
  (`80dc4718…`, BSD-2-Clause). Their original licenses and per-file hashes are
  retained in `runs/monolith-real-1/sources/manifest.json`.
- Forty-one module tops from those sources passed the saved Yosys hierarchy and
  process checks. Family assignments are Ibex + PicoRV32 for training, SERV for
  validation, and AES for test.
- `monolith.rtl_graph` retains a lossless Yosys module representation, hierarchy,
  parameters, ports, memories, sequential cells, bit-level connections and
  provenance. This is a strong structural foundation, but a generic netlist cell
  graph alone does not justify semantic labels such as “instruction decoder” or
  “register file.” Preserve source hierarchy and design documentation beside
  netlist structure, and mark inferred function explicitly.
- The pinned OSS CAD Suite is already in `.tools/oss-cad-suite-20261101/`:
  Yosys 0.70+286 with Slang, Icarus 14.0 development, Verilator 5.053, ABC,
  EQY and SBY. OpenSTA is built under `.tools/real-1-technology/OpenSTA/`, and
  the Nangate45 research library is present. These binaries are not on the
  current shell `PATH`.
- No OpenROAD executable was found in `PATH` or `.tools`. The current local
  evidence path therefore reaches generic or Nangate45 mapped synthesis and
  pre-layout timing; it does not currently provide placed-and-routed metrics.
- Existing equivalence support proves combinational designs. Unsupported
  sequential candidates remain unproven. The v0.3 verifier also has a bounded
  sequential SAT harness and independent transaction simulation, but its
  arithmetic and interface contract are specifically matrix multiplication.
- Real-1 trained a 605,600-parameter model on four families. Its 192 bounded
  local edit proposals yielded two globally distinct verified circuits, both
  equivalent add/subtract rewrites with unchanged area and timing. No measured
  improvement or trained search advantage was established. This is a useful
  baseline for honest proposal accounting and an argument for improving the
  action space and contract, rather than increasing model size first.

The upstream Ibex documentation says Yosys cannot directly process its full
SystemVerilog source through the ordinary frontend and points to the `syn`
scripts and `sv2v`. Monolith’s pinned Yosys build uses the Slang frontend instead
and already has successful Ibex elaborations. Keep this frontend distinction
explicit in any new source recipe. [Ibex tool requirements](https://github.com/lowRISC/ibex/blob/master/doc/02_user/system_requirements.rst)
and [Slang](https://github.com/MikePopoloski/slang) document the relevant
front-end capabilities.

### v0.3: hierarchical architecture IR and compiler

Read [the v0.3 architecture IR](v03-architecture-ir.md),
[learning](v0.3-architecture-learning.md), [compiler](architecture-compiler.md),
and [source policy](v0.3-sources.md) before designing a new schema.

- It already has a typed hierarchy, directed transfers, arithmetic/storage
  components, execution schedules, signatures, source links, and a compiler
  that emits RTL.
- Its executable contract is signed 8-bit square matrix multiplication with
  signed 32-bit wrapped accumulation. Its source corpus is small: NVDLA and
  Voldemoriarty are training families; DSP is held out. It lacks compatible
  performance labels for learning hardware PPA.
- This is a useful design precedent for graph validation, constrained
  composition, compilation, and provenance. It is not a universal CPU/accelerator
  IR and cannot supply a direct processor-search baseline without a shared
  functional contract and evaluator.
- The original v0.3 campaign is frozen at 40/45 searches by repository
  instruction. Keep it and its diagnostic runs read-only; use the new directory
  requested in the brief.

The source families already include NVDLA (`1a65f1f5…`, NVIDIA Open NVDLA
license), so do not import a second copy as though it were a new family. The
existing record covers a configured CMAC leaf, not a full accelerator. Its
separate qualification reports 1,938 observed frames for the source module, but
those frames are diagnostic evidence with a specific contract; do not silently
convert them into training labels.

## Candidate source assessment

| Candidate | Readiness finding | Suggested timing |
|---|---|---|
| **Ibex** | Already pinned, licensed, elaborated, and has useful upstream verification assets. | First ingestion pair. Use recorded configuration and dependencies. |
| **SERV** | Already pinned, ISC licensed, elaborated, and documents Verilator/FuseSoC and RISC-V compliance testing. Its serial datapath is a useful contrasting CPU structure. | First ingestion pair and existing held-out baseline. [SERV upstream](https://github.com/olofk/serv) |
| **NVDLA** | Already pinned in v0.3; source and license are retained. Existing evidence covers an explicitly configured CMAC leaf and related modules. | Early accelerator family after the new schema can represent its actual widths, validity, and three-stage state. [NVDLA source](https://github.com/nvdla/hw/tree/1a65f1f5b48268accaa47c95f95c2601918be095) |
| **CVA6** | A highly parameterized SystemVerilog family with multiple 32/64-bit configurations and configuration-specific dependencies in `Bender.yml`. It was surveyed locally, but not acquired as a working corpus member. | Later CPU family; pin one named config and its complete dependency closure. [CVA6 docs](https://docs.openhwgroup.org/projects/cva6-user-manual/) |
| **OpenTitan** | Apache-2.0 source with substantial top-level build and simulation flow. Its getting-started guide gives 32 GiB RAM and 512 GiB disk as a minimum for a machine running whole-chip Verilator simulation. | Defer whole-chip integration. Selected IP blocks may be a separate scope after dependency and license review. [OpenTitan setup](https://github.com/lowRISC/opentitan/blob/master/doc/getting_started/README.md) |
| **Rocket Chip** | A Chisel/Scala generator with submodules and external tool dependencies; a named configuration must be elaborated to RTL before graph extraction. | Later. Pin generator, submodules, tools, config, emitted RTL, and source-to-output provenance. [Rocket Chip README](https://github.com/chipsalliance/rocket-chip/blob/master/README.md) |

## Representation and model design implications

1. Keep at least two linked views: a **source/elaboration hierarchy view** for
   module, parameter, state, clock/reset and interface contracts, and a
   **synthesized netlist view** for actual cells, widths, pins, state elements
   and measured implementation. Record exact mappings between them where the
   tools expose them. Keep the original source and Yosys JSON authoritative.
2. Reuse the lossless `rtl_graph` and `architecture_graph` readers where their
   semantics fit. Version a new schema rather than stretching the matrix-only
   executable schema to mean CPU behavior. Preserve direction, signedness,
   widths, clock/reset domains, handshake roles, hierarchy, and cycle/latency
   boundaries; unknown semantics should remain unknown.
3. A graph Transformer needs hardware-specific edge and structural biases.
   Graphormer’s published design uses degree and shortest-path encodings to
   inject graph structure into attention; this is a useful baseline, not a
   hardware model prescription. Full pairwise attention and distances grow
   quadratically with a graph’s node count, so use hierarchy or sparse/local
   attention for larger RTL graphs. [Graphormer paper](https://proceedings.neurips.cc/paper_files/paper/2021/file/f1c1592588411002af340cbaedd6fc33-Paper.pdf)
4. Begin model sizing from the existing compact learner and dataset scale. A
   5–20M model can be implemented as a scalable option, but current independent
   source-family and PPA-label counts do not justify using that range as the
   first default. Preserve trained/untrained, structural-frequency and
   conventional-search controls; report both parameters and independent design
   families.
5. Treat an edit as a change to a contract-bearing architecture IR. The decoder
   should emit a proposed edit plus its expected interface/state/latency effects;
   a deterministic validator checks all affected contracts before RTL emission.
   Repartitioning logic inside a combinational cone can use combinational proof.
   Pipeline depth, state organization, reset, handshakes and memory scheduling
   need an explicit temporal or sequential contract. EQY is intended for
   equivalence checking of design refactors; Monolith must still choose the
   correct sequential and latency relation for each transformation.
   [EQY quickstart](https://yosyshq.readthedocs.io/projects/eqy/en/stable/quickstart.html)

## Evaluation and data rules to carry forward

- Keep hardware source identity, license, commit, all RTL/dependency hashes,
  tool and library identity, parameters, defines, and constraints on every
  source and candidate receipt. Existing source manifests and EDA journals are
  the right patterns.
- Do not mix performance labels from different libraries, corners, timing
  constraints, or measurement stages unless those conditions are represented in
  the model and every comparison is matched. Separate generic cell counts,
  mapped library area, OpenSTA pre-layout delay, and OpenROAD routed outcomes.
- Correctness stays a hard gate. Save invalid, simulation-failed, proof-failed,
  timeout, synthesis-failed, timing-failed, and unevaluated proposals in the raw
  budget. A passing local combinational proof does not certify a processor or a
  latency-changing design.
- For a first trustworthy search comparison, give evolutionary, existing GNN,
  and Graph Transformer methods the same typed edit interface, functional and
  timing contracts, evaluator, raw proposal budget, and wall-clock budget. The
  current GNN matrix generator is not directly comparable to processor search.
- Do not start RL until proposals receive reliable correctness and measured
  hardware-quality feedback. Surrogate ranking may schedule evaluations, but
  only verified EDA outcomes determine claims.

OpenROAD’s official flow covers floorplanning through placement, clock-tree
synthesis, routing, and final timing checks. It is the missing installed stage
for physical-design claims in this checkout. [OpenROAD flow documentation](https://openroad.readthedocs.io/en/latest/main/README.html)

## Recommended kickoff sequence

1. Preserve a baseline snapshot first. `git status` currently reports **no
   commits on `main` and the repository content as untracked**, so Git cannot
   yet provide a normal before/after diff for the existing work.
2. Inventory the complete repo and all run/staging instructions before code
   changes. Keep prior AlphaChip, Trinity, PPO, v0.3, and diagnostic results
   untouched; write only into the new v1 track.
3. Use existing Ibex and SERV source bytes and receipts to qualify the new
   ingestion and schema. Do not add model-training claims on this two-family
   pilot. Expand with a third family before a family-held-out learning result.
4. Freeze one workload/functional contract and one technology/constraint set for
   the first proposal loop. Start with a module scope whose temporal semantics
   and original verification are tractable; add processor-level edits after a
   proven stateful equivalence or ISA-level validation path exists.
5. Reuse proven extraction and evaluator code, then add the smallest new model
   and architecture-edit path that can produce a changed, verified, synthesized
   candidate. Scale the model only when measured hardware outcomes and corpus
   growth support it.

## Official references consulted

- [Ibex System and Tool Requirements](https://github.com/lowRISC/ibex/blob/master/doc/02_user/system_requirements.rst)
- [SERV repository and verification notes](https://github.com/olofk/serv)
- [Slang SystemVerilog compiler](https://github.com/MikePopoloski/slang)
- [Graphormer, NeurIPS 2021](https://proceedings.neurips.cc/paper_files/paper/2021/file/f1c1592588411002af340cbaedd6fc33-Paper.pdf)
- [Yosys EQY equivalence checking](https://yosyshq.readthedocs.io/projects/eqy/en/stable/quickstart.html)
- [OpenROAD documentation](https://openroad.readthedocs.io/en/latest/main/README.html)
- [CVA6 user manual](https://docs.openhwgroup.org/projects/cva6-user-manual/)
- [OpenTitan getting started](https://github.com/lowRISC/opentitan/blob/master/doc/getting_started/README.md)
- [Rocket Chip generator](https://github.com/chipsalliance/rocket-chip/blob/master/README.md)
