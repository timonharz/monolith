# Monolith Real-1: authentic source provenance

The first corpus contains **four upstream parent designs, 41 selected module
tops and 82 original files (1,494,717 bytes)**. These are authentic source bytes,
not a synthetic architecture dataset. A top, its child modules and extracted
graph windows remain correlated observations from one parent design. The
corpus contains no physical-silicon measurements and no imported performance
labels. Any local synthesis or verification results are separate artifacts.

## Acquired sources

| Parent design / split group | Exact upstream commit | License retained | Files | Module tops | Scope |
|---|---|---|---:|---:|---|
| [Ibex](https://github.com/lowRISC/ibex/tree/f4515520c0045bb8ef1e72d46ed82499a6ac5f18) | `f4515520c0045bb8ef1e72d46ed82499a6ac5f18` | Apache-2.0; LICENSE, NOTICE and CREDITS.md | 44 | 12 | Original processor blocks and dependencies; not a complete Ibex system |
| [PicoRV32](https://github.com/YosysHQ/picorv32/tree/ef203c2b0a3fb793280f5114941416c425c5b461) | `ef203c2b0a3fb793280f5114941416c425c5b461` | ISC; COPYING | 4 | 7 | Processor, bus wrappers and arithmetic coprocessors |
| [SERV](https://github.com/olofk/serv/tree/f200eb2ed7b69ac1c6b8eddd47654522aeee5ce8) | `f200eb2ed7b69ac1c6b8eddd47654522aeee5ce8` | ISC; LICENSE | 20 | 15 | Bit-serial processor, register storage and constituent modules |
| [secworks AES](https://github.com/secworks/aes/tree/80dc4718e1dcbbdb4b0dd1bdb393d8f7b98981dc) | `80dc4718e1dcbbdb4b0dd1bdb393d8f7b98981dc` | BSD-2-Clause; LICENSE | 14 | 7 | Iterative cryptographic accelerator and original testbenches |

Every downloaded file retains its original relative path. File records contain
the immutable raw-source URL, Git blob SHA-1, SHA-256 and byte length. Git blob
hashes are checked against a catalog frozen from each pinned repository tree.
The original source headers and license notices remain intact. Source count
includes documentation, license files, include files and testbenches; it is
not the number of training graphs. Selected tops and ordered compiler inputs
are listed individually in `sources/manifest.json`.

The intended initial family split is Ibex + PicoRV32 for training, SERV for
validation and AES for testing. All modules, parameter elaborations and graph
windows from a parent must inherit its split group. Two training parents and
one parent in each held-out split provide a pipeline and limited transfer
test, not broad evidence of processor or accelerator generalization. Additional
windows cannot increase the number of independent parent designs.

## Elaboration evidence and configuration

All 41 selected tops passed native Yosys `read_slang`, hierarchy checks and
process lowering in the initial source probe on 2026-11-01. Exact commands,
return codes, durations and complete logs are retained under
`runs/monolith-real-1/sources/elaboration-probes/`. This validates front-end
compatibility. It does not prove full functional correctness, workload
performance, technology timing or physical implementation quality.

Compiler inputs use original module defaults and `SYNTHESIS=1`. One leaf,
`serv_rf_ram`, has a placeholder default width of zero, so its standalone top
uses `width=2, csr_regs=4`. These are precisely the values passed by the default
`serv_rf_top` parent: `RF_WIDTH=W*2` with `W=1`, and `CSR_REGS=WITH_CSR*4` with
`WITH_CSR=1`. This source-derived configuration is recorded in the design
manifest. It is not counted as an additional architecture or augmented example.

The Ibex dependency closure includes original assertion headers, flop macros
and package definitions. The dependency probe initially found the missing
`prim_flop_macros.sv`; acquiring that unchanged upstream file resolved it.
The provisional manifest is preserved as `manifest-provisional.json` for audit;
only `manifest.json` describes the complete corpus. No RTL was edited to make
elaboration pass. No HDL from graph unit-test fixtures enters this corpus.

## Acquisition and resuming

The source API is independent of EDA and training:

```python
from monolith.real_sources import acquire_sources

manifest = acquire_sources("runs/monolith-real-1")
# Offline revalidation and resume; fails if any pinned source is missing.
manifest = acquire_sources("runs/monolith-real-1", allow_download=False)
```

Optional `source_ids=["ibex", "picorv32"]` selects a smaller corpus in a
separate run directory. Acquisition reuses only byte-identical files, rejects
edited cached files, verifies downloads before atomic replacement and refuses
to silently change an existing manifest's revision or selection. Source paths
and symlinks must remain within the requested run directory. Files are acquired
individually, so there is no untrusted archive extraction. Successful resumes
preserve the manifest bytes.

`source_id`, `parent_design`, `family` and `split_group` identify the parent.
`design_id` identifies a selected module top. `source_files` and
`dependency_files` preserve file provenance; `files`, `include_dirs`, `defines`
and `parameters` are the elaboration inputs. Each source record has
`authenticity="authentic_upstream_rtl"`, `augmentation=false`,
`quality_tier="authentic_rtl"` and an empty measurement-label collection.
These fields must not be copied onto model-generated RTL as if it were an
authentic source design.

## Larger sources investigated, not ingested

**CircuitNet 3.0.** The [official repository](https://github.com/sklp-eda-lab/iclr-circuitnet_3.0/)
and [canonical dataset card](https://huggingface.co/datasets/SKLP-EDA-LAB/CircuitNet3.0)
report 8,659 original validated RTL designs and 15,863 instances after
augmentation. The card lists source-level partitions, timing labels AT/WNS/TNS,
power summaries, and incrementally released layout artifacts. Commercial PDKs,
restricted standard-cell libraries and proprietary EDA binaries are excluded.
Its current approximately 1.03 GB release is a plausible next ingestion target;
it was not downloaded for this initial controlled corpus. Admission requires
an explicit original-versus-augmented mapping, per-design origin/license audit,
parent grouping and measurement-condition provenance. Published counts are not
Monolith's acquired sample counts. The dataset's EDA labels would remain
published engineering estimates, not locally reproduced or fabricated-chip
measurements. The official repository currently links the SKLP-EDA-LAB dataset;
an older author-account mirror also exists.

**OpenABC-D.** The [official README](https://github.com/NYU-MLDA/OpenABC/blob/master/README.md)
describes 29 parent hardware IPs processed by 1,500 synthesis recipes each,
retaining intermediate/final AIGs and mapped area/delay. The full archive is
1.4 TB and requires about 3 TB to download and unpack; a roughly 19 GB ML-ready
release is also available. These many synthesis states are correlated variants
of 29 parent designs, not independently engineered architectures. No archive
was downloaded here. A future import should preserve parent IP, synthesis
recipe, tool/library identities and source-versus-transformation provenance.
An AIG alone does not recover the original processor hierarchy or workload
execution time.

**Gemmini.** The [upstream build instructions](https://github.com/ucb-bar/gemmini/blob/master/README.md)
describe a Chisel accelerator integrated with Chipyard, software and simulator
dependencies. We inspected upstream revision
`8c3f9923a44a2fe2c7930587be297d6d4f8c09ca`, but did not run a full Chipyard
elaboration. Raw Scala or an isolated clock-gating RTL file would not constitute
an extracted Gemmini accelerator. The next ingestion should pin the complete
Chipyard dependency tree and a documented accelerator configuration, elaborate
it, retain generated-RTL provenance and run a supplied workload.

**CVA6.** The [upstream dependency manifest](https://github.com/openhwfoundation/cva6/blob/master/Bender.yml)
contains configuration-specific packages and external dependencies. Revision
`742dc82a0c706e0a3bfb98b709fd3ee06d50d12a` was surveyed, not acquired as a working
corpus member. A future import needs a named supported configuration and the
complete pinned dependency closure. Native SystemVerilog support is available;
the limitation here is scope and validation coverage, not a prohibition on
modern RTL.

The selected four projects make provenance, family holdout and independent
tool evaluation concrete within a small local footprint. They do not replace
the need for substantially broader authentic architecture coverage.
