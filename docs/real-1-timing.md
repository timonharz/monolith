# Real-1 independent static timing

`monolith.real_timing` runs OpenSTA on the **mapped Verilog produced by Yosys**, independently of Monolith's learned model and analytical simulator. A successful measurement is a pre-layout combinational propagation estimate. It is not executed workload latency, chip frequency, measured power, routed timing, or silicon performance.

The optional toolchain is installed entirely under `.tools/real-1-technology/` and occupies approximately 1 GiB including source, build files, package cache, and dependencies. No global packages were changed. The native Apple Silicon build was tested on the user's M2 Pro.

## Technology and provenance

| Component | Immutable source |
| --- | --- |
| OpenSTA 3.1.0 | [OpenSTA commit f2f431ab](https://github.com/The-OpenROAD-Project/OpenSTA/tree/f2f431abf02a409f3e46aa8d95557353ef6f6a3a) |
| CUDD 3.0.0 | [CUDD commit f54f5333](https://github.com/cuddorg/cudd/tree/f54f533303640afd5dbe47a05ebeabb3066f2a25) |
| Nangate45 typical Liberty | [OpenROAD-flow-scripts commit 202c7fcc](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/blob/202c7fccbce32e86db899c54b0a0f0484f869cc3/flow/platforms/nangate45/lib/NangateOpenCellLibrary_typical.lib) |

The Liberty SHA-256 is `8d540a4d4cf6d09d27c87ad067857a9c0c2eeb023ab7a56e058cd3113db4e9b1`. Its corner is typical, 25 °C, 1.1 V, with time units of 1 ns and capacitance units of 1 fF. The upstream platform explicitly describes this as a **generic, non-manufacturable research/testing technology**. Its license and original Liberty copyright notice are retained. OpenSTA's GPL license is retained with its source.

Local provenance is saved in `.tools/real-1-technology/toolchain.json`, `timing-sources.json`, and `nangate45/manifest.json`. Each timing job independently records the executable and Liberty hashes. The installed OpenSTA executable's SHA-256 was `670a2540fc82749e31f65e63aa88c398680d531a113ad60bd85d7edc961c1719`; a rebuild can legitimately have a different binary hash, which its jobs will record.

## Measurement protocol

- Combinational input-to-output maximum propagation delay only. Flip-flops, latches, and memory instances return an explicit unsupported status and no delay value.
- All input transitions are 50 ps; all outputs have a 5 fF external load. The API accepts other finite positive values for sensitivity analysis.
- An explicit library wire-load model, `5K_hvratio_1_1`, supplies statistical pre-layout interconnect assumptions. No placement, routing, extracted parasitics, clock tree, process variation, or multi-corner analysis is performed.
- A virtual clock of 1,000 ns and zero external input/output delays constrain every port equally. This virtual period is a reporting constraint, not a claimed operating period.
- OpenSTA's actual library unit scales convert SI constraints and returned delays. The full text timing report is retained alongside machine-readable metrics.
- Undefined cell references, combinational loops, missing constraints, and tool failures do not receive numerical timing scores. Designs without a data path also remain unmeasured.
- Power and workload cycle latency remain `null`. Neither is inferred from combinational critical path delay.
- Repeated identical jobs reuse verified artifacts without another tool call. Changed inputs, tools, or constraints require another output directory. An interrupted job with unknown outcome is retained rather than silently retried.

```python
from monolith.real_eda import synthesize_rtl
from monolith.real_timing import default_liberty, run_static_timing

library = default_liberty()
synthesis = synthesize_rtl(
    ["block.sv"], "block", "runs/example/synthesis", liberty=library
)
timing = run_static_timing(
    synthesis["mapped_verilog"], "block", library, "runs/example/timing"
)
if timing["measurement_status"] == "measured":
    print(timing["metrics"]["critical_path_ns"])
```

Use `MONOLITH_OPENSTA=/absolute/path/to/sta` or the API's `executable` argument to select a different installation. This protocol is tested with the pinned OpenSTA version; older versions may lack required commands. Alternative libraries need a valid explicitly named wire-load model.

## Rebuild the native local toolchain

The following commands are for a fresh installation from the repository root, with Apple's command-line developer tools already available. They preserve source licenses and use the checked-in exact package lock, including package hashes. Downloads require internet access; timing evaluation does not.

```bash
technology="$PWD/.tools/real-1-technology"
mkdir -p "$technology/micromamba" "$technology/nangate45"
curl --fail --location \
  https://conda.anaconda.org/conda-forge/osx-arm64/micromamba-2.10.0-0.tar.bz2 \
  --output "$technology/micromamba.tar.bz2"
python - "$technology/micromamba.tar.bz2" <<'PY'
import hashlib, pathlib, sys
assert hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest() == \
    "acef4eaab19ec2174ad5a449e5aad981ca326270db819502ff096a92fc31caa6"
PY
tar -xjf "$technology/micromamba.tar.bz2" -C "$technology/micromamba"
MAMBA_ROOT_PREFIX="$technology/mamba-root" \
  "$technology/micromamba/bin/micromamba" create --no-rc --yes \
  --prefix "$technology/build-deps" --file docs/real-1-build-deps-osx-arm64.txt

git init "$technology/cudd"
git -C "$technology/cudd" remote add origin https://github.com/cuddorg/cudd.git
git -C "$technology/cudd" fetch --depth 1 origin f54f533303640afd5dbe47a05ebeabb3066f2a25
git -C "$technology/cudd" checkout --detach FETCH_HEAD
(
  cd "$technology/cudd"
  ./configure --prefix="$technology/build-deps" --disable-shared --enable-static CFLAGS='-O2 -fPIC'
  make -j4
  make install
)

git init "$technology/OpenSTA"
git -C "$technology/OpenSTA" remote add origin https://github.com/The-OpenROAD-Project/OpenSTA.git
git -C "$technology/OpenSTA" fetch --depth 1 origin f2f431abf02a409f3e46aa8d95557353ef6f6a3a
git -C "$technology/OpenSTA" checkout --detach FETCH_HEAD
PATH="$technology/build-deps/bin:/usr/bin:/bin" \
  "$technology/build-deps/bin/cmake" -S "$technology/OpenSTA" -B "$technology/OpenSTA/build" \
  -DCUDD_DIR="$technology/build-deps" -DCMAKE_PREFIX_PATH="$technology/build-deps" \
  -DTCL_LIBRARY="$technology/build-deps/lib/libtcl8.6.dylib" \
  -DTCL_HEADER="$technology/build-deps/include/tcl.h" \
  -DUSE_TCL_READLINE=OFF -DBUILD_TESTS=OFF
PATH="$technology/build-deps/bin:/usr/bin:/bin" \
  "$technology/build-deps/bin/cmake" --build "$technology/OpenSTA/build" -j4
"$technology/OpenSTA/build/sta" -version

upstream=https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/202c7fccbce32e86db899c54b0a0f0484f869cc3/flow/platforms/nangate45
curl --fail --location "$upstream/lib/NangateOpenCellLibrary_typical.lib" \
  --output "$technology/nangate45/NangateOpenCellLibrary_typical.lib"
curl --fail --location "$upstream/LICENSE" --output "$technology/nangate45/LICENSE"
curl --fail --location "$upstream/README.md" --output "$technology/nangate45/README.md"
python - "$technology/nangate45/NangateOpenCellLibrary_typical.lib" <<'PY'
import hashlib, pathlib, sys
assert hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest() == \
    "8d540a4d4cf6d09d27c87ad067857a9c0c2eeb023ab7a56e058cd3113db4e9b1"
PY
python -m pytest tests/test_real_timing.py -q
```

The lockfile contains public package URLs only. Do not publish raw package-manager caches or authenticated channel configuration. OpenSTA's upstream unit tests were not built; Monolith's nine integration and validation tests independently exercise actual-library delay, load sensitivity, cache integrity, quoted filenames, unsupported sequential designs, pathless designs, unresolved cells, combinational loops, and invalid constraints.
