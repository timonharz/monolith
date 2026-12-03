#!/usr/bin/env python3
"""Measure the authentic Ibex slow multiplier adapter with the shared Nangate45 policy."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


CAMPAIGN = Path(__file__).resolve().parent
ROOT = CAMPAIGN.parents[3]
sys.path.insert(0, str(ROOT))

from monolith.architecture_eda import synthesize_architecture  # noqa: E402
from monolith.architecture_timing import run_sequential_timing  # noqa: E402
from monolith.real_eda import discover_toolchain, elaborate_rtl  # noqa: E402


IBEX = ROOT / "runs/monolith-real-1/sources/ibex"
REGISTRY = ROOT / "runs/monolith-real-1/sources/manifest.json"
WRAPPER = CAMPAIGN / "candidate/ibex/mul32_stream.sv"
FILES = [IBEX / "rtl/ibex_pkg.sv", IBEX / "rtl/ibex_cheriot_pkg.sv",
         IBEX / "rtl/ibex_multdiv_slow.sv", WRAPPER]
INCLUDE_DIR = IBEX / "vendor/lowrisc_ip/ip/prim/rtl"
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
OUT = CAMPAIGN / "records/ibex"
TOP = "ibex_slow_mul32_stream"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def artifact(path: Path) -> dict[str, str]:
    return {"path": str(path.resolve().relative_to(ROOT)), "sha256": sha(path)}


def save(path: Path, data: dict) -> None:
    if path.exists():
        if json.loads(path.read_text()) == data:
            return
        raise FileExistsError(f"Refusing to change an existing receipt: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def main() -> None:
    registry = json.loads(REGISTRY.read_text())
    row = next(item for item in registry["designs"] if item.get("design_id") == "ibex__ibex_multdiv_slow")
    expected = {item["relative_path"]: item["sha256"] for item in row["source_files"]}
    for path in FILES[:-1]:
        relative = path.relative_to(IBEX).as_posix()
        if expected.get(relative) != sha(path):
            raise ValueError(f"Ibex pinned source hash mismatch: {path}")
    if row.get("commit") != "f4515520c0045bb8ef1e72d46ed82499a6ac5f18":
        raise ValueError("Ibex source commit mismatch")
    functional = CAMPAIGN / "records/functional-simulation-v1/result.json"
    functional_result = json.loads(functional.read_text())
    if functional_result.get("status") != "passed":
        raise ValueError("The shared functional simulation has not passed")
    source_manifest = {
        "schema_version": "monolith-candidate-source-manifest-v1",
        "candidate": "ibex_slow",
        "top": TOP,
        "source_family": "ibex",
        "repository": "https://github.com/lowRISC/ibex",
        "source_commit": row["commit"],
        "license_spdx": row["license_spdx"],
        "source_registry": artifact(REGISTRY),
        "configuration": {"defines": ["SYNTHESIS=1"], "operation": "MD_OP_MULL",
                          "signed_mode": 0, "data_independent_timing": True},
        "files": [artifact(path) for path in FILES],
        "included_headers": [artifact(INCLUDE_DIR / "prim_assert.sv"),
                              artifact(INCLUDE_DIR / "prim_assert_dummy_macros.svh")],
        "include_dirs": [str(INCLUDE_DIR.relative_to(ROOT))],
    }
    save(OUT / "source-manifest.json", source_manifest)
    toolchain = discover_toolchain()
    if not toolchain.get("available"):
        raise RuntimeError("The pinned local Yosys/OpenSTA toolchain is unavailable")
    options = {"include_dirs": [INCLUDE_DIR], "defines": ["SYNTHESIS=1"],
               "frontend": "slang", "tool_root": Path(toolchain["root"])}
    elaboration = elaborate_rtl(FILES, TOP, OUT / "elaboration", timeout=180, **options)
    if elaboration.get("status") != "complete":
        raise RuntimeError(f"Ibex elaboration failed: {elaboration.get('status')}")
    synthesis = synthesize_architecture(
        FILES, TOP, OUT / "synthesis", liberty=LIBERTY,
        driving_cell="BUF_X1", output_load_ff=5.0, timeout=360, **options,
    )
    if synthesis.get("status") != "complete":
        raise RuntimeError(f"Ibex synthesis failed: {synthesis.get('status')}")
    timing = run_sequential_timing(
        synthesis["mapped_verilog"], TOP, LIBERTY, OUT / "timing-original",
        clock_port="clk", reset_port="reset_n", reset_inactive_value=1,
        clock_period_ns=100.0, input_delay_ns=0.2, input_min_delay_ns=0.05,
        output_delay_ns=0.2, output_min_delay_ns=0.0, input_slew_ns=0.05,
        clock_slew_ns=0.05, output_load_ff=5.0, setup_uncertainty_ns=0.1,
        hold_uncertainty_ns=0.02, wire_load_model="5K_hvratio_1_1", timeout=180,
    )
    summary = {
        "schema_version": "monolith-authentic-source-candidate-measurement-v1",
        "candidate_id": "ibex__ibex_slow_mul32_stream_u32_low",
        "status": "timing_measured_mapping_pending" if timing.get("measurement_status") == "measured" else "timing_not_qualified",
        "claim_limit": "Functional evidence is finite simulation. Source-to-map proof of this complete adapter is pending; this candidate is excluded from architecture ranking labels.",
        "source_manifest": artifact(OUT / "source-manifest.json"),
        "functional_simulation": artifact(functional),
        "elaboration": artifact(OUT / "elaboration/result.json"),
        "hierarchical_graph": artifact(Path(elaboration["hierarchical_json"])),
        "synthesis": artifact(OUT / "synthesis/result.json"),
        "mapped_verilog": artifact(Path(synthesis["mapped_verilog"])),
        "mapped_area_library_units": synthesis["metrics"]["cell_area_library_units"],
        "timing": artifact(OUT / "timing-original/result.json"),
        "timing_status": timing.get("measurement_status"),
        "timing_metrics": timing.get("metrics"),
        "technology_library": artifact(LIBERTY),
    }
    save(CAMPAIGN / "measurement-v1.json", summary)
    print(json.dumps({key: summary[key] for key in ("candidate_id", "status", "mapped_area_library_units", "timing_status", "timing_metrics")}))


if __name__ == "__main__":
    main()
