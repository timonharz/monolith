#!/usr/bin/env python3
"""Map and time both pinned N=2 matrix engines without admitting ranker labels."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[3]
TRACK = ROOT / "runs/monolith-architecture-intelligence-v1"
SOURCE = ROOT / "runs/monolith-v0.3/sources/audit-bgordeev"
BASE = TRACK / "source-expansion/bgordeev-int8-matmul-n2-source-pair-v1"
OUT = BASE / "hardware-v1"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TRACK / "training"))
import qualify_bgordeev_int8_matmul_source_outcomes_v2 as prior  # noqa: E402
from monolith.nangate45_capacitance_repair import repair_netlist  # noqa: E402
from measure_sequential_source_timing import prove_postmap_equivalence  # noqa: E402
from run_bgordeev_n2_source_campaign_v1 import ref, sha  # noqa: E402


PARAMETERS = {"DATA_WIDTH": 8, "ACC_WIDTH": 32, "MATRIX_SIZE": 2}
VARIANTS = {
    "sequential": {"top": "sequential_matmul", "files": [SOURCE / "rtl/sequential_matmul.sv"]},
    "systolic": {"top": "matmul_controller", "files": [SOURCE / "rtl/matmul_controller.sv",
                                                SOURCE / "rtl/systolic_array.sv",
                                                SOURCE / "rtl/systolic_pe.sv"]},
}


def run_variant(name: str, spec: dict, timeout: float) -> dict:
    root = OUT / name
    root.mkdir()
    started = time.monotonic()
    files, top = spec["files"], spec["top"]
    elaboration = prior.elaborate(files, top, root / "elaboration", timeout)
    synthesis = prior.synthesize(files, top, root / "synthesis", timeout)
    if elaboration["status"] != "complete" or synthesis["status"] != "complete":
        raise RuntimeError(f"N=2 {name} elaboration or synthesis failed")
    original = Path(synthesis["mapped_verilog"])
    current = original
    timing = prior.run_timing(current, top, root / "timing-original", timeout)
    repairs = []
    for pass_index in range(1, 4):
        if timing["measurement_status"] != "design_rule_violations":
            break
        log = Path(timing["log_path"])
        if "max capacitance" not in log.read_text(errors="replace").lower():
            break
        repair_path = root / f"repair-pass-{pass_index:02d}" / "mapped-buffered.v"
        repair = repair_netlist(current, log, repair_path, max_loads_per_buffer=3)
        eq = prove_postmap_equivalence(original, repair_path, prior.LIBERTY, top,
                                       root / f"repair-pass-{pass_index:02d}" / "postmap-equivalence",
                                       timeout=int(timeout))
        timing_after = prior.run_timing(repair_path, top,
                                        root / f"timing-repair-pass-{pass_index:02d}", timeout)
        repairs.append({"repair_receipt": ref(repair_path.with_suffix(".v.repair.json")),
                        "mapped_repair_equivalence": eq,
                        "timing_receipt": ref(root / f"timing-repair-pass-{pass_index:02d}" / "result.json"),
                        "inserted_buffer_count": repair["buffer_count"]})
        if eq["status"] != "pass":
            break
        current, timing = repair_path, timing_after
    area_before = float(synthesis["metrics"]["cell_area_library_units"])
    area_after = area_before + sum(r["inserted_buffer_count"] for r in repairs) * prior.liberty_buf_area()
    return {
        "status": "timing_qualified_pending_source_map_proof" if timing["measurement_status"] == "measured"
                  and all(r["mapped_repair_equivalence"]["status"] == "pass" for r in repairs)
                  else "timing_not_qualified",
        "name": name, "top": top, "parameters": PARAMETERS, "source_files": [ref(path) for path in files],
        "architecture_graph": ref(Path(elaboration["hierarchical_json"])),
        "elaboration_receipt": ref(root / "elaboration/result.json"),
        "synthesis_receipt": ref(root / "synthesis/result.json"),
        "original_mapped_netlist": ref(original), "final_mapped_netlist": ref(current),
        "mapped_cell_area_library_units_before_repair": area_before,
        "mapped_cell_area_library_units_after_repair": area_after,
        "timing_receipt": ref(root / ("timing-original" if not repairs else f"timing-repair-pass-{len(repairs):02d}") / "result.json"),
        "timing_status": timing["measurement_status"], "timing_metrics": timing["metrics"],
        "electrical_repairs": repairs,
        "evaluation_runtime_seconds": time.monotonic() - started,
        "interpretation": "Nangate45 typical prelayout Yosys/ABC mapped area and OpenSTA sequential timing, with unchanged matched constraints. Source-to-final-map proof is pending and this record is not a ranker label.",
    }


def main() -> None:
    source_receipt_path = BASE / "source-campaign.json"
    source_receipt = json.loads(source_receipt_path.read_text())
    if source_receipt["status"] != "passed" or source_receipt["simulation_test_count"] != 14:
        raise ValueError("N=2 finite source campaign has not passed")
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite an existing hardware campaign: {OUT}")
    prior.PARAMETERS = PARAMETERS
    OUT.mkdir()
    rows = {}
    errors = {}
    for name, spec in VARIANTS.items():
        try:
            rows[name] = run_variant(name, spec, 600)
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"
        print(json.dumps({"variant": name, "status": rows.get(name, {}).get("status"),
                          "timing": rows.get(name, {}).get("timing_status"),
                          "error": errors.get(name)}), flush=True)
    receipt = {"schema_version": "monolith-bgordeev-n2-hardware-v1",
               "status": "timing_qualified_pending_proof" if len(rows) == 2 and not errors
                         and all(row["status"] == "timing_qualified_pending_source_map_proof" for row in rows.values())
                         else "incomplete",
               "source_campaign": ref(source_receipt_path), "library": ref(prior.LIBERTY),
               "shared_specification": "N=2 signed INT8 matrix multiplication, INT32 output accumulation, single start/done, row-major result",
               "variants": rows, "errors": errors,
               "admitted_to_training": False,
               "limitations": ["No source-to-final-map proof or post-map functional test in this receipt.",
                               "Prelayout timing excludes placement, routing, extracted parasitics, and silicon."]}
    (OUT / "result.json").write_text(json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": receipt["status"],
                      "variants": {k: {"area": v["mapped_cell_area_library_units_after_repair"],
                                        "min_period_ns": v["timing_metrics"].get("estimated_min_period_ns"),
                                        "timing_status": v["timing_status"]} for k, v in rows.items()},
                      "errors": errors}, indent=2))
    if receipt["status"] == "incomplete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
