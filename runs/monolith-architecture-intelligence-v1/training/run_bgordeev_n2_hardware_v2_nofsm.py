#!/usr/bin/env python3
"""Fresh N=2 map/timing campaign with binary FSM encoding retained."""

from __future__ import annotations

import json
from pathlib import Path
import time

from run_bgordeev_n2_source_campaign_v1 import ROOT, TRACK, ref
import run_bgordeev_n2_hardware_v1 as hardware_v1
import qualify_bgordeev_int8_matmul_source_outcomes_v2 as prior
from monolith.real_eda import _finish, _quote, _run_yosys, _sources, discover_toolchain


BASE = TRACK / "source-expansion/bgordeev-int8-matmul-n2-source-pair-v1"
OUT = BASE / "hardware-v2-nofsm"


def synthesize_nofsm(files: list[Path], top: str, out: Path, timeout: float) -> dict:
    out.mkdir(parents=True, exist_ok=False)
    filelists = {}
    read = prior.read_script(files, top, filelists)
    lib = _quote(prior.LIBERTY.resolve())
    script = (read + f"hierarchy -check -top {top}\nsynth -top {top} -flatten -nofsm -noabc\n"
              f"delete t:$scopeinfo\ndfflibmap -liberty {lib}\nabc -liberty {lib}\nclean\n"
              f"tee -o statistics.json stat -json -liberty {lib}\n"
              "write_verilog -noattr mapped.v\nwrite_json mapped.json\n")
    spec = {"kind": "synthesis", "source": _sources([*files, prior.LIBERTY]), "top": top,
            "parameters": hardware_v1.PARAMETERS, "frontend": "Slang exact upstream RTL",
            "liberty": str(prior.LIBERTY.resolve()), "toolchain": discover_toolchain(),
            "constraints": "Yosys synth -nofsm -flatten -noabc, ABC Nangate45 typical prelayout map; no RTL change"}
    result = _run_yosys(out, spec, script, ["statistics.json", "mapped.v", "mapped.json"],
                        timeout, True, discover_toolchain(), filelists)
    base = Path(result["run_dir"])
    metrics = {"cell_count": None, "wire_bits": None, "cell_area_library_units": None, "cell_types": {}}
    if result["status"] == "complete":
        stats = json.loads((base / "statistics.json").read_text())
        design = stats.get("design") or stats.get("modules", {}).get("\\" + top) or stats.get("modules", {}).get(top) or {}
        metrics = {"cell_count": design.get("num_cells"), "wire_bits": design.get("num_wire_bits"),
                   "cell_area_library_units": design.get("area"),
                   "cell_types": design.get("num_cells_by_type", {})}
    return _finish(result, metrics=metrics, mapped_verilog=str(base / "mapped.v"),
                   mapped_json=str(base / "mapped.json"), stats_json=str(base / "statistics.json"),
                   label_quality_tier="eda_synthesis_estimate",
                   limitations=["Nangate45 mapped area is prelayout cell area; no placement, route, power, or silicon result."])


def main() -> None:
    source_path = BASE / "source-campaign.json"
    source = json.loads(source_path.read_text())
    if source["status"] != "passed":
        raise ValueError("Pinned N=2 source campaign did not pass")
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite an existing -nofsm campaign: {OUT}")
    prior.PARAMETERS = hardware_v1.PARAMETERS
    prior.synthesize = synthesize_nofsm
    hardware_v1.OUT = OUT
    OUT.mkdir()
    rows = {}
    errors = {}
    started = time.monotonic()
    for name, spec in hardware_v1.VARIANTS.items():
        try:
            rows[name] = hardware_v1.run_variant(name, spec, 600)
            rows[name]["synthesis_options"] = "synth -flatten -nofsm -noabc; dfflibmap; abc Nangate45"
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"
        print(json.dumps({"variant": name, "status": rows.get(name, {}).get("status"),
                          "timing": rows.get(name, {}).get("timing_status"),
                          "error": errors.get(name)}), flush=True)
    receipt = {"schema_version": "monolith-bgordeev-n2-hardware-v2-nofsm",
               "status": "timing_qualified_pending_proof" if len(rows) == 2 and not errors
                         and all(row["status"] == "timing_qualified_pending_source_map_proof" for row in rows.values())
                         else "incomplete",
               "source_campaign": ref(source_path), "library": ref(prior.LIBERTY),
               "synthesis_options": "synth -flatten -nofsm -noabc; dfflibmap; abc Nangate45",
               "shared_specification": "N=2 signed INT8 matrix multiplication, INT32 output accumulation, single start/done, row-major result",
               "variants": rows, "errors": errors, "elapsed_seconds": time.monotonic() - started,
               "admitted_to_training": False,
               "limitations": ["Fresh -nofsm map is a distinct technology-mapping flow from hardware-v1.",
                               "No source-to-final-map proof or post-map functional test in this receipt.",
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
