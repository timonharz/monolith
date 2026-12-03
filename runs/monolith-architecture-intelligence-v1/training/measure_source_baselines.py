"""Measure pinned Real-1 source tops under the v1 matched open-library flow.

This adds Tier-B source-baseline receipts without editing the frozen source
manifest, graph corpus, or parent experiment. Sequential timing is not silently
replaced by a combinational estimate; only designs without mapped state receive
the v1 OpenSTA combinational label.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from monolith.real_eda import synthesize_rtl  # noqa: E402
from monolith.real_timing import default_liberty, run_static_timing  # noqa: E402

FAMILY_SPLITS = {"ibex": "train", "picorv32": "train", "serv": "validation", "aes": "test"}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _jsonl(path: Path, rows) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows))
    temporary.replace(path)


def _source_rows(manifest_path: Path):
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "acquired" or manifest.get("independent_parent_design_count") != 4:
        raise ValueError("Expected the frozen four-family Real-1 source manifest")
    rows = manifest.get("designs")
    if not isinstance(rows, list) or len(rows) != 41:
        raise ValueError("Expected all 41 pinned Real-1 module-top records")
    for row in rows:
        if row.get("authentic_source") is not True or row.get("augmentation") is not False:
            raise ValueError(f"Design {row.get('design_id')} is not an admitted raw source")
        if row.get("elaboration_status") not in {"complete", "not_evaluated"}:
            raise ValueError(f"Unexpected frozen elaboration status for {row.get('design_id')}")
        if not row.get("commit") or not row.get("license_spdx") or not row.get("split_group"):
            raise ValueError(f"Design {row.get('design_id')} lacks pinned source lineage")
        if row.get("family") not in FAMILY_SPLITS:
            raise ValueError(f"Design family has no frozen Real-1 split: {row.get('family')}")
        for filename in row.get("files", []):
            if not Path(filename).is_file():
                raise FileNotFoundError(filename)
    return manifest, rows


def run(*, output_dir: Path, timeout: float = 120.0, resume: bool = True):
    source_manifest_path = REPO_ROOT / "runs/monolith-real-1/sources/manifest.json"
    source_manifest, designs = _source_rows(source_manifest_path)
    source_manifest_sha = _sha(source_manifest_path)
    library = default_liberty()
    if library is None:
        raise RuntimeError("Pinned Nangate45 Liberty library is not installed")
    specification = {
        "schema_version": "monolith-v1-source-baseline-measurements-v1",
        "source_manifest": str(source_manifest_path.relative_to(REPO_ROOT)),
        "source_manifest_sha256": source_manifest_sha,
        "source_family_split_policy": "inherit exact Real-1 parent family assignments",
        "family_splits": FAMILY_SPLITS,
        "family_split_policy_sha256": _sha(REPO_ROOT / "runs/monolith-architecture-intelligence-v1/splits/family-policy.json"),
        "library": str(library.relative_to(REPO_ROOT)),
        "library_sha256": _sha(library),
        "synthesis": "Yosys/Slang synth -flatten, DFFLIBMAP, ABC with pinned Nangate45 typical Liberty; no floorplan or routing",
        "timing": "OpenSTA combinational input-to-output only; 0.05 ns input slew, 5 fF output load, 5K_hvratio_1_1 wireload; stateful designs are not measured by this protocol",
        "timeout_seconds_per_stage": timeout,
        "resume": resume,
        "design_count": len(designs),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    campaign_path = output_dir / "campaign.json"
    if campaign_path.exists() and json.loads(campaign_path.read_text()) != specification:
        raise ValueError("Frozen measurement campaign differs; use a new output directory")
    if not campaign_path.exists():
        _write(campaign_path, specification)

    rows_by_id = {}
    rows_path = output_dir / "records.jsonl"
    if resume and rows_path.exists():
        for line in rows_path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                rows_by_id[row["design_id"]] = row

    for index, design in enumerate(designs, 1):
        design_id = design["design_id"]
        existing = rows_by_id.get(design_id)
        if existing and existing.get("status") in {"complete", "synthesis_failed", "timed_out", "invalid"}:
            print(f"[{index}/{len(designs)}] retained {design_id}: {existing['status']}", flush=True)
            continue
        print(f"[{index}/{len(designs)}] measuring {design_id}", flush=True)
        started = time.monotonic()
        row = {
            "measurement_id": "source-baseline:" + design_id,
            "tier": "B_source_baseline",
            "source": {
                "source_set_id": "real-1",
                "source_manifest": "runs/monolith-real-1/sources/manifest.json",
                "source_manifest_sha256": source_manifest_sha,
                "source_family": design["family"],
                "parent_design": design["parent_design"],
                "split_group": design["split_group"],
                "split": FAMILY_SPLITS[design["family"]],
                "repository": design.get("repository_url", design.get("repo_url")),
                "commit": design["commit"],
                "license_spdx": design["license_spdx"],
                "design_id": design_id,
                "top_module": design["top"],
                "source_files": [
                    {"path": Path(filename).relative_to(REPO_ROOT).as_posix(), "sha256": _sha(Path(filename))}
                    for filename in design["files"]
                ],
                "include_dirs": [Path(value).relative_to(REPO_ROOT).as_posix() for value in design.get("include_dirs", [])],
                "configuration": {"parameters": design.get("parameters", {}), "defines": design.get("defines", []),
                                  "configuration_origin": design.get("configuration_origin")},
            },
            "evaluator": {
                "flow": "monolith.real_eda.synthesize_rtl + monolith.real_timing.run_static_timing",
                "flow_commit": None,
                "scripts_sha256": {
                    "monolith/real_eda.py": _sha(REPO_ROOT / "monolith/real_eda.py"),
                    "monolith/real_timing.py": _sha(REPO_ROOT / "monolith/real_timing.py"),
                    "runs/monolith-architecture-intelligence-v1/training/measure_source_baselines.py": _sha(Path(__file__).resolve()),
                },
                "environment_manifest": ".tools/eda-toolchain.json",
                "environment_manifest_sha256": _sha(REPO_ROOT / ".tools/eda-toolchain.json"),
                "timeout_seconds": timeout,
            },
            "technology_and_constraints": {
                "platform": "generic open research library",
                "library": "Nangate45 typical",
                "library_path": str(library.relative_to(REPO_ROOT)),
                "library_sha256": _sha(library),
                "corner": "typical",
                "voltage": None,
                "temperature": None,
                "timing": {"input_slew_ns": 0.05, "output_load_ff": 5.0,
                           "wire_load_model": "5K_hvratio_1_1", "physical_parasitics": False},
            },
            "implementation_stage": "mapped_synthesis",
            "verification": {
                "status": "not_run_for_this_measurement",
                "method": None,
                "interpretation": "Pinned upstream source and completed elaboration are retained; no design-specific functional test was run by this measurement pass.",
            },
            "metrics": {},
            "status": "running",
        }
        design_root = output_dir / design_id
        try:
            synthesis = synthesize_rtl(
                design["files"], design["top"], design_root / "synthesis",
                include_dirs=design.get("include_dirs", []), defines=design.get("defines", []),
                parameters=design.get("parameters", {}), frontend="slang", liberty=library,
                timeout=timeout, resume=resume,
            )
            row["synthesis_receipt"] = str(Path(synthesis["run_dir"]).relative_to(REPO_ROOT) / "result.json")
            row["synthesis_receipt_sha256"] = _sha(Path(synthesis["run_dir"]) / "result.json")
            row["synthesis_status"] = synthesis["status"]
            if synthesis["status"] != "complete":
                row["status"] = "synthesis_failed" if not synthesis.get("timed_out") else "timed_out"
                row["elapsed_seconds"] = time.monotonic() - started
                rows_by_id[design_id] = row
                _jsonl(rows_path, [rows_by_id[key] for key in sorted(rows_by_id)])
                continue

            metrics = synthesis.get("metrics", {})
            row["metrics"]["cell_area_library_units"] = {
                "value": metrics["cell_area_library_units"], "unit": "Nangate45 library area units",
                "label_kind": "tool_reported_synthesis_estimate",
                "source_report": str((Path(synthesis["run_dir"]) / "statistics.json").relative_to(REPO_ROOT)),
                "source_report_sha256": _sha(Path(synthesis["run_dir"]) / "statistics.json"),
            }
            row["metrics"]["cell_count"] = {
                "value": metrics["cell_count"], "unit": "mapped standard cells",
                "label_kind": "tool_reported_synthesis_count",
                "source_report": str((Path(synthesis["run_dir"]) / "statistics.json").relative_to(REPO_ROOT)),
                "source_report_sha256": _sha(Path(synthesis["run_dir"]) / "statistics.json"),
            }
            state_cells = [name for name in metrics.get("cell_types", {})
                           if any(token in name.upper() for token in ("DFF", "SDFF", "DLH", "DLL", "LATCH"))]
            timing = None
            if state_cells:
                row["combinational_timing_status"] = "not_applicable_sequential_cells_present"
                row["mapped_state_cell_types"] = state_cells
            else:
                timing = run_static_timing(
                    synthesis["mapped_verilog"], design["top"], library, design_root / "timing",
                    input_slew_ns=0.05, output_load_ff=5.0, wire_load_model="5K_hvratio_1_1",
                    timeout=timeout, resume=resume,
                )
                row["timing_receipt"] = str(Path(timing["run_dir"]).relative_to(REPO_ROOT) / "result.json")
                row["timing_receipt_sha256"] = _sha(Path(timing["run_dir"]) / "result.json")
                row["combinational_timing_status"] = timing.get("measurement_status", timing.get("status"))
                delay = (timing.get("metrics") or {}).get("critical_path_ns")
                if delay is not None:
                    row["metrics"]["critical_path_ns"] = {
                        "value": delay, "unit": "ns",
                        "label_kind": "tool_reported_prelayout_combinational_sta",
                        "source_report": str((Path(timing["run_dir"]) / "timing-data.txt").relative_to(REPO_ROOT)),
                        "source_report_sha256": _sha(Path(timing["run_dir"]) / "timing-data.txt"),
                    }
            row["status"] = "complete"
            row["elapsed_seconds"] = time.monotonic() - started
        except Exception as error:
            row["status"] = "invalid"
            row["error"] = f"{type(error).__name__}: {error}"
            row["elapsed_seconds"] = time.monotonic() - started
        rows_by_id[design_id] = row
        _jsonl(rows_path, [rows_by_id[key] for key in sorted(rows_by_id)])

    counts = {"design_count": len(rows_by_id), "complete": 0, "synthesis_failed": 0,
              "timed_out": 0, "invalid": 0, "area_labels": 0, "timing_labels": 0}
    by_family = {}
    for row in rows_by_id.values():
        counts[row.get("status", "invalid")] = counts.get(row.get("status", "invalid"), 0) + 1
        counts["area_labels"] += int("cell_area_library_units" in row.get("metrics", {}))
        counts["timing_labels"] += int("critical_path_ns" in row.get("metrics", {}))
        family = row.get("source", {}).get("source_family", "unknown")
        by_family.setdefault(family, {"designs": 0, "area_labels": 0, "timing_labels": 0})
        by_family[family]["designs"] += 1
        by_family[family]["area_labels"] += int("cell_area_library_units" in row.get("metrics", {}))
        by_family[family]["timing_labels"] += int("critical_path_ns" in row.get("metrics", {}))
    summary = {"schema_version": "monolith-v1-source-baseline-measurement-summary-v1",
               "campaign": str(campaign_path.relative_to(REPO_ROOT)), "records": str(rows_path.relative_to(REPO_ROOT)),
               "status": "complete" if counts["design_count"] == len(designs) else "incomplete",
               "counts": counts, "by_family": by_family,
               "limitations": ["Mapped Nangate45 estimates are not post-placement or silicon area.",
                               "Combinational OpenSTA timing excludes stateful path timing and extracted parasitics.",
                               "No power or workload latency is measured by this campaign.",
                               "The measurement pass does not run functional tests; source correctness evidence remains separate." ]}
    _write(output_dir / "summary.json", summary)
    return summary


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=root / "measurements/source-baselines")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(output_dir=args.output_dir, timeout=args.timeout, resume=not args.no_resume), indent=2))


if __name__ == "__main__":
    main()
