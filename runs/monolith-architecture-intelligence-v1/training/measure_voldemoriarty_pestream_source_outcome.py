#!/usr/bin/env python3
"""Measure the complete pinned Voldemoriarty PeStream source top.

The three structural views of PeStream are not all assigned the top-level
measurement. This record joins only the exact full-parent graph to the exact
upstream RTL and measured mapped netlist. The result stays outside ranker
training unless behavioral/specification verification is added separately.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
TRACK = ROOT / "runs/monolith-architecture-intelligence-v1"
OUT = TRACK / "source-expansion/voldemoriarty-pestream-source-outcomes-v1"
DESIGN_ID = "voldemoriarty_matmul__PeStream"
TOP = "PeStream"
SOURCE = ROOT / "runs/monolith-v0.3/sources/audit-voldemoriarty/PeStream.v"
SOURCE_MANIFEST = ROOT / "runs/monolith-v0.3/sources/manifest.json"
GRAPH_PATH = TRACK / "dataset/source-architecture/graphs.jsonl"
GRAPH_MANIFEST = TRACK / "dataset/source-architecture/manifest.json"
ARCHITECTURE_ROWS = ROOT / "runs/monolith-v0.3/corpus/architectures.jsonl"
HIERARCHY = ROOT / "runs/monolith-v0.3/sources/elaboration/voldemoriarty_matmul__PeStream/hierarchy.json"

sys.path.insert(0, str(ROOT))
from monolith.architecture_timing import run_sequential_timing  # noqa: E402
from monolith.real_eda import discover_toolchain, synthesize_rtl  # noqa: E402
from monolith.real_timing import default_liberty  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def canonical_sha(row: dict) -> str:
    return hashlib.sha256(json.dumps(row, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False).encode()).hexdigest()


def verify_lineage() -> tuple[dict, dict]:
    manifest = json.loads(SOURCE_MANIFEST.read_text())
    family = next(row for row in manifest["sources"] if row.get("family") == "voldemoriarty_matmul")
    if family.get("authentic_source") is not True or family.get("augmentation") is not False:
        raise ValueError("Voldemoriarty source is not an unaugmented authentic upstream source")
    if sha(SOURCE) != "417df0f5d4697b0b29a6ae41918ae13ee041ad8be82de9230d2beaf7697b713b":
        raise ValueError("Pinned PeStream source hash changed")
    graph_rows = [json.loads(line) for line in GRAPH_PATH.read_text().splitlines() if line.strip()]
    matches = [row for row in graph_rows if row.get("provenance", {}).get("design_id") == DESIGN_ID]
    # The existing graph corpus contains the full parent design and two region views.
    full = []
    source_lines = ARCHITECTURE_ROWS.read_text().splitlines()
    for graph in matches:
        ref = graph["source_reference"]
        record = json.loads(source_lines[ref["line"] - 1])
        if record.get("complete_parent_design") is True:
            full.append((graph, record))
    if len(full) != 1:
        raise ValueError(f"Expected one full-parent PeStream graph, found {len(full)}")
    graph, architecture_record = full[0]
    graph_manifest = json.loads(GRAPH_MANIFEST.read_text())
    if sha(GRAPH_PATH) != graph_manifest["corpus_sha256"]:
        raise ValueError("Frozen graph-corpus hash mismatch")
    if canonical_sha(architecture_record) != graph["source_reference"]["record_sha256"]:
        raise ValueError("Graph does not link to the exact architecture row")
    hierarchy_sha = sha(HIERARCHY)
    if architecture_record["provenance"].get("hierarchical_json_sha256") != hierarchy_sha:
        raise ValueError("Full-parent graph does not match the pinned hierarchy")
    if architecture_record["provenance"].get("source_commit") != family["commit"]:
        raise ValueError("Graph commit does not match the pinned upstream source")
    return {"graph": graph, "architecture_record": architecture_record,
            "hierarchy_sha256": hierarchy_sha, "source_family": family}, manifest


def prove_source_to_mapped(mapped: Path, synthesis_dir: Path, liberty: Path, out: Path,
                           timeout: int) -> dict:
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite proof attempt: {out}")
    out.mkdir(parents=True, exist_ok=False)
    yosys = discover_toolchain()["tools"]["yosys"]
    q = lambda p: '"' + str(p.resolve()).replace("\\", "\\\\").replace('"', '\\"') + '"'
    script = out / "equivalence.ys"
    script.write_text(
        f"design -reset\nread_liberty -ignore_miss_func {q(liberty)}\nread_slang -F sources_0.f\n"
        f"hierarchy -check -top {TOP}\nflatten\nproc\nopt\nrename {TOP} source_gold\ndesign -stash gold\n"
        f"design -reset\nread_liberty -ignore_miss_func {q(liberty)}\nread_verilog {q(mapped)}\n"
        f"hierarchy -check -top {TOP}\nflatten\nproc\nopt\nrename {TOP} mapped_gate\ndesign -stash gate\n"
        "design -reset\ndesign -copy-from gold source_gold\ndesign -copy-from gate mapped_gate\n"
        "miter -equiv -make_assert source_gold mapped_gate source_miter\nhierarchy -check -top source_miter\n"
        "flatten\nproc\nopt\nasync2sync\nopt\nsat -seq 2 -prove-asserts -set-init-zero -verify\nstat\n")
    log = out / "yosys.log"
    try:
        run = subprocess.run([yosys, "-ql", str(log), str(script)], cwd=synthesis_dir,
                             capture_output=True, text=True, timeout=timeout)
        rc, stdout, stderr = run.returncode, run.stdout, run.stderr
    except subprocess.TimeoutExpired as exc:
        rc = None
        stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
    (out / "stdout.log").write_text(stdout)
    (out / "stderr.log").write_text(stderr)
    log_text = log.read_text(errors="replace") if log.exists() else ""
    result = {
        "protocol": "monolith-source-to-nangate45-sequential-equivalence-async2sync-v1",
        "status": "pass" if rc == 0 and "SAT proof finished - no model found" in log_text else "not_proven",
        "top": TOP,
        "source_sha256": sha(SOURCE),
        "mapped_netlist_sha256": sha(mapped),
        "technology_library_sha256": sha(liberty),
        "method": "Exact source filelist and mapped Verilog; Liberty sequential models; all-output miter; async2sync; two-cycle SAT with zero initial state.",
        "scope": "Bounded mapping fidelity only. Does not prove arbitrary reset/handshake sequences or upstream matrix specification correctness.",
        "script": rel(script), "script_sha256": sha(script),
        "log": rel(log) if log.exists() else None, "log_sha256": sha(log) if log.exists() else None,
        "return_code": rc,
    }
    (out / "result.json").write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=float, default=240.0)
    parser.add_argument("--proof-timeout", type=int, default=900)
    args = parser.parse_args()
    if (OUT / "record.json").exists() or (OUT / "summary.json").exists():
        raise FileExistsError(f"Refusing to overwrite frozen source-outcome snapshot: {OUT}")
    lineage, _ = verify_lineage()
    liberty = default_liberty()
    if liberty is None:
        raise RuntimeError("Pinned Nangate45 Liberty unavailable")
    OUT.mkdir(parents=True, exist_ok=True)
    synthesis = synthesize_rtl([SOURCE], TOP, OUT / "synthesis", defines=["SYNTHESIS=1"],
                               frontend="slang", liberty=liberty, timeout=args.timeout, resume=True)
    if synthesis["status"] != "complete":
        raise RuntimeError(f"PeStream synthesis failed: {synthesis['status']}")
    mapped = Path(synthesis["mapped_verilog"])
    timing = run_sequential_timing(
        mapped, TOP, liberty, OUT / "timing", clock_port="clk", reset_port=None,
        clock_period_ns=100.0, input_delay_ns=0.2, input_min_delay_ns=0.05,
        output_delay_ns=0.2, output_min_delay_ns=0.0, input_slew_ns=0.05,
        clock_slew_ns=0.05, output_load_ff=5.0, setup_uncertainty_ns=0.1,
        hold_uncertainty_ns=0.02, wire_load_model="5K_hvratio_1_1",
        timeout=args.timeout, resume=True)
    proof = prove_source_to_mapped(mapped, Path(synthesis["run_dir"]), liberty,
                                   OUT / "source-to-mapped-proof/attempt-v1", args.proof_timeout)
    record = {
        "schema_version": "monolith-authentic-source-outcome-v1",
        "record_id": DESIGN_ID,
        "provenance_tier": "A_authentic_open_source_RTL_baseline_additive",
        "source": {
            "family": "voldemoriarty_matmul", "top": TOP,
            "repository": lineage["source_family"]["repository_url"],
            "commit": lineage["source_family"]["commit"], "license": "MIT",
            "source_path": rel(SOURCE), "source_sha256": sha(SOURCE),
            "source_manifest_path": rel(SOURCE_MANIFEST), "source_manifest_sha256": sha(SOURCE_MANIFEST),
            "hierarchy_sha256": lineage["hierarchy_sha256"],
        },
        "architecture_graph": {
            "corpus_path": rel(GRAPH_PATH), "corpus_sha256": sha(GRAPH_PATH),
            "record_id": lineage["graph"]["record_id"],
            "source_architecture_line": lineage["graph"]["source_reference"]["line"],
            "source_architecture_record_canonical_sha256": lineage["graph"]["source_reference"]["record_sha256"],
            "scope": "Full parent design only; two region/window graphs are not labeled with this PPA.",
        },
        "ppa_outcome": {
            "technology": "Nangate45 typical; generic research library",
            "mapped_cell_area_library_units": synthesis["metrics"]["cell_area_library_units"],
            "mapped_cell_count": synthesis["metrics"]["cell_count"],
            "timing_status": timing["measurement_status"],
            "estimated_min_period_ns": timing["metrics"]["estimated_min_period_ns"],
            "operating_period_ns": timing["metrics"]["operating_period_ns"],
            "estimated_frequency_hz": timing["metrics"]["estimated_frequency_hz"],
            "latency_cycles": None, "throughput": None, "power": None,
            "physical_parasitics": False,
        },
        "verification": {
            "source_to_mapped_bounded_equivalence": proof,
            "upstream_behavioral_or_specification_test": {"status": "not_run",
                "reason": "No runnable behavioral testbench is present in the pinned source snapshot."},
        },
        "receipts": {
            "synthesis": {"path": rel(Path(synthesis["run_dir"]) / "result.json"), "sha256": sha(Path(synthesis["run_dir"]) / "result.json"),
                          "mapped_netlist_sha256": sha(mapped)},
            "timing": {"path": rel(OUT / "timing/result.json"), "sha256": sha(OUT / "timing/result.json")},
        },
        "dataset_admission": {"eligible_for_source_baseline_catalog": True,
            "eligible_for_same_spec_architecture_ranking": False,
            "reason": "Source mapping proof only; no behavioral/specification test and no same-spec architecture alternatives."},
        "limitations": [
            "Full source module is an authentic upstream Chisel-generated Verilog top; this is not a verified matrix workload implementation.",
            "Two additional region/window graphs exist, but they are not labeled with this top-level result.",
            "Source-to-mapped SAT is bounded to two cycles after async2sync and proves mapping fidelity only.",
            "Pre-layout Nangate45 estimates have no placement, routing, extracted parasitics, power, or silicon results.",
        ],
    }
    (OUT / "record.json").write_text(json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n")
    summary = {
        "schema_version": "monolith-authentic-source-outcomes-summary-v1",
        "dataset_id": "voldemoriarty-pestream-source-outcomes-v1",
        "status": "complete",
        "record_count": 1,
        "source_families": {"voldemoriarty_matmul": 1},
        "record": "runs/monolith-architecture-intelligence-v1/source-expansion/voldemoriarty-pestream-source-outcomes-v1/record.json",
        "record_sha256": sha(OUT / "record.json"),
        "source_to_mapped_bounded_equivalence_count": int(proof["status"] == "pass"),
        "timing_measured_count": int(timing["measurement_status"] == "measured"),
        "ranker_admission_count": 0,
        "interpretation": "One authentic accelerator source-top measurement linked only to its exact full-parent graph; no source functional claims or ranking eligibility are inferred.",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
