#!/usr/bin/env python3
"""Freeze a verified cross-family one-entry FIFO comparison."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from run_hardware import DESIGNS, LIBERTY, ROOT, RUN


OUT = RUN / "qualification-v1"
PINS = ROOT / "runs/monolith-public-allocation-corpus-v2/pins.json"
ZTREE = ROOT / "runs/monolith-public-allocation-corpus-v2/upstream-metadata/zprize/tree.json"
PMANIFEST = ROOT / "runs/monolith-architecture-intelligence-v1/source-expansion/cva6-v5.3.0-source-manifest.json"
ZROOT = ROOT / "runs/monolith-public-allocation-corpus-v2/sources/zprize"
PROOT = ROOT / "runs/monolith-architecture-intelligence-v1/source-expansion/upstream/cva6-v5.3.0"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_blob(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def ref(path: Path) -> dict:
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)}


def canonical_sha(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def load_pass(path: Path) -> dict:
    result = json.loads(path.read_text())
    if result["status"] != "pass":
        raise ValueError(f"Evidence did not pass: {path}")
    return result


def save(path: Path, value: dict) -> None:
    body = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text() != body:
            raise FileExistsError(f"Refusing to overwrite changed qualification artifact: {path}")
    else:
        path.write_text(body)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    pins = json.loads(PINS.read_text())
    ztree = json.loads(ZTREE.read_text())
    pmanifest = json.loads(PMANIFEST.read_text())
    commit_z = "62eee3c12adbea3bfa57ef312658eeda7adf6153"
    commit_p = "2ef1c1b1fca419354920c5487293bc605294904e"
    if ztree["sha"] != commit_z or pmanifest["commit"] != commit_p or commit_z not in PINS.read_text():
        raise ValueError("Pinned upstream identities changed")
    zentries = {row["path"]: row for row in ztree["tree"]}
    pentries = {row["path"]: row for row in pmanifest["tree_entries"]}
    for candidate, spec in DESIGNS.items():
        for path in spec["sources"][:-1]:
            if candidate == "zprize":
                entry = zentries[path.relative_to(ZROOT).as_posix()]
                if git_blob(path) != entry["sha"] or "SPDX-License-Identifier: Apache-2.0 OR MIT" not in path.read_text()[:250]:
                    raise ValueError(f"ZPrize source or license mismatch: {path}")
            else:
                entry = pentries[path.relative_to(PROOT).as_posix()]
                if sha(path) != entry["sha256"] or "Solderpad Hardware" not in path.read_text()[:250]:
                    raise ValueError(f"PULP source or license mismatch: {path}")
    source_path = RUN / "source-pilot-v1/result.json"
    mapped_path = RUN / "mapped-pilot-v1/result.json"
    benchmark_path = RUN / "benchmark-v1/result.json"
    load_pass(source_path)
    load_pass(mapped_path)
    benchmark = load_pass(benchmark_path)
    expected = (64, 1, 1, 256, 1, 2, 256, 256, 256, 256, 512)
    if tuple(benchmark["source"]["measurement_tuple"]) != expected or \
            tuple(benchmark["mapped"]["measurement_tuple"]) != expected:
        raise ValueError("Source and mapped steady benchmarks differ")
    candidates = {}
    timing_digest = None
    for name, spec in DESIGNS.items():
        base = RUN / "candidates" / name
        synth_path = base / "synthesis/result.json"
        timing_path = base / "timing/result.json"
        graph_path = base / "elaboration/hierarchy.json"
        mapping_path = base / "source-to-map-v1/result.json"
        spec_path = base / "source-to-spec-v2/result.json"
        synth = json.loads(synth_path.read_text())
        timing = json.loads(timing_path.read_text())
        mapping = load_pass(mapping_path)
        spec_result = load_pass(spec_path)
        if "Induction step proven" not in (spec_path.parent / "yosys.log").read_text():
            raise ValueError(f"Unbounded queue-property induction absent: {name}")
        if synth["status"] != "complete" or timing["measurement_status"] != "measured":
            raise ValueError(f"Hardware evidence incomplete: {name}")
        mapped = base / "synthesis/mapped.v"
        if mapping["mapped_netlist"]["sha256"] != sha(mapped):
            raise ValueError(f"Source-to-map proof targets another netlist: {name}")
        if not graph_path.is_file():
            raise ValueError(f"Hierarchical graph missing: {name}")
        if timing_digest is None:
            timing_digest = timing["constraints_digest"]
        elif timing_digest != timing["constraints_digest"]:
            raise ValueError("Nangate45 timing policies differ")
        timing_data = timing["verification"]["timing_data"]
        for key in ("max_capacitance_violation_count", "max_fanout_violation_count", "max_slew_violation_count"):
            if timing_data[key] != 0:
                raise ValueError(f"Electrical violation on {name}: {key}")
        metrics = timing["metrics"]
        if metrics["verified_setup_slack_ns"] < 0 or metrics["verified_hold_slack_ns"] < 0:
            raise ValueError(f"Timing slack failure: {name}")
        license_spdx = "Apache-2.0 OR MIT" if name == "zprize" else "SHL-0.51"
        family = "zprize_fpga_ntt" if name == "zprize" else "pulp_common_cells_in_cva6"
        repository = "https://github.com/supranational/zprize-fpga-ntt" if name == "zprize" else "https://github.com/openhwfoundation/cva6"
        commit = commit_z if name == "zprize" else commit_p
        source_manifest = {
            "schema_version": "monolith-candidate-source-manifest-v1",
            "candidate": name, "top": spec["top"], "source_family": family,
            "source_commit": commit, "repository": repository, "license_spdx": license_spdx,
            "configuration": {"defines": ["SYNTHESIS=1"],
                              "parameters": {"DATA_WIDTH": 32, "DEPTH": 1, "RESET": True,
                                             "SYNC_RESET": False, "FALL_THROUGH": False}},
            "upstream_tree_manifest": ref(ZTREE if name == "zprize" else PMANIFEST),
            "files": [ref(p) for p in spec["sources"]],
        }
        manifest_path = OUT / f"source-manifest-{name}.json"
        save(manifest_path, source_manifest)
        area = synth["metrics"]["cell_area_library_units"]
        period = metrics["operating_period_ns"]
        ii = 1 if name == "zprize" else 2
        if not all(math.isfinite(x) and x > 0 for x in (area, period, metrics["estimated_min_period_ns"])):
            raise ValueError(f"Invalid hardware metrics: {name}")
        candidates[name] = {
            "candidate_id": f"{family}__fifo_32x1",
            "architecture_name": f"{name} depth-one ready/valid FIFO",
            "source_family": family, "source_commit": commit,
            "repository": repository, "license_spdx": license_spdx,
            "source_manifest": ref(manifest_path),
            "rtl_source_hashes": [ref(p) for p in spec["sources"]],
            "graph_reference": {"kind": "yosys_hierarchical_graph", **ref(graph_path)},
            "architecture_fingerprint": sha(graph_path),
            "source_to_spec": ref(spec_path), "source_to_mapped": ref(mapping_path),
            "synthesis": ref(synth_path), "timing_receipt": ref(timing_path),
            "mapped_netlist": ref(mapped),
            "area_library_units": area,
            "minimum_period_ns": metrics["estimated_min_period_ns"],
            "operating_period_ns": period,
            "isolated_latency_cycles": 1,
            "isolated_latency_ns": period,
            "steady_ii_cycles": ii,
            "steady_items_per_second": 1e9 / (ii * period),
            "setup_slack_ns": metrics["verified_setup_slack_ns"],
            "hold_slack_ns": metrics["verified_hold_slack_ns"],
            "electrical_violations": {k: timing_data[k] for k in (
                "max_capacitance_violation_count", "max_fanout_violation_count", "max_slew_violation_count")},
        }
    z, p = candidates["zprize"], candidates["pulp"]
    if not (z["area_library_units"] < p["area_library_units"] and
            p["minimum_period_ns"] < z["minimum_period_ns"] and
            z["steady_items_per_second"] > p["steady_items_per_second"]):
        raise ValueError("Expected measured tradeoff relation changed")
    contract = {
        "operation": "single-clock ordered 32-bit FIFO with one-entry storage capacity",
        "interface": "valid/ready push and pop; accepted words emerge in order; output data meaningful only when valid",
        "backpressure": "candidate may deassert input ready; no fixed ready cycle or simultaneous full-pop replacement guarantee",
        "reset": "asynchronous active-low reset flushes occupancy and storage",
        "latency_measurement": "64 isolated empty-queue pushes, head visible after one edge",
        "throughput_measurement": "256-item continuously offered and consumed stream; mean accepted-input interval is 1 cycle for ZPrize and 2 for PULP",
        "parameterization": "DATA_WIDTH=32, DEPTH=1, non-fall-through; ZPrize RESET=1 and SYNC_RESET=0; PULP flush and test mode disabled",
    }
    receipt = {
        "protocol": "monolith-cross-family-authentic-depth-one-fifo-comparison-v1",
        "status": "qualified_compositional_induction_and_finite_mapping",
        "functional_contract": {"contract_id": "ready-valid-fifo-32x1-ordered-v1",
                                "definition": contract, "sha256": canonical_sha(contract)},
        "provenance_tier": "A_authentic_open_source_same_spec_architecture_pair",
        "library": ref(LIBERTY), "timing_policy_sha256": timing_digest,
        "source_pins": {"zprize": ref(PINS), "zprize_tree": ref(ZTREE), "pulp_tree": ref(PMANIFEST)},
        "evidence": {"source_stream": ref(source_path), "mapped_stream": ref(mapped_path),
                     "throughput_benchmark": ref(benchmark_path),
                     "source_spec_proofs": {name: candidates[name]["source_to_spec"] for name in candidates}},
        "candidates": candidates,
        "pareto_front": [z["candidate_id"], p["candidate_id"]],
        "relative_tradeoffs": {
            "zprize_area_reduction_fraction_vs_pulp": 1 - z["area_library_units"] / p["area_library_units"],
            "pulp_operating_period_reduction_fraction_vs_zprize": 1 - p["operating_period_ns"] / z["operating_period_ns"],
            "zprize_steady_throughput_ratio_vs_pulp": z["steady_items_per_second"] / p["steady_items_per_second"],
        },
        "claim_limits": "Both source RTL implementations have unbounded two-step induction against the same abstract one-entry ordered queue safety model under the synchronous-clock normalization. Source-to-mapped checks are three-cycle bounded after explicit reset; original mapped netlists pass 256-item finite stream and benchmark runs. Pre-layout Nangate45 cell area/timing only; no power, parasitics or routed PPA. Ready schedules legitimately differ; no cycle-by-cycle pair equivalence claim.",
        "reproduction_commands": [
            "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/zprize-pulp-fifo-d1-v1/run_source_pilot.py",
            "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/zprize-pulp-fifo-d1-v1/run_hardware.py zprize synthesis",
            "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/zprize-pulp-fifo-d1-v1/run_hardware.py pulp synthesis",
            "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/zprize-pulp-fifo-d1-v1/run_hardware.py zprize timing",
            "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/zprize-pulp-fifo-d1-v1/run_hardware.py pulp timing",
            "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/zprize-pulp-fifo-d1-v1/run_mapping_proof.py zprize",
            "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/zprize-pulp-fifo-d1-v1/run_mapping_proof.py pulp",
            "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/zprize-pulp-fifo-d1-v1/run_spec_formal_v2.py zprize",
            "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/zprize-pulp-fifo-d1-v1/run_spec_formal_v2.py pulp",
            "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/zprize-pulp-fifo-d1-v1/run_mapped_pilot.py",
            "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/zprize-pulp-fifo-d1-v1/run_benchmark.py",
            "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/zprize-pulp-fifo-d1-v1/build_qualification.py",
        ],
    }
    save(OUT / "result.json", receipt)
    print(json.dumps({"status": receipt["status"], "pareto_front": receipt["pareto_front"],
                      "relative_tradeoffs": receipt["relative_tradeoffs"]}, sort_keys=True))


if __name__ == "__main__":
    main()
