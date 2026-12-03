#!/usr/bin/env python3
"""Freeze a hash-gated same-spec comparison of two authentic PULP FIFOs."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
RUN = Path(__file__).resolve().parent
TREE = ROOT / "runs/monolith-architecture-intelligence-v1/source-expansion/upstream/cva6-v5.3.0"
CV_MANIFEST = ROOT / "runs/monolith-architecture-intelligence-v1/source-expansion/cva6-v5.3.0-source-manifest.json"
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
OUT = RUN / "qualification-v1"
SOURCES = {
    "generic": TREE / "vendor/pulp-platform/common_cells/src/deprecated/generic_fifo.sv",
    "v3": TREE / "vendor/pulp-platform/common_cells/src/fifo_v3.sv",
}
WRAPPERS = {"generic": RUN / "generic_wrapper.sv", "v3": RUN / "v3_wrapper.sv"}
TOPS = {"generic": "pulp_generic_fifo_32x8", "v3": "pulp_fifo_v3_32x8"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ref(path: Path) -> dict:
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)}


def canonical_sha(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def load_pass(path: Path) -> dict:
    data = json.loads(path.read_text())
    if data["status"] != "pass":
        raise ValueError(f"Evidence did not pass: {path}")
    return data


def write_once(path: Path, data: dict) -> None:
    body = json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text() != body:
            raise FileExistsError(f"Refusing to overwrite changed qualification artifact: {path}")
    else:
        path.write_text(body)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    manifest = json.loads(CV_MANIFEST.read_text())
    if manifest["commit"] != "2ef1c1b1fca419354920c5487293bc605294904e":
        raise ValueError("Pinned CVA6 commit changed")
    tree = {row["path"]: row for row in manifest["tree_entries"]}
    for candidate, source in SOURCES.items():
        upstream = tree[source.relative_to(TREE).as_posix()]
        if upstream["sha256"] != sha(source) or "Solderpad Hardware" not in source.read_text()[:250]:
            raise ValueError(f"Source or per-file SHL license changed: {candidate}")
    source_sim_path = RUN / "source-sim-v1/result.json"
    mapped_sim_path = RUN / "mapped-sim-v1/result.json"
    steady_path = RUN / "steady-benchmark-v1/result.json"
    pair_formal_path = RUN / "formal-pair-v3/result.json"
    load_pass(source_sim_path)
    load_pass(mapped_sim_path)
    steady = load_pass(steady_path)
    load_pass(pair_formal_path)
    if "Import constraint from assume cell" not in (pair_formal_path.parent / "yosys.log").read_text():
        raise ValueError("FIFO legal-input assumptions were not imported into SAT")
    if steady["source"]["measurements"] != steady["mapped"]["measurements"] or \
            steady["source"]["measurements"] != {"isolated_count": 64, "mean_isolated_latency_cycles": 1,
                                                  "steady_transfers": 128, "steady_ii_cycles": 1}:
        raise ValueError("Source and mapped FIFO performance workloads disagree")
    candidates = {}
    timing_digest = None
    for name in SOURCES:
        base = RUN / "candidates" / name
        synth_path = base / "synthesis/result.json"
        timing_path = base / "timing-original/result.json"
        graph_path = base / "elaboration/hierarchy.json"
        mapping_path = base / "source-to-map-v3/result.json"
        synth = json.loads(synth_path.read_text())
        timing = json.loads(timing_path.read_text())
        mapping = load_pass(mapping_path)
        if synth["status"] != "complete" or timing["measurement_status"] != "measured":
            raise ValueError(f"Mapping or legal timing missing: {name}")
        if mapping["mapped_netlist_sha256"] != sha(base / "synthesis/mapped.v"):
            raise ValueError(f"Mapping proof does not identify final measured netlist: {name}")
        if not graph_path.is_file():
            raise ValueError(f"Hierarchical graph missing: {name}")
        if timing_digest is None:
            timing_digest = timing["constraints_digest"]
        elif timing_digest != timing["constraints_digest"]:
            raise ValueError("Candidate timing policies differ")
        ref_timing = timing["reference"]["timing_data"]
        ver_timing = timing["verification"]["timing_data"]
        for data in (ref_timing, ver_timing):
            if any(data[key] != 0 for key in ("max_capacitance_violation_count",
                                               "max_fanout_violation_count", "max_slew_violation_count")):
                raise ValueError(f"Electrical timing failure: {name}")
        metrics = timing["metrics"]
        if metrics["verified_setup_slack_ns"] < 0 or metrics["verified_hold_slack_ns"] < 0:
            raise ValueError(f"Timing slack failure: {name}")
        source_manifest = {
            "schema_version": "monolith-candidate-source-manifest-v1",
            "candidate": name, "top": TOPS[name],
            "source_family": "pulp_common_cells_in_cva6",
            "source_commit": manifest["commit"], "repository": manifest["repository"],
            "license_spdx": "SHL-0.51",
            "configuration": {"defines": ["PULP_FPGA_EMUL=1", "SYNTHESIS=1"],
                              "parameters": {"DATA_WIDTH": 32, "DEPTH": 8, "FALL_THROUGH": False}},
            "upstream_tree_manifest": ref(CV_MANIFEST),
            "files": [ref(SOURCES[name]), ref(WRAPPERS[name])],
        }
        manifest_path = OUT / f"source-manifest-{name}.json"
        write_once(manifest_path, source_manifest)
        operating = metrics["operating_period_ns"]
        area = synth["metrics"]["cell_area_library_units"]
        if not all(math.isfinite(x) and x > 0 for x in (area, operating, metrics["estimated_min_period_ns"])):
            raise ValueError(f"Invalid hardware metrics: {name}")
        candidates[name] = {
            "candidate_id": f"pulp_common_cells__fifo_{name}_32x8",
            "architecture_name": f"PULP {name} FIFO 32x8",
            "source_manifest": ref(manifest_path),
            "rtl_source_hashes": [ref(SOURCES[name]), ref(WRAPPERS[name])],
            "graph_reference": {"kind": "yosys_hierarchical_graph", **ref(graph_path)},
            "architecture_fingerprint": sha(graph_path),
            "source_to_mapped": ref(mapping_path),
            "synthesis": ref(synth_path), "timing_receipt": ref(timing_path),
            "mapped_netlist": ref(base / "synthesis/mapped.v"),
            "area_library_units": area,
            "minimum_period_ns": metrics["estimated_min_period_ns"],
            "operating_period_ns": operating,
            "isolated_latency_cycles": 1,
            "isolated_latency_ns": operating,
            "steady_ii_cycles": 1,
            "steady_items_per_second": 1e9 / operating,
            "setup_slack_ns": metrics["verified_setup_slack_ns"],
            "hold_slack_ns": metrics["verified_hold_slack_ns"],
            "electrical_violations": {k: ver_timing[k] for k in (
                "max_capacitance_violation_count", "max_fanout_violation_count", "max_slew_violation_count")},
        }
    generic, v3 = candidates["generic"], candidates["v3"]
    if not (generic["area_library_units"] < v3["area_library_units"] and
            generic["minimum_period_ns"] < v3["minimum_period_ns"]):
        raise ValueError("Expected dominance relation changed")
    contract = {
        "operation": "single-clock ordered 32-bit FIFO of depth eight",
        "interface": "ready/valid push and pop; data_out meaningful only when valid",
        "input_domain": "push only if ready, pop only if valid; simultaneous push and pop legal",
        "reset": "asynchronous active-low reset clears occupancy and storage",
        "configuration": "non-fall-through; flush and test mode disabled; generic FIFO compiled in upstream PULP_FPGA_EMUL configuration",
        "latency_measurement": "mean of 64 isolated empty-queue pushes; valid head observed after one clock edge",
        "throughput_measurement": "128 consecutive accepted pushes and ordered pops at steady occupancy four, one item per clock edge",
    }
    receipt = {
        "protocol": "monolith-pulp-authentic-fifo-same-spec-comparison-v1",
        "status": "qualified_bounded_and_finite",
        "functional_contract": {"contract_id": "pulp-fifo-32x8-ready-valid-v1",
                                "definition": contract, "sha256": canonical_sha(contract)},
        "provenance_tier": "A_authentic_open_source_same_spec_architecture_pair",
        "source_family": "pulp_common_cells_in_cva6",
        "source_commit": manifest["commit"],
        "license_spdx": "SHL-0.51",
        "library": ref(LIBERTY), "timing_policy_sha256": timing_digest,
        "evidence": {"source_oracle": ref(source_sim_path), "mapped_oracle": ref(mapped_sim_path),
                     "steady_benchmark": ref(steady_path), "pair_formal": ref(pair_formal_path)},
        "candidates": candidates,
        "pareto_front": [generic["candidate_id"]],
        "relative_improvements": {
            "generic_area_reduction_fraction_vs_v3": 1 - generic["area_library_units"] / v3["area_library_units"],
            "generic_operating_period_reduction_fraction_vs_v3": 1 - generic["operating_period_ns"] / v3["operating_period_ns"],
            "generic_steady_throughput_gain_fraction_vs_v3": generic["steady_items_per_second"] / v3["steady_items_per_second"] - 1,
        },
        "claim_limits": "Original mapped Nangate45 cell area and pre-layout OpenSTA timing only; no physical parasitics or power. Pair relation is proven for legal inputs over ten symbolic cycles and checked on 2,064 mixed finite cycles plus the isolated/steady benchmark. Each source-to-map proof is three-cycle bounded with startup reset. No unbounded FIFO equivalence or routed PPA claim.",
        "reproduction_commands": [
            "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/pulp-fifo-pair-v1/run_source_sim.py",
            "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/pulp-fifo-pair-v1/run_synthesis.py generic",
            "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/pulp-fifo-pair-v1/run_synthesis.py v3",
            "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/pulp-fifo-pair-v1/run_timing.py generic",
            "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/pulp-fifo-pair-v1/run_timing.py v3",
            "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/pulp-fifo-pair-v1/run_mapping_proof_v3.py generic",
            "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/pulp-fifo-pair-v1/run_mapping_proof_v3.py v3",
            "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/pulp-fifo-pair-v1/run_formal_pair_v3.py",
            "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/pulp-fifo-pair-v1/run_mapped_sim.py",
            "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/pulp-fifo-pair-v1/run_steady_benchmark.py",
            "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/pulp-fifo-pair-v1/build_qualification.py",
        ],
    }
    write_once(OUT / "result.json", receipt)
    print(json.dumps({"status": receipt["status"], "pareto_front": receipt["pareto_front"],
                      "relative_improvements": receipt["relative_improvements"]}, sort_keys=True))


if __name__ == "__main__":
    main()
