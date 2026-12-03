#!/usr/bin/env python3
"""Qualify unchanged OpenTitan PPC/tree arbiters as one same-spec PPA pair."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[4]
RUN = Path(__file__).resolve().parent
UPSTREAM = ROOT / (
    "runs/monolith-architecture-intelligence-v1/source-expansion/"
    "opentitan-secworks-aes-sbox-pair-v1/upstream-opentitan"
)
RTL = UPSTREAM / "hw/ip/prim/rtl"
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
COMMIT = "acab18c95641d226623d19aae7102238fdc04d9f"
CLOSURE = (
    "prim_util_pkg.sv", "prim_leading_one_ppc.sv", "prim_arbiter_ppc.sv",
    "prim_arbiter_tree.sv", "prim_assert.sv", "prim_assert_dummy_macros.svh",
    "prim_assert_sec_cm.svh", "prim_flop_macros.sv",
)
CANDIDATES = {"ppc": "prim_arbiter_ppc", "tree": "prim_arbiter_tree"}

sys.path.insert(0, str(ROOT))
from monolith.rtl_graph import extract_yosys_graph  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ref(path: Path) -> dict:
    resolved = path.resolve()
    return {"path": resolved.relative_to(ROOT).as_posix(), "sha256": sha(resolved)}


def save_once(path: Path, payload: dict) -> None:
    data = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text() != data:
            raise FileExistsError(f"Existing receipt differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data)


def source_pins() -> dict:
    actual = subprocess.check_output(
        ["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True
    ).strip()
    if actual != COMMIT:
        raise ValueError(f"Wrong OpenTitan revision: {actual}")
    if not (UPSTREAM / "LICENSE").read_text().lstrip().startswith("Apache License"):
        raise ValueError("Pinned license file no longer starts with Apache License")
    return {
        "schema_version": "monolith-opentitan-arbiter-source-pins-v1",
        "repository": "https://github.com/lowRISC/opentitan",
        "commit": COMMIT,
        "license_spdx": "Apache-2.0",
        "license": ref(UPSTREAM / "LICENSE"),
        "original_source_closure": [ref(RTL / name) for name in CLOSURE],
        "parameters": {"N": 8, "DW": 32, "EnDataPort": 1},
        "assertion_handling": (
            "Unedited source files are parsed with SYNTHESIS defined, selecting "
            "OpenTitan's original dummy-assertion macros. Independent research "
            "miter assertions are enabled in SBY."
        ),
        "library": ref(LIBERTY),
    }


def graphs() -> None:
    pins = source_pins()
    save_once(RUN / "source-pins-v1.json", pins)
    for name, top in CANDIDATES.items():
        base = RUN / "candidates" / name
        elaboration = json.loads((base / "elaboration/result.json").read_text())
        if elaboration["status"] != "complete":
            raise ValueError(f"Hierarchical elaboration incomplete: {name}")
        graph_path = base / "graph.json"
        provenance = {
            "family": "opentitan_prim_arbiter",
            "design_id": f"{top}__N8_DW32_EnDataPort1",
            "source_id": f"opentitan@{COMMIT}",
            "authentic_source": True,
            "augmentation": False,
            "license_spdx": "Apache-2.0",
            "source_manifest": ref(RUN / "source-pins-v1.json"),
            "source_files": [
                ref(RTL / file)
                for file in ("prim_arbiter_ppc.sv", "prim_leading_one_ppc.sv")
                if name == "ppc"
            ] if name == "ppc" else [ref(RTL / "prim_arbiter_tree.sv")],
            "elaboration": ref(base / "elaboration/result.json"),
        }
        graph = extract_yosys_graph(
            base / "elaboration/hierarchy.json", provenance, top=top
        )
        save_once(graph_path, graph)
        print(json.dumps({"candidate": name, "graph": ref(graph_path),
                          "counts": graph["counts"]}, sort_keys=True))


def proof(path: Path, expected: str) -> dict:
    status = path / "status"
    if status.read_text().split()[0] != expected:
        raise ValueError(f"Proof status is not {expected}: {status}")
    log = path / "logfile.txt"
    if f"DONE ({expected}" not in log.read_text():
        raise ValueError(f"Proof log contradicts status: {log}")
    return {"status": expected.lower(), "status_file": ref(status), "log": ref(log)}


def qualification() -> dict:
    pins = source_pins()
    if json.loads((RUN / "source-pins-v1.json").read_text()) != pins:
        raise ValueError("Pinned source manifest differs from current source")
    pair_proof = proof(RUN / "proof-v3", "PASS")
    protocol_proof = proof(RUN / "protocol-proof-v1", "PASS")
    protocol_cover = proof(RUN / "protocol-cover-v1", "PASS")
    mutant = proof(RUN / "mutation-control-v1", "FAIL")
    mutant_log = (RUN / "mutation-control-v1/logfile.txt").read_text()
    if "Assert failed" not in mutant_log or "arbiter_pair_mutant.sv" not in mutant_log:
        raise ValueError("Mutant failure was not the intended data-output assertion")
    candidates = {}
    constraints = None
    for name, top in CANDIDATES.items():
        base = RUN / "candidates" / name
        map_proof = proof(base / "source-map-miter-proof-v1", "PASS")
        synthesis = json.loads((base / "synthesis/result.json").read_text())
        timing = json.loads((base / "strict-timing-v1/result.json").read_text())
        graph = json.loads((base / "graph.json").read_text())
        if synthesis["status"] != "complete" or timing["measurement_status"] != "measured":
            raise ValueError(f"Unqualified synthesis/timing: {name}")
        if graph["authentic_source"] is not True or graph["top_modules"] != [top]:
            raise ValueError(f"Not an authentic top graph: {name}")
        if synthesis["unmapped_cell_types"] or synthesis["metrics"]["latch_cell_count"]:
            raise ValueError(f"Unmapped cell or latch: {name}")
        if synthesis["metrics"]["flip_flop_cell_count"] != 8:
            raise ValueError(f"Wrong register count: {name}")
        for phase in ("reference", "verification"):
            data = timing[phase]["timing_data"]
            if data["status"] != "characterized" or any(
                data[key] != 0 for key in
                ("max_slew_violation_count", "max_capacitance_violation_count",
                 "max_fanout_violation_count")
            ) or data["worst_setup_slack_ns"] < 0 or data["worst_hold_slack_ns"] < 0:
                raise ValueError(f"Timing or electrical failure: {name}/{phase}")
        if constraints is None:
            constraints = timing["constraints"]
        elif timing["constraints"] != constraints:
            raise ValueError("Candidate timing constraints differ")
        area = synthesis["metrics"]["cell_area_library_units"]
        period = timing["metrics"]["operating_period_ns"]
        if not (area > 0 and period > 0):
            raise ValueError(f"Invalid measured area or period: {name}")
        candidates[name] = {
            "top": top,
            "original_module": ref(RTL / f"{top}.sv"),
            "graph": ref(base / "graph.json"),
            "hierarchical_netlist": ref(base / "elaboration/hierarchy.json"),
            "mapped_netlist": ref(base / "synthesis/mapped.v"),
            "source_to_final_map": map_proof,
            "synthesis": ref(base / "synthesis/result.json"),
            "timing": ref(base / "strict-timing-v1/result.json"),
            "area_library_units": area,
            "cell_count": synthesis["metrics"]["cell_count"],
            "flip_flop_count": synthesis["metrics"]["flip_flop_cell_count"],
            "estimated_min_period_ns": timing["metrics"]["estimated_min_period_ns"],
            "operating_period_ns": period,
            "verified_setup_slack_ns": timing["metrics"]["verified_setup_slack_ns"],
            "verified_hold_slack_ns": timing["metrics"]["verified_hold_slack_ns"],
            "max_slew_violations": 0,
            "max_capacitance_violations": 0,
            "max_fanout_violations": 0,
            "synthesis_runtime_seconds": synthesis["elapsed_seconds"],
            "timing_runtime_seconds": timing["elapsed_seconds"],
        }
    ppc, tree = candidates["ppc"], candidates["tree"]
    if not (tree["area_library_units"] < ppc["area_library_units"]
            and tree["operating_period_ns"] < ppc["operating_period_ns"]):
        raise ValueError("Expected tree PPA comparison changed")
    result = {
        "schema_version": "monolith-opentitan-arbiter-pair-qualification-v1",
        "status": "qualified_original_same_spec_pair",
        "source_pins": ref(RUN / "source-pins-v1.json"),
        "liberty": ref(LIBERTY),
        "pair_equivalence": pair_proof,
        "independent_protocol_proof": protocol_proof,
        "protocol_reachability": protocol_cover,
        "intentional_mutant_control": mutant,
        "candidates": candidates,
        "timing_constraints": constraints,
        "area_reduction_tree_vs_ppc_fraction": (
            ppc["area_library_units"] - tree["area_library_units"]
        ) / ppc["area_library_units"],
        "period_reduction_tree_vs_ppc_fraction": (
            ppc["operating_period_ns"] - tree["operating_period_ns"]
        ) / ppc["operating_period_ns"],
        "scope": (
            "Unmodified OpenTitan N=8 DW=32 data-enabled arbiter sources at a pinned "
            "revision. PDR proves source-to-source protocol equivalence and an "
            "independent round-robin request/grant contract after reset under "
            "request stability during stalls. Each final Nangate45 map separately "
            "passes whole-output unbounded source-to-map PDR. OpenSTA checks "
            "setup, hold, max slew, max capacitance and max fanout under identical "
            "single-clock constraints. No power, routed PPA, or learned search "
            "advantage is inferred."
        ),
        "latency_cycles": None,
        "throughput_operations_per_second": None,
        "training_eligible": False,
        "training_exclusion_reason": (
            "One source-family pair cannot support leakage-free held-out "
            "generalization; arbiter same-cycle handshake latency does not fit "
            "the existing positive-cycle transaction dataset schema."
        ),
    }
    save_once(RUN / "qualification-v1/result.json", result)
    return result


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("graphs", "qualification"))
    stage = parser.parse_args().stage
    if stage == "graphs":
        graphs()
    else:
        result = qualification()
        print(json.dumps({
            "status": result["status"],
            "areas": {key: value["area_library_units"]
                      for key, value in result["candidates"].items()},
            "periods_ns": {key: value["operating_period_ns"]
                           for key, value in result["candidates"].items()},
            "training_eligible": result["training_eligible"],
        }, sort_keys=True))


if __name__ == "__main__":
    main()
