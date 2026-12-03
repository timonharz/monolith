#!/usr/bin/env python3
"""Qualify the unedited Anthony MAC's observed stream interface against Bgordeev."""

from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path

from run_source_pilot import DESIGNS, ROOT, RUN, ref, save, sha


BASE = RUN / "original-source-closure-v1"
OUT = RUN / "qualification-original-source-v1"
TIER = "A_authentic_open_source_same_spec_architecture_pair"


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def checked(path: Path, field: str, expected: str) -> dict:
    value = load(path)
    if value[field] != expected:
        raise ValueError(f"Qualification prerequisite failed: {path} {field}={value[field]}")
    return value


def verify_reference(reference: dict) -> Path:
    path = (ROOT / reference["path"]).resolve()
    path.relative_to(ROOT)
    if sha(path) != reference["sha256"]:
        raise ValueError(f"Changed artifact {path}")
    return path


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite qualification: {OUT}")
    prior = checked(RUN / "qualification-v1/result.json", "status",
                    "qualified_repaired_source_bounded_mapping_and_finite")
    pins = load(RUN / "source-manifest.json")
    original_rtl = DESIGNS["anthony"]["rtl"]
    wrapper = DESIGNS["anthony"]["wrapper"]
    if ref(original_rtl) != pins["families"]["anthony"]["original_rtl"]:
        raise ValueError("Pinned original Anthony source changed")
    if ".accum_valid_o()," not in wrapper.read_text() or "assign resp_valid_o = a_valid && b_valid;" not in wrapper.read_text():
        raise ValueError("Observed stream interface changed")
    if "assign accum_valid_o" in original_rtl.read_text():
        raise ValueError("Upstream port was unexpectedly driven")
    source_sim_path = RUN / "source-sim-v2/result.json"
    map_sim_path = BASE / "mapped-sim-v1/result.json"
    source_sim = checked(source_sim_path, "status", "pass")
    mapped_sim = checked(map_sim_path, "status", "pass")
    if source_sim["metrics"] != mapped_sim["metrics"]:
        raise ValueError("Unedited source and final map yielded different stream metrics")
    metrics = mapped_sim["metrics"]
    if metrics["anthony_accepted"] != metrics["anthony_retired"]:
        raise ValueError("Anthony stream count mismatch")
    for name in ("anthony", "bgordeev"):
        if metrics[f"{name}_accepted"] != 128 or metrics[f"{name}_retired"] != 128:
            raise ValueError(f"Insufficient transaction coverage: {name}")
    if metrics["pre_reset_accepts"] <= 0 or metrics["reset_cycles"] != 4:
        raise ValueError("In-flight reset coverage missing")
    graph_run_path = BASE / "original-hierarchical-graph-v1/result.json"
    graph_run = checked(graph_run_path, "status", "complete")
    graph_path = BASE / "original-hierarchical-graph-v1/original-hierarchy.json"
    graph = load(graph_path)
    top = "anthony_mac8_stream"
    if top not in graph["modules"] or len(graph["modules"]) < 2 or \
       not any("mac$" in key for key in graph["modules"]):
        raise ValueError("Unedited hierarchical graph is missing the MAC submodule")
    observed = BASE / "observed-elaboration/observed-elaborated.v"
    observed_again = BASE / "original-hierarchical-graph-v1/observed-elaborated.v"
    if sha(observed) != sha(observed_again):
        raise ValueError("Graph and mapped proof use different observed cones")
    original_source_proof_path = RUN / "candidates/anthony/source-to-spec-v1/result.json"
    original_source_proof = checked(original_source_proof_path, "status", "pass")
    if "SUCCESS!" not in (RUN / "candidates/anthony/source-to-spec-v1/yosys.log").read_text():
        raise ValueError("Original-source symbolic specification proof did not finish")
    synth_path = BASE / "synthesis/result.json"
    synth = checked(synth_path, "status", "complete")
    if synth["metrics"]["latch_cell_count"] != 0:
        raise ValueError("Latch present in unedited-source map")
    original_timing_path = BASE / "timing-original/result.json"
    original_timing = checked(original_timing_path, "measurement_status", "design_rule_violations")
    if original_timing["reference"]["timing_data"]["max_capacitance_violation_count"] != 2:
        raise ValueError("Original electrical failure changed")
    repair_path = BASE / "electrical-repair-v1/repair.json"
    repair = load(repair_path)
    if repair["source_modified"] or repair["constraints_modified"] or len(repair["changes"]) != 2:
        raise ValueError("Original-source electrical repair is not limited to two cells")
    repaired_map_path = BASE / "electrical-repair-v1/mapped-electrically-repaired.v"
    for key in ("original_rtl", "original_map", "repaired_map", "original_timing", "reported_log"):
        verify_reference(repair[key])
    repair_proof_path = BASE / "mapped-repair-equivalence-v1/result.json"
    map_proof_path = BASE / "source-to-final-map-v1/result.json"
    repair_proof = checked(repair_proof_path, "status", "pass")
    map_proof = checked(map_proof_path, "status", "pass")
    if repair_proof["sequence_depth"] != 4 or map_proof["sequence_depth"] < metrics["anthony_latency"] + 1:
        raise ValueError("Original-source mapped proof does not cover the response")
    if map_proof["original_sha256"] != sha(observed) or map_proof["repaired_sha256"] != sha(repaired_map_path):
        raise ValueError("Source-to-map proof did not use the qualified files")
    timing_path = BASE / "timing-repaired-v1/result.json"
    timing = checked(timing_path, "measurement_status", "measured")
    if timing["constraints_digest"] != prior["timing_policy_sha256"]:
        raise ValueError("Original-source map used a different timing policy")
    for stage in ("reference", "verification"):
        data = timing[stage]["timing_data"]
        if any(data[key] != 0 for key in ("max_capacitance_violation_count",
                                         "max_fanout_violation_count", "max_slew_violation_count")):
            raise ValueError(f"Remaining electrical violation: {stage}")
    if timing["metrics"]["verified_setup_slack_ns"] < 0 or timing["metrics"]["verified_hold_slack_ns"] < 0:
        raise ValueError("Nonpositive final timing slack")
    area = synth["metrics"]["cell_area_library_units"] + sum(x["area_delta_library_units"] for x in repair["changes"])
    if not math.isclose(area, load(BASE / "electrical-repair-v1/result.json")["area_library_units_after_repair"],
                        rel_tol=0, abs_tol=1e-10):
        raise ValueError("Repaired map area accounting mismatch")
    manifest_path = OUT / "source-manifest-anthony-original.json"
    manifest = {"schema_version": "monolith-mac8-original-source-manifest-v1",
                "candidate": "anthony", "top": top, "source_family": "anthony_systolic_array",
                "repository": pins["families"]["anthony"]["repository"],
                "source_commit": pins["families"]["anthony"]["commit"], "license_spdx": "MIT",
                "configuration": {"parameters": {"width_p": 8}, "defines": []},
                "files": [ref(original_rtl), ref(wrapper)], "synthesis_source_repair": None,
                "observed_unconnected_output": "accum_valid_o",
                "pinned_upstream_manifest": ref(DESIGNS["anthony"]["base"] / "audit-manifest.json")}
    OUT.mkdir()
    save(manifest_path, manifest)
    candidate = deepcopy(prior["candidates"]["anthony"])
    candidate.update({
        "architecture_fingerprint": sha(graph_path), "graph_reference": ref(graph_path),
        "source_manifest": ref(manifest_path), "rtl_source_hashes": manifest["files"],
        "elaboration": ref(graph_run_path), "synthesis": ref(synth_path),
        "original_timing": ref(original_timing_path), "repair": ref(repair_path),
        "mapped_repair_equivalence": ref(repair_proof_path),
        "source_to_spec": ref(original_source_proof_path), "source_to_mapped": ref(map_proof_path),
        "timing_receipt": ref(timing_path), "mapped_netlist": ref(repaired_map_path),
        "original_area_library_units": synth["metrics"]["cell_area_library_units"],
        "electrical_repair_area_delta_library_units": area - synth["metrics"]["cell_area_library_units"],
        "area_library_units": area,
        "minimum_period_ns": timing["metrics"]["estimated_min_period_ns"],
        "operating_period_ns": timing["metrics"]["operating_period_ns"],
        "latency_cycles": metrics["anthony_latency"],
        "latency_ns": metrics["anthony_latency"] * timing["metrics"]["operating_period_ns"],
        "steady_ii_cycles": metrics["anthony_ii"],
        "steady_items_per_second": 1e9 / (metrics["anthony_ii"] * timing["metrics"]["operating_period_ns"]),
        "setup_slack_ns": timing["metrics"]["verified_setup_slack_ns"],
        "hold_slack_ns": timing["metrics"]["verified_hold_slack_ns"],
        "electrical_violations": {k: timing["reference"]["timing_data"][k] for k in
            ("max_capacitance_violation_count", "max_fanout_violation_count", "max_slew_violation_count")},
        "evaluation_runtime_seconds": sum(float(item.get("elapsed_seconds", 0)) for item in
            (graph_run, original_source_proof, synth, original_timing, repair_proof, map_proof, timing, mapped_sim)),
        "observed_cone_note": "Original unedited MAC RTL has undriven accum_valid_o. The pinned wrapper leaves that port unconnected and derives response validity from driven a_valid_o and b_valid_o. Strict check -assert passes after flattening and removing the unobserved port; whole-module strict check does not pass."})
    candidate.pop("source_output_repair", None)
    bg = deepcopy(prior["candidates"]["bgordeev"])
    for field in ("source_manifest", "graph_reference", "elaboration", "synthesis", "source_to_spec",
                  "source_to_mapped", "repair", "mapped_repair_equivalence", "timing_receipt", "mapped_netlist"):
        verify_reference(bg[field])
    if load(verify_reference(bg["source_to_spec"]))["status"] != "pass" or \
       load(verify_reference(bg["source_to_mapped"]))["status"] != "pass":
        raise ValueError("Bgordeev qualification no longer passes")
    if load(verify_reference(bg["timing_receipt"]))["constraints_digest"] != timing["constraints_digest"]:
        raise ValueError("Bgordeev and Anthony timing constraints differ")
    candidates = {"anthony": candidate, "bgordeev": bg}
    result = {"schema_version": "monolith-authentic-mac8-original-source-comparison-v1",
              "status": "qualified_original_source_observed_cone_bounded_mapping_and_finite",
              "provenance_tier": TIER, "pair_id": prior["pair_id"],
              "supersedes_for_dataset": ref(RUN / "qualification-v1/result.json"),
              "functional_contract": prior["functional_contract"],
              "source_pins": ref(RUN / "source-manifest.json"),
              "library": prior["library"], "timing_policy_sha256": timing["constraints_digest"],
              "evidence": {"source_oracle": ref(source_sim_path), "mapped_oracle": ref(map_sim_path),
                           "original_hierarchical_graph": ref(graph_path),
                           "observed_source_elaboration": ref(graph_run_path),
                           "original_anthony_test_failure": prior["evidence"]["original_anthony_test_failure"]},
              "candidates": candidates,
              "pareto_front": [candidate["candidate_id"], bg["candidate_id"]],
              "relative_tradeoffs": {
                  "bgordeev_area_reduction_fraction_vs_anthony": 1 - bg["area_library_units"] / area,
                  "anthony_min_period_reduction_fraction_vs_bgordeev": 1 - candidate["minimum_period_ns"] / bg["minimum_period_ns"],
                  "bgordeev_latency_speedup_over_anthony": candidate["latency_ns"] / bg["latency_ns"],
                  "bgordeev_throughput_ratio_over_anthony": bg["steady_items_per_second"] / candidate["steady_items_per_second"]},
              "claim_limits": "Unedited original RTL only for the wrapper's observed stream interface. Anthony's undriven accum_valid_o is unconnected and excluded from the contract; whole-module strict check fails. The flattened observed top passes strict check. Each source passes 16-cycle symbolic source-to-spec BMC, response-reaching initialized source-to-final-map SAT (8/4 cycles), and 128 finite source/final-map oracle transactions after in-flight reset. No unbounded proof, routed PPA, or power. Original Anthony testbench cannot compile because it refers to missing flush_i.",
              "reproduction_commands": [
                  "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/anthony-bgordeev-mac8-pair-v1/run_original_source_closure_v1.py original-hierarchical-graph",
                  "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/anthony-bgordeev-mac8-pair-v1/run_original_source_closure_v1.py synthesis",
                  "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/anthony-bgordeev-mac8-pair-v1/run_original_source_closure_v1.py timing",
                  "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/anthony-bgordeev-mac8-pair-v1/run_original_source_electrical_v1.py",
                  "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/anthony-bgordeev-mac8-pair-v1/run_original_source_mapped_sim_v1.py",
                  "./.venv/bin/python runs/monolith-architecture-intelligence-v1/source-expansion/anthony-bgordeev-mac8-pair-v1/build_original_source_qualification_v1.py"]}
    save(OUT / "result.json", result)
    print(json.dumps({"status": result["status"], "area": area,
                      "minimum_period_ns": candidate["minimum_period_ns"],
                      "latency_cycles": candidate["latency_cycles"],
                      "steady_ii_cycles": candidate["steady_ii_cycles"]}, sort_keys=True))


if __name__ == "__main__":
    main()
