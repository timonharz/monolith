"""Extend the authentic comparison cohort and recompute splits after the divider joins two components."""
import argparse
import copy
from pathlib import Path

from build_n4_verified_v18 import OBJECTIVES, ROOT, RUN, checked, counts, line, preference, read, ref, rows, save
from validate_verified_architecture_comparisons_v1 import canonical_sha, expected_front
from validate_verified_v20 import TIER, independent_components, require, roles

EXP = RUN / "source-expansion"
PARENT = RUN / "dataset/verified-architecture-comparisons-v20"
DEFAULT = RUN / "dataset/verified-architecture-comparisons-v21"
QUAL = EXP / "rv32-divider-qualification-v1/result.json"
REPLAY = RUN / "regression/rv32-divider-clean-replay-v2/comparison.json"
CONTRACT_FILE = EXP / "rv32-divider-equivalence/contract.md"
PREREG = RUN / "training/v20-ranking-protocol.md"
PAIR = "cva6__picorv32__rv32m_division_and_remainder"
ORDER = ("uart", "matrix", "processor_multiplier_crc")
FIELD = {"cva6": "CVA6 RV32 leading-zero-aligned serial divider", "picorv32": "PicoRV32 PCPI fixed-digit serial divider"}
DESIGN_ID = "rv32m-div-rem-held-request-v1"


def license_sources(q):
    p = checked(q["designs"]["cva6"]["source_files"][0]).parents[2]
    vend = p / "vendor/pulp-platform/common_cells"
    corr = EXP / "rv32-divider-equivalence/lzc-license-correction.json"
    raw = read(corr)
    require(raw["sha"] == "9b7c7dfdec57bf589ea67e2d7958c98a4d532996" and len(raw["files"]) == 1 and
            raw["files"][0]["filename"] == "src/lzc.sv" and "+// SPDX-License-Identifier: SHL-0.51" in raw["files"][0]["patch"],
            "Source license history changed")
    upstream = read(checked(read(checked(q["pins"]))["picorv32"]["manifest"]))["sources"]
    pc = next(s for s in upstream if s["source_id"] == "picorv32")
    return {"cva6": {"repository_license": ref(p / "LICENSE"), "vendor_license": ref(vend / "LICENSE"),
                "vendor_pin": ref(p / "vendor/pulp-platform_common_cells.lock.hjson"), "vendor_readme": ref(vend / "README.md"),
                "lzc_upstream_header_correction": ref(corr), "correction_url": raw["html_url"],
                "per_file": {"config_pkg.sv": "Apache-2.0 WITH SHL-2.0", "cv32a6_imac_sv32_config_pkg.sv": "Apache-2.0 WITH SHL-2.0",
                    "riscv_pkg.sv": "SHL-0.51", "ariane_pkg.sv": "SHL-0.51", "serdiv.sv": "SHL-0.51", "cf_math_pkg.sv": "SHL-0.51",
                    "build_config_pkg.sv": "repository license; file carries no separate notice",
                    "lzc.sv": "vendored file retains the old pre-release header; upstream later corrected this component to SHL-0.51"}},
            "picorv32": {"repository_license": ref(checked(pc["license_files"][0])), "per_file": {"picorv32.v": "ISC"}}}


def candidate(name, d, q, contract, license_info):
    m, service = d["timing_metrics"], d["service"]["all"]
    t = read(checked(d["timing"]))
    pins = read(checked(q["pins"]))[name]
    s = t["verification"]["timing_data"]
    return {"candidate_id": name + "__rv32m_div_rem", "architecture_name": FIELD[name], "source_family": name,
            "architecture_fingerprint": d["hierarchy"]["sha256"], "functional_contract_id": DESIGN_ID,
            "functional_contract_sha256": canonical_sha(contract), "source_commit": pins["commit"], "repository": pins["repository"],
            "license_spdx": "ISC" if name == "picorv32" else "SHL-0.51 AND (Apache-2.0 WITH SHL-2.0)",
            "license_provenance": license_info, "rtl_source_hashes": d["source_files"][:-1], "transparent_parameter_wrapper": d["adapter"],
            "source_manifest": q["pins"], "outcome_artifact": ref(QUAL), "graph_reference": {"kind": "yosys_hierarchical_graph", **d["hierarchy"]},
            "technology": {"name": "Nangate45 typical", "library_sha256": q["library"]["sha256"], "library_artifact": q["library"]},
            "provenance_tier": TIER, "pair_result_eligible": True, "mapped_netlist": d["netlist"], "source_elaboration": d["elaboration"],
            "synthesis_receipt": d["synthesis"], "area_receipt": d["area"], "timing": {"qualification_status": "qualified",
                "timing_receipt": d["timing"], "timing_policy": t["constraints"], "timing_policy_sha256": t["constraints_digest"],
                "reference_clock_period_ns": t["constraints"]["clock_period_ns"], "physical_parasitics": False,
                "electrical_violations": {k + "_violation_count": int(s[k + "_violation_count"]) for k in ("max_slew", "max_capacitance", "max_fanout")},
                "setup_slack_ns": m["verified_setup_slack_ns"], "hold_slack_ns": m["verified_hold_slack_ns"],
                "minimum_period_ns": m["estimated_min_period_ns"], "operating_period_ns": m["operating_period_ns"],
                "period_role": "independently rechecked steady-state operating period"},
            "verification": {"source_to_mapped": {"status": "pass", "receipt": ref(QUAL),
                "scope": "source and final netlist independently refine the same arithmetic and ordered transaction contract"},
                "functional_simulation": {"status": "passed", "receipt": d["simulations"]["mapped"]},
                "evidence_artifacts": [*d["source_cases"].values(), *d["mapped_cases"].values(), *d["simulations"].values(),
                     q["evidence"]["arithmetic"], q["evidence"]["protocol"], d["service"]["waveform"], ref(REPLAY)]},
            "performance": {"mapped_area_library_units_after_buffer_repair": d["area_metrics"]["area"],
                "minimum_period_ns": m["estimated_min_period_ns"], "operating_period_ns": m["operating_period_ns"],
                **{k: service[k] for k in ("mean_latency_cycles", "mean_latency_ns", "mean_initiation_interval_cycles",
                                         "mean_sustained_operations_per_second")}, "power_watts": None},
            "workload": {"vectors": q["vectors"], "requests": service["requests"], "latency_range_cycles": service["latency_range_cycles"],
                         "initiation_interval_range_cycles": service["interval_range_cycles"], "per_op": d["service"]["by_operation"]},
            "resources": d["area_metrics"], "evaluation_runtime_seconds": d["evaluation_runtime_seconds"]}


def divider_row():
    q, replay = read(QUAL), read(REPLAY)
    require(q["status"] == "qualified" and replay["status"] == "matched" and replay["primary"] == ref(QUAL)
            and all(replay["checks"].values()), "Missing clean qualification or replay")
    checked(replay["fresh"])
    contract = {"word": "RV32M DIV/DIVU/REM/REMU for every pair of 32-bit operands",
        "interface_and_arithmetic": ref(CONTRACT_FILE), "transaction": "held request, always consumed result, sampled active-low reset",
        "service_workload": q["vectors"], "counting": "edges inclusive of accepting edge; interval between earliest consecutive accepts"}
    licenses = license_sources(q)
    cs = [candidate(n, q["designs"][n], q, contract, licenses[n]) for n in FIELD]
    return {"schema_version": "monolith-verified-architecture-comparison-v1", "comparison_id": PAIR,
            "comparison_status": "qualified_same_spec_comparison", "provenance_tier": TIER, "source_family_identity": list(FIELD),
            "functional_task_group": "rv32m_integer_division_and_remainder", "family_split_group": "cva6__picorv32",
            "functional_contract": {"contract_id": DESIGN_ID, "definition": contract, "sha256": canonical_sha(contract)},
            "technology": cs[0]["technology"], "timing_comparison_policy": {"policy_sha256": canonical_sha(cs[0]["timing"]["timing_policy"]),
                "reference_clock_period_ns": 100.0, "candidate_operating_periods_are_derived_separately": True},
            "pair_formal_equivalence": {"status": "pass", "receipt": ref(QUAL), "method": q["method"],
                    "scope": "ordered RV32M result equality after sampled reset; operand-dependent response cycles permitted"},
            "scope": "original processor divider submodules under the documented common host interface",
            "candidates": cs, "objective_preferences": {k: preference(cs, v, "higher_is_better" if "operations_per_second" in v else "lower_is_better")
                                                       for k, v in OBJECTIVES.items()},
            "pareto_front_area_period_latency_throughput": expected_front(cs), "performance_is_not_scalarized": True, "label_eligible": True}


def assign(table):
    authentic = [r for r in table if r["provenance_tier"] == TIER]
    components = independent_components(authentic)
    old = read(PARENT / "summary.json")["source_family_task_connected_components"]
    indexed, groups = {}, {g: [] for g in ORDER}
    for members in components:
        ancestors = sorted(k for k, v in old.items() if set(v) & set(members))
        require(ancestors, "Unrecognized provenance group")
        key = ancestors[0]
        indexed[key] = members
        if any("zipcpu_wbuart32" in t for t in members):
            g = "uart"
        elif any("bgordeev" in t for t in members):
            g = "matrix"
        else:
            g = "processor_multiplier_crc"
        groups[g].extend(members)
        for row in authentic:
            if row["comparison_id"] in members:
                row.update(source_family_task_connected_component=key, study_group=g, data_split="deferred_family_holdout",
                           training_eligible=False, training_exclusion_reason="Four independent repository/task components; five required.")
                row.pop("training_scope", None)
    groups = {g: sorted(ids) for g, ids in groups.items()}
    folds = []
    for i, test in enumerate(ORDER):
        valid, train = ORDER[(i + 1) % 3], ORDER[(i + 2) % 3]
        folds.append(dict(test_group=test, validation_group=valid, train_groups=[train], test=groups[test],
                          validation=groups[valid], train=groups[train]))
    split = dict(protocol=ref(PREREG), scope="illustrative leakage checks only; optimizer gate closed", groups=groups,
                 folds=folds, primary_test_group="uart", training_ready=False)
    roles(authentic, split)
    return indexed, split


def build(out):
    require(not out.exists(), "Use a fresh dataset path")
    manifest = read(PARENT / "manifest.json")
    for k in ("records", "summary", "quarantine"):
        checked({"path": manifest[k + "_path"], "sha256": manifest[k + "_sha256"]})
    require(read(PARENT / "quality-audit.json")["status"] == "passed", "Predecessor failed audit")
    prior = rows(PARENT / "comparisons.jsonl")
    table = copy.deepcopy(prior) + [divider_row()]
    indexed, split = assign(table)
    stats = counts(table)
    require(stats["leakage_components"] == sorted(indexed.values()) and (stats["authentic_pair_count"], len(indexed)) == (12, 4),
            "Unexpected component count")
    out.mkdir(parents=True, exist_ok=False)
    (out / "comparisons.jsonl").write_text("".join(line(r) for r in table))
    (out / "quarantined-comparisons.jsonl").write_bytes((PARENT / "quarantined-comparisons.jsonl").read_bytes())
    save(out / "splits.json", split)
    summary = read(PARENT / "summary.json")
    summary.update(stats, dataset_id="verified-architecture-comparisons-v21", status="qualified_hardware_outcomes_training_gate_closed",
        addition={"qualification": ref(QUAL), "clean_replay": ref(REPLAY)}, source_family_task_connected_components=indexed,
        training_ready=False, training_readiness_reason="CVA6 and PicoRV32 join two v20 components, giving four against the five-component gate.",
        training_split_policy=split["scope"], conservative_author_groups=len(split["groups"]), distinct_holdout_components_across_folds=0,
        primary_training_pairs=0, primary_validation_pairs=0, primary_test_pairs=0, split_manifest=ref(out / "splits.json"),
        qualification_note="The independent division task adds a period versus service tradeoff. The workload means depend on operand mix.",
        reproduction_command="./.venv/bin/python " + str(Path(__file__).resolve().relative_to(ROOT)))
    summary["shared_author_sensitivity"]["components_if_grouped_by_author"] = len(split["groups"])
    save(out / "summary.json", summary)
    builder = ref(Path(__file__))
    m = {"schema_version": manifest["schema_version"], "dataset_id": summary["dataset_id"], "record_count": len(table),
         "parent_artifacts": [ref(PARENT / k) for k in ("manifest.json", "summary.json", "comparisons.jsonl", "quarantined-comparisons.jsonl",
                                                        "quality-audit.json", "splits.json")], "new_qualification": ref(QUAL), "replay": ref(REPLAY),
         "split_manifest": ref(out / "splits.json"), "protocol": ref(PREREG), "builder_path": builder["path"], "builder_sha256": builder["sha256"]}
    for k, f in (("records", "comparisons.jsonl"), ("summary", "summary.json"), ("quarantine", "quarantined-comparisons.jsonl")):
        pointer = ref(out / f)
        m[k + "_path"], m[k + "_sha256"] = pointer["path"], pointer["sha256"]
    save(out / "manifest.json", m)
    print(summary["authentic_pair_count"], "verified pairs,", len(indexed), "components,", len(split["groups"]), "author groups")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DEFAULT)
    build(p.parse_args().out.resolve())
