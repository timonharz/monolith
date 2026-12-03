"""Append independently qualified SHA3 outcomes without relabelling historical data."""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from prepare_sources import RUN, checked, read, ref, save
from analyze_campaign import require
from verify_outcome import verify_outcome, verify_refs
sys.path.insert(0, str(RUN / "training"))
from audit_source_semantics import audit_one


def main(out, study_path, confirmation_path):
    study = read(study_path)
    confirmation = read(confirmation_path)
    require(study["status"] == confirmation["status"] == "passed" and confirmation["study"] == ref(study_path), "Unconfirmed search")
    seal = read(checked(study["sealed_policies"]))
    source = read(checked(seal["source_menu"]))
    reservation = read(checked(source["reservation"]))
    parent = read(checked(study["parent"]))
    constraints = read(checked(parent["timing"]))["constraints"]
    old_dir = RUN / "dataset/verified-generated-search-outcomes-v2"
    old_bytes = (old_dir / "outcomes.jsonl").read_bytes()
    require(read(old_dir / "quality-audit.json")["status"] == "passed", "Prior generated corpus failed its gate")
    rows = [json.loads(line) for line in old_bytes.splitlines()]
    require(len(rows) == 63, "Historical corpus changed")
    refs = set()
    for row in rows:
        verify_refs(row, refs)
        require(not row["training_eligible"], "Historical split flag changed")
    counts = Counter()
    new = []
    graph_audits = {}
    quarantine = []
    contract_definition = {"algorithm": "One actual upstream 1600-bit Keccak round with arbitrary 64-bit round constant",
        "interface": ref(Path(__file__).parent / "source-protocol.md"),
        "latency_stages": 1, "initiation_interval_cycles": 1, "output_backpressure": False,
        "reset": "Synchronous active high; suppress acceptance and invalidate output at each sampled reset edge"}
    contract = {"contract_id": "freecores-keccak-round-registered-v1", "definition": contract_definition,
        "sha256": hashlib.sha256(json.dumps(contract_definition, sort_keys=True, separators=(",", ":")).encode()).hexdigest()}
    for key, pointer in sorted(study["physical_receipts"].items(), key=lambda p: int(p[0])):
        if key == "0":
            continue
        physical = read(checked(pointer))
        if physical["status"] != "qualified":
            quarantine.append({"mask": int(key), "physical_receipt": pointer, "reason": physical["status"]})
            continue
        counts.update(verify_outcome(physical, source, constraints, refs))
        graph = seal["records"][key]
        verify_refs(graph, refs)
        graph_audits[key] = audit_one(read(checked(graph["circuit"])), read(checked(physical["source"]["hierarchy"])))
        new.append({"id": "sha3-theta-" + key, "menu": "sha3_theta", "collection": "prospective_search",
            "source_family": "freecores_sha3", "family_task_component": "freecores_sha3_round",
            "split_group": "freecores_sha3", "parent_id": "freecores_sha3_round_registered_adapter",
            "provenance_tier": "generated_verified_held_out_search", "authentic_source": False,
            "independent_family_increment": 0, "authentic_comparison_id": None,
            "source_repository": "https://github.com/freecores/sha3", "source_commit": reservation["commit"],
            "upstream_repository": "https://github.com/freecores/sha3", "upstream_commit": reservation["commit"],
            "license_spdx": "Apache-2.0", "source_manifest": source["reservation"],
            "sources": [physical["source"]["rtl"], physical["source"]["wrapper"]],
            "upstream_source": source["original_source"], "program": physical["program"],
            "graph": graph["architecture"], "source_circuit_graph": graph["circuit"],
            "parent_graph": seal["records"]["0"]["architecture"],
            "parent_source_circuit_graph": seal["records"]["0"]["circuit"],
            "hierarchy": physical["source"]["hierarchy"], "source_proof": physical["source"]["source_proof"],
            "transaction_contract": physical["source_contract"], "final_map_proofs": physical["gate_proofs"],
            "functional_contract": contract,
            "source_and_final_proofs": {"source_function": physical["source"]["source_proof"],
                "source_transaction_contract": physical["source_contract"],
                **{"mapped_" + k: v["receipt"] for k, v in physical["gate_proofs"].items()}},
            "functional_workloads": physical["simulation"], "synthesis": physical["synthesis"],
            "final_netlist": physical["final_netlist"], "area_receipt": physical["area_receipt"],
            "timing": physical["timing"], "technology": {"name": "Nangate45 typical", "library_artifact": physical["liberty"],
                "library_sha256": physical["liberty"]["sha256"]},
            "metrics": physical["metrics"], "evaluation_runtime_seconds": physical["runtime_seconds"],
            "physical_receipt": pointer, "parent_receipt": study["parent"], "operating_point_qualified": True, "verification_passed": True,
            "task": "keccak_f1600_one_round_registered", "throughput_unit": "rounds_per_second",
            "interface_scope": "Declared one-edge output-register adapter around the unchanged upstream round. No output backpressure. Synchronous reset invalidates output; consecutive requests accepted every non-reset edge.",
            "training_eligible": False, "training_exclusion_reason": "Reserved final evaluation family for the current source-aware experiment; no SHA3 PPA was used for these policies."})
    require(len({r["id"] for r in rows + new}) == len(rows) + len(new), "Duplicate dataset identifiers")
    out.mkdir(parents=True, exist_ok=False)
    suffix = "".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in new).encode()
    (out / "outcomes.jsonl").write_bytes(old_bytes + suffix)
    require((out / "outcomes.jsonl").read_bytes().startswith(old_bytes), "Historical records rewritten")
    save(out / "quarantine.json", quarantine)
    save(out / "quality-audit.json", {"status": "passed", "driver": ref(Path(__file__)),
        "historical_prefix_identical": True, "historical_records": 63, "new_qualified_records": len(new),
        "unique_file_references_checked": len(refs), "new_formal_and_simulation_counts": dict(counts),
        "new_graph_semantic_audits": graph_audits,
        "new_authentic_pair_count": 0, "new_independent_reserved_source_families": 1,
        "training_flags_preserved": True, "current_heldout_family_used_for_training": False})
    save(out / "summary.json", {"status": "qualified", "driver": ref(Path(__file__)),
        "previous": ref(old_dir / "summary.json"), "previous_outcomes": ref(old_dir / "outcomes.jsonl"),
        "study": ref(study_path), "confirmation": ref(confirmation_path), "outcomes": ref(out / "outcomes.jsonl"),
        "quality_audit": ref(out / "quality-audit.json"), "records": len(rows) + len(new),
        "by_menu": dict(Counter(r["menu"] for r in rows + new)), "new_records": len(new), "unqualified": len(quarantine),
        "authentic_dataset_unchanged": ref(RUN / "dataset/verified-architecture-comparisons-v22/summary.json"),
        "historical_source_circuit_index": ref(RUN / "dataset/verified-circuit-inputs-v5/index.json"),
        "source_circuit_lookup": {"historical_generated_rows": "index.graphs['edit-' + row.id].graph", "sha3_rows": "row.source_circuit_graph"},
        "scope": "New descendants of one separately reserved FreeCores source family. The registered wrapper is an explicit adapter. No new authentic architecture pair; all descendants of one parent remain one split group."})
    print("Qualified generated outcomes", len(rows) + len(new), "new SHA3 rows", len(new), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "study", "confirmation"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    main(a.out.resolve(), a.study.resolve(), a.confirmation.resolve())
