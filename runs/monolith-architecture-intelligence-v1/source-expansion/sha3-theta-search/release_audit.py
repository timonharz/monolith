"""Reconcile representation, learning, physical qualification and historical preservation."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from prepare_sources import RUN, checked, read, ref, save
from analyze_campaign import require, verify_ledger
from verify_outcome import verify_outcome, verify_refs, job_log


def main(out):
    checks = {}
    references = set()
    paths = {
        "collision": "regression/source-aware-representation-audit-v1/result.json",
        "source_invariance": "regression/source-transformations-v3/result.json",
        "sensitivity": "regression/circuit-sensitivity-v2/result.json",
        "semantic_fidelity": "regression/source-semantic-fidelity-v1/result.json",
        "final_model": "regression/final-source-model-v1/result.json",
        "mps_preflight": "training/circuit-mps-preflight-v8/result.json",
        "training": "training/source-aware-ranking-mps-v2/result.json",
        "numerical_replay": "regression/source-ranking-replay-v1/result.json",
        "backend_benchmark": "training/source-backend-benchmark-v1/result.json",
        "checkpoint_audit": "regression/source-aware-checkpoint-audit-v1/result.json",
        "final_policies": "training/source-final-policies-mps-v1/result.json",
        "campaign": "search/sha3-theta-matched-v1/result.json",
        "analysis": "search/sha3-theta-analysis-v1/result.json",
        "confirmation": "search/sha3-theta-confirmation-v1/result.json",
        "neural_confirmation": "search/sha3-theta-neural-confirmation-v1/result.json",
        "dataset": "dataset/verified-generated-search-outcomes-v3/summary.json",
        "dataset_quality": "dataset/verified-generated-search-outcomes-v3/quality-audit.json",
        "regression": "regression/source-aware-regression-v3/result.json",
        "reproduction_preflight": "regression/source-aware-reproduction-preflight-v1/validation.json",
        "portable_backend": "regression/source-portable-backend-v1/result.json",
        "figure": "search/sha3-theta-figure-v1/result.json",
    }
    evidence = {k: read(RUN / p) for k, p in paths.items()}
    for k, value in evidence.items():
        verify_refs(value, references)
        checks[k] = ref(RUN / paths[k])
    require(evidence["collision"]["status"] == "reproduced" and evidence["collision"]["old_graphs_isomorphic_to_parent"] == 16, "Original collision not reproduced")
    require(evidence["source_invariance"]["harmless_source_transformations"] == 12 and evidence["source_invariance"]["status"] == "passed", "Invariance failed")
    require(evidence["sensitivity"]["structural_controls"] == 6 and evidence["sensitivity"]["status"] == "passed", "Sensitivity failed")
    require(evidence["semantic_fidelity"]["status"] == "passed" and evidence["semantic_fidelity"]["graphs"] == 89, "Source evidence incomplete")
    for k in ("final_model", "mps_preflight"):
        require(evidence[k]["status"] == "passed" and evidence[k]["optimizer_updates"] == 0, "Representation gate used trained results")
    for k in ("training", "final_policies"):
        require(evidence[k]["device"] == "mps" and evidence[k]["fallback"] == "0" and evidence[k]["encoder_optimizer_updates"] == 0, "Wrong training device or encoder budget")
    fits = [x for arms in evidence["training"]["results"].values() for seeds in arms.values() for x in seeds]
    require(len(fits) == 60 and evidence["training"]["head_optimizer_updates"] == 32, "Wrong head budget")
    require(evidence["numerical_replay"]["maximum_prediction_difference"] < 1e-6 and not evidence["numerical_replay"]["exact_replay"], "Replay numerical limitation omitted")
    require(evidence["checkpoint_audit"]["status"] == "passed", "Incompatible model checkpoint")
    require(evidence["portable_backend"]["status"] == "passed" and evidence["portable_backend"]["policy_updates"] == 0
            and evidence["portable_backend"]["maximum_prediction_difference"] < 1e-6, "Backend adapter altered the fitted policy")
    campaign = evidence["campaign"]
    seal = read(checked(campaign["sealed_policies"]))
    data, history = verify_ledger(campaign, seal)
    require(evidence["analysis"]["campaign"] == checks["campaign"], "Analysis covers another ledger")
    source = read(checked(seal["source_menu"]))
    verify_refs(source, references)
    require(len(source["programs"]) == 32 and len({r["wrapper"]["sha256"] for r in source["programs"].values()}) == 1, "Changed source grammar or wrapper")
    for row in source["programs"].values():
        path = checked(row["source_proof"])
        proof = read(path)
        require(proof["status"] == "proved" and "no model found: SUCCESS!" in job_log(path, proof["job"]), "Incomplete source menu equivalence")
    input_classes = {k: len({row["input_hashes"][k] for row in seal["records"].values()}) for k in ("old", "source", "edit")}
    require(input_classes == {"old": 1, "source": 32, "edit": 32}, "Reserved-family structure became invisible")
    constraints = read(checked(data[0]["timing"]))["constraints"]
    counts = Counter()
    for mask, row in data.items():
        require(row["status"] == "qualified", "Release contains an unqualified prospectively measured design")
        counts.update(verify_outcome(row, source, constraints, references))
    confirmation = evidence["confirmation"]
    require(confirmation["status"] == "passed" and confirmation["study"] == checks["analysis"], "Frontier not confirmed")
    require(set(confirmation["masks"]) == {0, *evidence["analysis"]["prospectively_observed_pareto"]}, "Incomplete frontier confirmation")
    for row in confirmation["comparisons"].values():
        require(all(row[k] for k in ("source_identical", "raw_netlist_identical", "final_netlist_identical", "metrics_identical")), "Physical replay differs")
        verify_outcome(read(checked(row["fresh"])), source, constraints, references)
    learned_confirmation = evidence["neural_confirmation"]
    require(learned_confirmation["status"] == "passed" and learned_confirmation["study"] == checks["analysis"]
            and all(learned_confirmation["identical"].values()) and learned_confirmation["new_search_proposals"] == 0, "Learned choice not independently reproduced")
    verify_outcome(read(checked(learned_confirmation["fresh"])), source, constraints, references)
    ds = RUN / "dataset/verified-generated-search-outcomes-v3"
    previous = RUN / "dataset/verified-generated-search-outcomes-v2/outcomes.jsonl"
    require((ds / "outcomes.jsonl").read_bytes().startswith(previous.read_bytes()), "Historical rows replaced")
    rows = [json.loads(line) for line in (ds / "outcomes.jsonl").read_text().splitlines()]
    require(len(rows) == evidence["dataset"]["records"] == 63 + len(data) - 1, "Incomplete generated outcome release")
    require(all(not r["training_eligible"] for r in rows), "Held-out benchmark flags modified")
    for row in rows:
        verify_refs(row, references)
    tests = evidence["regression"]
    require(tests["returncode"] == 0 and "211 passed, 9 subtests passed" in tests["summary"], "Regression failed")
    require(hashlib.sha256(Path(tests["log"]).read_bytes()).hexdigest() == tests["sha256"], "Regression log altered")
    relocation = read(RUN / "report-archives/pre-source-aware-v1/relocation.json")
    archive = Path(relocation["archive_path"])
    require(hashlib.sha256(archive.read_bytes()).hexdigest() == relocation["sha256"], "Historical report archive changed")
    require((RUN / "research-report.md").read_bytes().startswith(archive.read_bytes()), "Historical report text replaced")
    old_release = read(RUN / "regression/secworks-search-release-v1/result.json")
    require(old_release["report"]["sha256"] == relocation["sha256"], "Report archive does not resolve historical release reference")
    for pointer in old_release.values():
        if isinstance(pointer, dict) and pointer != old_release["report"]:
            verify_refs(pointer, references)
    out.mkdir(parents=True, exist_ok=False)
    save(out / "result.json", {"status": "passed", "driver": ref(Path(__file__)), "evidence": checks,
        "unique_file_references_checked": len(references), "raw_proposals": 160,
        "qualified_edited_designs": len(data) - 1, "qualified_common_parent": 1,
        "primary_qualification_counts": dict(counts), "independent_confirmation_designs": len(confirmation["masks"]) + 1,
        "reserved_family_input_classes": input_classes, "dataset_records": len(rows),
        "historical_report_relocation": ref(RUN / "report-archives/pre-source-aware-v1/relocation.json"),
        "report": ref(RUN / "source-aware-milestone-report.md"), "main_report": ref(RUN / "research-report.md"),
        "reproduction": ref(Path(__file__).parent / "reproduce.md"),
        "sources": [ref(p) for p in sorted(Path(__file__).parent.glob("*.py"))],
        "limits": ["One independent final family", "Frozen encoders; bounded head learning", "Pre-layout generic-library timing", "No neural advantage inferred from observability"]})
    print("Release passed:", len(data) - 1, "qualified edits, 160 charged slots,", len(rows), "dataset rows", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    main(a.out.resolve())
