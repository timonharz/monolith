"""Reconcile the reproduced dataset, all saved model decisions, historical audits and regression tests."""
import argparse
import json
import shutil
import sys
from pathlib import Path
from aes_models import HERE, ROOT, checked, execute, read, ref, save
from qualify_dividers import require


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("release", "rebuild", "fit", "fit-replay", "historical", "out"):
        p.add_argument("--"+k, type=Path, required=True)
    a = p.parse_args()
    release, rebuild, out = a.release.resolve(), a.rebuild.resolve(), a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    files = ("comparisons.jsonl", "quarantined-comparisons.jsonl", "splits.json")
    for f in files:
        require((release/f).read_bytes() == (rebuild/f).read_bytes(), f"Different {f}")
    summaries = [read(d/"summary.json") for d in (release,rebuild)]
    for s, d in zip(summaries, (release, rebuild), strict=True):
        require(s.pop("split_manifest") == ref(d/"splits.json"), "Wrong split")
    require(summaries[0] == summaries[1], "Different release counts or gate")
    audits = [read(d/"quality-audit.json") for d in (release,rebuild)]
    canon = []
    for audit, d in zip(audits, (release,rebuild), strict=True):
        require(audit.pop("manifest") == ref(d/"manifest.json"), "Wrong release audit")
        for check in audit["checks"]:
            if check["check"] == "summary":
                require(check["actual_sha256"] == check["expected_sha256"] == ref(d/"summary.json")["sha256"],
                        "Unbound release summary")
                # The verified summaries above differ only in their local split pointer.
                check["actual_sha256"] = check["expected_sha256"] = "@VALIDATED_LOCAL_SUMMARY@"
        canon.append(json.dumps(audit, sort_keys=True).replace(str(d.relative_to(ROOT)), "@DATA@"))
    require(canon[0] == canon[1], "Audits differ")
    fit, replay = read(a.fit / "result.json"), read(a.fit_replay / "comparison.json")
    require(fit["status"] == "complete_exploratory_ranking" and fit["data"] == ref(release/"manifest.json") and
            fit["device"]["type"]=="mps" and fit["device"]["mps_fallback"]=="0" and fit["optimizer_updates"]==384 and
            replay["status"]=="passed" and replay["changed_decisions"]==0 and replay["heldout_objective_margins_compared"]==195 and
            replay["runs"] == [ref(a.fit/"result.json"),ref(a.fit_replay/"result.json")], "MPS fits do not reproduce")
    heads = []
    for fold in fit["folds"].values():
        for variant in fold.values():
            require(variant["training"]["device"]=="mps" and variant["training"]["updates"]==32 and
                    variant["checkpoint_replay"]=="passed", "Unverified saved checkpoint")
            heads.append(ref(checked(variant["checkpoint"])))
    legacy = out/"legacy-input"
    legacy.mkdir()
    shutil.copyfile(release/"manifest.json", legacy/"manifest.json")
    run = HERE.parents[1]
    legacy_job = execute([sys.executable, run/"training/validate_verified_architecture_comparisons_v1.py","--dataset", legacy], out,
                         "legacy.log", 60)
    require(legacy_job["exit_code"] != 0 and "Small comparison set must remain deferred" in (out/"legacy.log").read_text(),
            "Legacy auditor's split behavior changed")
    historical = read(a.historical)
    prior = read(run / "regression/n4-independent-outcomes-v1/result.json")["historical_and_current_auditors"]
    jobs = historical["historical_and_current_auditors"]
    require({k:v["status"] for k,v in jobs.items()} == {k:v["status"] for k,v in prior.items()},
            "Historical audit classifications changed")
    failed = [k for k,v in jobs.items() if v["status"] != "passed"]
    require(failed == ["validate_verified_architecture_comparisons_v3"] and
            all("Fast PicoRV32 multiplier proof cannot reach its response" in checked(index[failed[0]]["log"]).read_text()
                for index in (prior, jobs)), "Unknown historical failure")
    quarantined = [json.loads(l)["comparison_id"] for l in (release/"quarantined-comparisons.jsonl").read_text().splitlines()]
    active = [json.loads(l)["comparison_id"] for l in (release/"comparisons.jsonl").read_text().splitlines()]
    require("picorv32__pcpi_shared_vs_fast_multiplier" in quarantined and "picorv32__pcpi_shared_vs_fast_multiplier" not in active,
            "Historical multiplier is no longer quarantined")
    suites = ("architecture_compiler","architecture_eda","architecture_evaluation","architecture_extraction","architecture_graph",
              "architecture_timing","architecture_verification","nangate45_capacitance_repair","nangate45_buffer_declarations",
              "phase_safe_multitransaction_formal","v1_training_device","typed_edit_decoder","rtl_graph")
    tests = [ROOT / "tests" / ("test_"+s+".py") for s in suites]
    job = execute([sys.executable,"-m","pytest","-q",*tests,run/"tests"], ROOT, str(out/"pytest.log"), 300)
    result = {"status":"passed" if job["status"]=="finished" else "regression_failed", "driver":ref(Path(__file__)),
        "release":ref(release/"manifest.json"), "rebuild":ref(rebuild/"manifest.json"), "audit":ref(release/"quality-audit.json"),
        "identical_scientific_files":{f:ref(release/f)["sha256"] for f in files},
        "historic_replay":ref(a.historical),"historical_audits_and_suite_jobs":len(jobs),
        "expected_historical_rejection":{"validator":failed[0],"quarantined_comparison":"picorv32__pcpi_shared_vs_fast_multiplier"},
        "v20_reaudit":ref(rebuild/"v20-regression.json"),"v21_reaudit":ref(rebuild/"v21-regression.json"),
        "legacy_audit":legacy_job,"legacy_split_rejection_expected":True,"ranking_replay":ref(a.fit_replay/"comparison.json"),
        "hardware_replay":read(release/"manifest.json")["replay"],"checkpoints":heads,
        "tested_code":[ref(ROOT/"monolith/nangate45_capacitance_repair.py"),ref(ROOT/"monolith/architecture_extraction.py")],
        "test_files":[ref(t) for t in tests],"pytest":job,"pytest_summary":(out/"pytest.log").read_text().splitlines()[-1]}
    save(out/"result.json",result)
    print(result["status"],result["pytest_summary"])
    if job["status"] != "finished":
        raise SystemExit(1)
