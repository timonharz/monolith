"""Verify clean release reproduction and exercise the repository's relevant regression suites."""
import argparse
import sys
from pathlib import Path
from models import HERE, ROOT, checked, execute, read, ref, save
from qualify_dividers import require


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("release", "rebuild", "device", "out"):
        p.add_argument("--" + k, required=True, type=Path)
    a = p.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    left, right = a.release.resolve(), a.rebuild.resolve()
    files = ("comparisons.jsonl", "quarantined-comparisons.jsonl", "splits.json", "quality-audit.json")
    for f in files:
        require((left / f).read_bytes() == (right / f).read_bytes(), f"Rebuilt {f} differs")
    sa, sb = [read(d / "summary.json") for d in (left, right)]
    for s, d in ((sa, left), (sb, right)):
        require(s.pop("split_manifest") == ref(d / "splits.json"), "Different split provenance")
    require(sa == sb, "Rebuild changes scientific release metadata")
    a1, a2 = [read(d / "quality-audit-v21.json") for d in (left, right)]
    for item in (a1, a2):
        for key in ("manifest", "generic", "summary"):
            checked(item.pop(key))
    require(a1 == a2, "Focused audits differ")
    gpu = read(a.device)
    require(gpu["status"] == "native_mps_forward_passed_training_gate_closed" and gpu["optimizer_updates"] == 0
            and gpu["mps_fallback"] == "0" and gpu["dataset"] == ref(left / "manifest.json"), "Unverified MPS preflight")
    names = ("architecture_compiler", "architecture_eda", "architecture_evaluation", "architecture_extraction", "architecture_graph",
             "architecture_timing", "architecture_verification", "nangate45_capacitance_repair", "phase_safe_multitransaction_formal",
             "v1_training_device", "typed_edit_decoder", "rtl_graph")
    tests = [ROOT / "tests" / ("test_" + n + ".py") for n in names]
    job = execute([sys.executable, "-m", "pytest", "-q", *tests], out, "pytest.log", 240)
    status = "passed" if job["status"] == "finished" else "regression_failed"
    save(out / "result.json", {"status": status, "driver": ref(Path(__file__)), "tests": [ref(f) for f in tests], "pytest": job,
        "identical_files": {f: ref(left / f)["sha256"] for f in files}, "rebuild": ref(right / "manifest.json"),
        "release": ref(left / "manifest.json"), "gpu": ref(a.device), "raw_hardware_replay": read(left / "manifest.json")["replay"]})
    print(status, (out / "pytest.log").read_text().splitlines()[-1])
    if status != "passed":
        raise SystemExit(1)
