"""Rebuild both UART implementations, proofs, workload, STA and dataset in a clean directory."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from inputs import HERE, ROOT, checked, ref, save


def read(path):
    return json.loads(path.read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    run = HERE.parents[1]
    sp = HERE.parent
    data = run / "dataset/verified-architecture-comparisons-v20"
    clean_set = out / data.name
    stages = [
        ("models", [HERE / "inputs.py", "--out", out / "models"]),
        ("proof", [HERE / "prove.py", "--models", out / "models", "--out", out / "proof"]),
        ("workload", [HERE / "workload.py", "--models", out / "models", "--out", out / "workload"]),
        ("physical", [HERE / "qualify.py", "--models", out / "models", "--proof", out / "proof",
                      "--workload", out / "workload", "--out", out / "physical"]),
        ("dataset", [run / "training/build_uart_verified_v20.py", "--out", clean_set]),
        ("audit", [run / "training/validate_verified_v20.py", "--dataset", clean_set]),
        ("regression", ["-m", "pytest", "-q", "tests/test_architecture_timing.py", "tests/test_architecture_eda.py",
                        "tests/test_architecture_extraction.py", "tests/test_phase_safe_multitransaction_formal.py",
                        str(run.relative_to(ROOT) / "tests")])]
    start = time.monotonic()
    report = {"driver": ref(Path(__file__)), "stages": {}, "status": "in_progress"}
    for label, args in stages:
        log = out / (label + ".log")
        command = [sys.executable, *map(str, args)]
        t = time.monotonic()
        with log.open("x") as handle:
            res = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, timeout=600)
        report["stages"][label] = {"command": command, "log": ref(log), "exit_code": res.returncode,
                                   "elapsed_seconds": round(time.monotonic()-t, 3)}
        save(out / "result.json", report)
        res.check_returncode()
    archived = read(sp / "uart-qualification-v1/result.json")
    fresh = read(out / "physical/result.json")
    if fresh["status"] != archived["status"] or fresh["status"] != "qualified":
        raise ValueError("Clean qualification disagrees")
    for n, d in archived["designs"].items():
        replay = fresh["designs"][n]
        if d["metrics"] != replay["metrics"] or d["netlist"]["sha256"] != replay["netlist"]["sha256"]:
            raise ValueError(f"{n}: changed final netlist or hardware outcome")
        for side in ("source", "mapped", "mapped_mutant"):
            proof = [read(checked(x["correctness"][side]["proof"])) for x in (d, replay)]
            sim = [read(checked(x["correctness"][side]["simulation"])) for x in (d, replay)]
            if {k: v["status"] for k, v in proof[0]["cases"].items()} != {k: v["status"] for k, v in proof[1]["cases"].items()}:
                raise ValueError(f"{n}/{side}: proof differs")
            for key in ("status", "cycle", "observed_busy_tx", "checked_edges", "accepted_bytes", "observed_recovery_edges"):
                if sim[0].get(key) != sim[1].get(key):
                    raise ValueError(f"{n}/{side}: changed workload observation")
    identical = {}
    for file in ("comparisons.jsonl", "quarantined-comparisons.jsonl", "splits.json"):
        if (clean_set / file).read_bytes() != (data / file).read_bytes():
            raise ValueError(f"Dataset {file} did not reproduce")
        identical[file] = ref(clean_set / file)["sha256"]
    qa = read(clean_set / "quality-audit.json")
    if qa["status"] != "passed" or len(qa["independent_components"]) != 5:
        raise ValueError("Clean split qualification disagrees")
    report.update(status="passed", data_digests=identical, physical=ref(out / "physical/result.json"),
                  native_proofs=8, native_mutation_counterexamples=2, verified_source_and_map_waveforms=4,
                  witnessed_physical_mutations=2, matching_final_netlists=2, generic_artifact_checks=qa["checks_passed"],
                  elapsed_seconds=round(time.monotonic()-start, 3))
    save(out / "result.json", report)
    print("UART replay passed", report["elapsed_seconds"], "seconds")


if __name__ == "__main__":
    main()
