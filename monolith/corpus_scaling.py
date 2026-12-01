"""Run the source-backed acceptance gate; never fit past an unmet corpus gate.

Usage: python -m monolith.corpus_scaling {smoke,full,resume}
The full/resume commands include sequential mapping/timing of the two accepted
organizations. They explicitly report an unrun scaling comparison when its
independent-family/split prerequisites are not met.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

from .corpus_scaling_backend import compile_graph
from .corpus_scaling_graphs import acceptance_graphs
from .architecture_verification import verify_rtl
from .real_eda import simulate_iverilog

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "runs/monolith-corpus-scaling"
ARTIFACT_REVISION = "v2"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+"\n")
    temporary.replace(path)


def freeze(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text() != content:
        raise ValueError(f"Inputs changed; preserve {path} and select a new run directory")
    if not path.exists():
        path.write_text(content)


def source_evidence(run):
    """Revalidate source result caches rather than trust a hand-written pass flag."""
    commands = [[sys.executable, str(run/"audit/nvdla_source_acceptance.py"), "--resume"],
                [sys.executable, str(run/"source-tests/snax/replay.py"), "--resume"]]
    records = []
    for command in commands:
        job = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=180)
        records.append({"argv": command, "returncode": job.returncode,
                        "stdout": job.stdout, "stderr": job.stderr})
        if job.returncode:
            write_json(run/"audit/source-resume-failure.json", records)
            raise RuntimeError("Original source verification cache failed; see source-resume-failure.json")
    paths = {name: run/f"source-tests/{name}/result.json" for name in ("snax", "nvdla")}
    results = {name: json.loads(path.read_text()) for name, path in paths.items()}
    if results["snax"]["status"] != "pass" or results["nvdla"]["status"] != "passed":
        raise RuntimeError("Both independent upstream source tests must pass")
    if sha(run/"source-tests/snax/matrices.json") != sha(run/"source-tests/nvdla/matrices.json"):
        raise RuntimeError("Source traces do not exercise the same matrices")
    write_json(run/"audit/source-resume.json", records)
    return results


def source_trace_test(run, name, graph, compiled, directory):
    """Check actual compiled internal registers against actual upstream traces."""
    matrix = json.loads((run/"source-tests/nvdla/matrices.json").read_text())[0]
    expectations = {}
    if name == "snax_stationary":
        rows = json.loads((run/"source-tests/snax/rtl-trace.json").read_text())[:4]
        for k, row in enumerate(rows):
            assert row["matrix"] == 0 and row["k"] == k
            expectations[k] = [(f"acc{i}", 0, value) for i, value in enumerate(row["partial_sums"])]
    else:
        with (run/"source-tests/nvdla/trace.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        for t in range(19):
            expected = []
            for pipe in range(3):
                if pipe <= t <= 15+pipe:
                    expected.append((f"pipe{pipe}", 0, int(rows[t][f"d{pipe+1}"])))
            if t >= 3:
                expected.append(("C", t-3, int(rows[t-1]["d3"])))
            expectations[t] = expected
    def pack(values):
        return sum((int(value) & 255) << (8*i) for i, value in enumerate(values))
    lines = [f"""`timescale 1ns/1ps
module trace_tb;
reg clk=0; always #5 clk=~clk;
reg rst=1,in_valid=0,out_ready=1;
reg [127:0] a_flat=0,b_flat=0;
wire in_ready,out_valid; wire [511:0] c_flat;
{compiled['top']} dut(.*);
initial begin
repeat(2) @(posedge clk); @(negedge clk); rst=0;
a_flat=128'h{pack(matrix['a']):032x}; b_flat=128'h{pack(matrix['b']):032x}; in_valid=1;
@(posedge clk); #1; @(negedge clk); in_valid=0;
"""]
    checks = 0
    for cycle, expected in expectations.items():
        lines.append("@(posedge clk); #1;")
        for bank, address, value in expected:
            signal = f"dut.{compiled['source_to_rtl_banks'][bank]}[{address}]"
            lines.append(f'$display("STATE cycle={cycle} bank={bank} addr={address} value=%0d",$signed({signal}));')
            literal = f"-32'sd{abs(value)}" if value < 0 else f"32'sd{value}"
            lines.append(f'if ($signed({signal}) !== {literal}) $fatal(1,"source trace mismatch {cycle} {bank}");')
            checks += 1
    lines += ['$display("SOURCE_TRACE_MATCH"); $finish; end',
              'initial begin #10000; $fatal(1,"trace timeout"); end', 'endmodule']
    tb = directory/"source_trace_tb.sv"
    freeze(tb, "\n".join(lines)+"\n")
    simulation = simulate_iverilog([*compiled["rtl_files"], tb], "trace_tb", directory/"simulation",
                                   expected_marker="SOURCE_TRACE_MATCH", timeout=120)
    result = {"status": "pass" if simulation["simulation_passed"] else "fail",
              "source_register_values_checked": checks, "matrix_index": 0,
              "scope": "Compiled bank values match observed original RTL values at corresponding datapath steps; common adapter edges are separate",
              "expected": expectations, "simulation": simulation}
    write_json(directory/"result.json", result)
    return result


def misroute(compiled, directory):
    """Change emitted operand wiring, bypassing graph validation deliberately."""
    source = Path(compiled["rtl_path"]).read_text()
    # This swaps the first product's A read to B at the same address/width.
    marker = "// BIND cycle=0 unit=product0 port=a"
    start = source.index(marker)
    end = source.index("\n", source.index("\n", start)+1)
    old = source[start:end]
    a = compiled["source_to_rtl_banks"]["A"]
    b = compiled["source_to_rtl_banks"]["B"]
    changed = old.replace(a+"_read_data_", b+"_read_data_")
    if changed == old:
        raise ValueError("Expected operand binding was not found; refusing an ineffective negative control")
    faulty = source[:start] + changed + source[end:]
    path = directory/"misrouted.sv"
    freeze(path, faulty)
    write_json(directory/"mutation.json", {"kind": "verification_only_operand_misroute",
        "excluded_training": True, "excluded_search_budget": True,
        "original_rtl_sha256": sha(compiled["rtl_path"]), "faulty_rtl_sha256": sha(path),
        "before": old, "after": changed})
    verification = verify_rtl([path], compiled["top"], 4, directory/"verification",
                              seed=20261101, samples=128)
    failure = verification.get("failure") or ""
    caught = verification["status"] == "fail" and ("differs" in failure)
    return {"status": "pass" if caught else "fail", "compiled_and_reached_wrong_output": caught,
            "verification": verification}


def engineering(compiled, verified, directory, protocol):
    from .architecture_eda import synthesize_architecture
    from .architecture_timing import run_sequential_timing
    from .real_timing import default_liberty
    library = default_liberty()
    synthesis = synthesize_architecture(compiled["rtl_files"], compiled["top"],
        directory/"synthesis", liberty=library, timeout=300)
    timing = None
    if synthesis.get("status") == "complete" and synthesis.get("metrics", {}).get("cell_area_library_units") is not None:
        timing = run_sequential_timing(synthesis["mapped_verilog"], compiled["top"], library,
            directory/"timing", clock_period_ns=protocol["hardware"]["fixed_clock_period_ns"], timeout=180)
    area = synthesis.get("metrics", {}).get("cell_area_library_units")
    period = (timing or {}).get("metrics", {}).get("operating_period_ns")
    eligible = (verified["status"] == "pass" and area is not None and area <= protocol["hardware"]["mapped_area_cap"]
                and (timing or {}).get("measurement_status") == "measured" and period is not None
                and period <= protocol["hardware"]["fixed_clock_period_ns"])
    cycles = verified.get("metrics", {}).get("latency_cycles_min")
    return {"synthesis": synthesis, "timing": timing, "mapped_area": area,
            "eligible_at_fixed_clock_and_area": eligible, "latency_cycles": cycles,
            "fixed_clock_latency_ns": cycles*protocol["hardware"]["fixed_clock_period_ns"] if eligible else None,
            "claim": "Pre-layout tool estimate for a source-derived acceptance design, not learned generation or silicon"}


def run_acceptance(run, *, synthesize=True):
    from .corpus_scaling_identity import active_fingerprint, active_isomorphic, active_summary
    run = Path(run).resolve()
    protocol = json.loads((run/"protocol.json").read_text())
    original = source_evidence(run)
    destination = run/(("acceptance-" if synthesize else "smoke-")+ARTIFACT_REVISION)
    destination.mkdir(parents=True, exist_ok=True)
    runtime = ["corpus_scaling.py", "corpus_scaling_graphs.py", "corpus_scaling_backend.py",
               "corpus_scaling_identity.py", "architecture_verification.py", "architecture_eda.py",
               "architecture_timing.py", "real_eda.py", "real_timing.py"]
    code_identity = {name: sha(ROOT/"monolith"/name) for name in runtime}
    freeze(destination/"code-identity.json", json.dumps(code_identity, indent=2, sort_keys=True)+"\n")
    for name in runtime:
        freeze(destination/"code"/name, (ROOT/"monolith"/name).read_text())
    graphs, results = acceptance_graphs(), {}
    for name, graph in graphs.items():
        directory = destination/name
        compiled = compile_graph(graph, directory/"compiled")
        if compiled["status"] != "complete":
            raise RuntimeError(f"Graph rejected: {name}: {compiled['analysis']}")
        print(f"Verifying {name}", flush=True)
        verified = verify_rtl(compiled["rtl_files"], compiled["top"], 4, directory/"verification",
                              seed=20261101, samples=128)
        trace = source_trace_test(run, name, graph, compiled, directory/"source-trace")
        row = {"compiled": compiled, "verification": verified, "source_trace": trace,
               "active_fingerprint": active_fingerprint(graph), "active_summary": active_summary(graph)}
        if synthesize and verified["status"] == "pass" and trace["status"] == "pass":
            print(f"Mapping/timing {name} (sequential native job)", flush=True)
            row["engineering"] = engineering(compiled, verified, directory, protocol)
        results[name] = row
        write_json(directory/"result.json", row)
    negative = misroute(results["snax_stationary"]["compiled"], destination/"negative-control")
    distinct = not active_isomorphic(*graphs.values())
    passed = distinct and negative["status"] == "pass" and all(
        r["verification"]["status"] == "pass" and r["source_trace"]["status"] == "pass" for r in results.values())
    summary = {"status": "pass" if passed else "fail", "source_results": original,
        "designs": results, "active_organizations_distinct": distinct, "negative_control": negative,
        "formal_sequential_proof": False, "training_invocations": 0, "search_proposals": 0,
        "protocol_sha256": sha(run/"protocol.json")}
    write_json(destination/"summary.json", summary)
    if any(sha(ROOT/"monolith"/name) != value for name, value in code_identity.items()):
        raise RuntimeError("Runtime code changed during the run; preserve results and rerun under a stable version")
    return summary


def write_comparison_status(run, gate):
    """Unavailable experimental conditions are missing, never zero successes."""
    manifest_path = run/"corpus-manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    result = {"status": "not_run", "reason": "Only two independently reproduced development datapaths; no admitted sealed holdout. Four/six-family conditions and transfer cannot be estimated.",
        "acceptance_gate": gate["status"], "training_invocations": 0, "gradient_updates": 0,
        "sampled_training_examples": 0, "raw_search_proposals": 0, "search_expensive_evaluations": 0,
        "model_parameters_added": 0, "synthetic_training_records": 0,
        "conditions": [{"families": n, "seeds": [{"seed": seed, "status": "not_run",
            "correct_distinct_per_100": None, "active_diversity": None, "best_verified_latency": None,
            "compile_failures": None, "wrong_answers": None, "timeouts": None, "duplicates": None,
            "cache_hits": None} for seed in (11, 23, 47)]} for n in (2, 4, 6)],
        "decision": "collect_more_independent_qualifying_families" if gate["status"] == "pass" else "fix_representation_compiler_first",
        "corpus_manifest_present": bool(manifest),
        "limitation": "This command implements and executes the acceptance/family-audit stage. A full architecture-training/search runner is not implemented for this new scheduled backend; it must not silently reuse the incompatible Real-1 local-edit decoder."}
    write_json(run/"comparison-status.json", result)
    with (run/"per-seed-results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["families", "seed", "status", "correct_distinct_per_100", "active_diversity", "best_verified_latency", "reason"])
        writer.writeheader()
        for condition in result["conditions"]:
            for seed in condition["seeds"]:
                writer.writerow({"families": condition["families"], "seed": seed["seed"], "status": "not_run",
                    "correct_distinct_per_100": "", "active_diversity": "", "best_verified_latency": "", "reason": result["reason"]})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["smoke", "full", "resume"])
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    with (args.run_dir/".run.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        summary = run_acceptance(args.run_dir, synthesize=args.command != "smoke")
        comparison = write_comparison_status(args.run_dir, summary)
        print(json.dumps({"acceptance": summary["status"], "scaling_comparison": comparison["status"],
            "reason": comparison["reason"], "decision": comparison["decision"]}, indent=2))
    if summary["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
