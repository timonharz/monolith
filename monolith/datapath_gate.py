"""Reproduce the source-backed A→C datapath reorganization gate, without training.

One command: .venv/bin/python -m monolith.datapath_gate
All native jobs execute sequentially and reuse content-checked caches.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from pathlib import Path

from . import corpus_scaling_backend
from .architecture_eda import synthesize_architecture
from .architecture_verification import verify_rtl
from .corpus_scaling_identity import active_isomorphic, active_summary
from .datapath_graphs import design_a, design_b
from .datapath_rewrite import rewrite_split_sums, bypass_partial_sum, rename_graph, add_unused_unit, multiplication_events
from .datapath_synthesis import inspect_mapped_dependencies
from .datapath_trace import run_witness
from .real_eda import _job, _quote, discover_toolchain
from .real_timing import default_liberty

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "runs/monolith-datapath-gate"
VERSION = "monolith-datapath-gate-v1"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(value):
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+"\n"


def freeze(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() != content:
        raise ValueError(f"Existing inputs/artifacts differ: {path}; preserve this run and use a new directory")
    if not path.exists():
        path.write_bytes(content)


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(dump(value))
    temporary.replace(path)


def prepare_source_evidence(run, source_bundle):
    source_bundle = Path(source_bundle).resolve()
    manifest_path = source_bundle/"source-references.json"
    manifest = json.loads(manifest_path.read_text())
    evidence = {row["path"]: row["sha256"] for source in manifest["sources"] for row in source["files"]}
    evidence.update(manifest["probe_artifacts"])
    for relative, digest in evidence.items():
        source = (source_bundle/relative).resolve()
        if not source.is_relative_to(source_bundle) or sha(source) != digest:
            raise ValueError(f"Pinned source evidence changed: {relative}")
        freeze(run/relative, source.read_bytes())
    freeze(run/"source-references.json", manifest_path.read_bytes())
    freeze(run/"source-fidelity.md", (source_bundle/"source-fidelity.md").read_bytes())
    probe = json.loads((run/manifest["design_B"]["source_probe"]).read_text())
    if probe.get("status") != "pass":
        raise ValueError("Original SNAX tile source probe did not pass")
    return {"status": "pass", "scope": "Audited bounded source-backed organizations; not full Gemmini/SNAX reproduction",
            "source_manifest_sha256": sha(run/"source-references.json"), "source_probe": probe}


def requirements(name, graph):
    result = {"no_extra_storage": True, "feedback": [], "distinct": [], "dependencies": [], "only_sources": []}
    if name == "C":
        for row in graph["rewrite_audit"]["output_recurrences"]:
            even, odd = (row["partials"][p]["bank"] for p in ("even", "odd"))
            final = row["original_accumulator"]["bank"]
            result["feedback"] += [even, odd]
            result["distinct"].append([even, odd])
            result["dependencies"] += [{"from": partial, "to": final} for partial in (even, odd)]
            # The same physical adder performs accumulation and the final
            # merge. Its unconditioned cone may retain other-cycle A/B mux
            # inputs; distinct live partial FFs and the merge witness remain
            # strict requirements. No other partial/result state is allowed.
            result["only_sources"].append({"to": final, "allowed": [even, odd, "A", "B"]})
    else:
        for output, ref in enumerate(graph["outputs"]):
            i, j = divmod(output, 4)
            inputs = [f"A[{i*4+k}]" for k in range(4)]+[f"B[{k*4+j}]" for k in range(4)]
            result["dependencies"] += [{"from": source, "to": ref["bank"]} for source in inputs]
            # A structural cone can retain disabled address-mux paths. Bound
            # state to input banks/self/controller; require each useful slot
            # separately above, and use observed RTL for sensitized behavior.
            result["only_sources"].append({"to": ref["bank"], "allowed": ["A", "B"]})
            if name == "A":
                result["feedback"].append(ref["bank"])
    return result


def cell_models(run, library):
    toolchain = discover_toolchain()
    directory = run/"technology/cells"
    path = directory/"cells.v"
    script = f"read_liberty -ignore_miss_func {_quote(library)}\nwrite_verilog -noattr {_quote(path)}\n"
    result = _job(directory, {"kind": "datapath_gate_library_models", "library_sha256": sha(library),
        "toolchain": toolchain}, [[toolchain["tools"]["yosys"], "-s", str(directory/"script.ys")]],
        script, ["cells.v"], 120, True)
    if result["status"] != "complete":
        raise RuntimeError("Library cell model export failed")
    return path, result


def witness_contract(name, traced):
    """Check the user's specified witness against sampled RTL values only."""
    rows = {row["edge"]: row for row in traced["rows"]}
    expected = {"A": {1: {"running_after": 5}, 2: {"running_after": 17},
                      3: {"running_after": 38}, 4: {"running_after": 70}},
                "B": {1: {"dot_after": 70}},
                "C": {1: {"even_after": 5, "odd_after": 0},
                      2: {"even_after": 5, "odd_after": 12},
                      3: {"even_after": 26, "odd_after": 12},
                      4: {"even_after": 26, "odd_after": 44},
                      5: {"even_after": 26, "odd_after": 44, "merged_after": 70}}}[name]
    if not traced.get("registers_only", False):
        if name == "B":
            expected[1].update({f"product{k}_y_before": value for k, value in enumerate((5, 12, 21, 32))})
            expected[1].update(pair01_y_before=17, pair23_y_before=53, merge_y_before=70)
        else:
            for edge, value in enumerate((5, 12, 21, 32), 1):
                expected[edge]["product_y_before"] = value
            if name == "C":
                expected[5].update(accumulate_or_merge_a_before=26, accumulate_or_merge_b_before=44,
                                   accumulate_or_merge_y_before=70)
    checks = [{"edge": edge, "signal": signal, "expected": value,
               "observed": rows.get(edge, {}).get(signal), "pass": rows.get(edge, {}).get(signal) == value}
              for edge, values in expected.items() for signal, value in values.items()]
    return {"status": "pass" if checks and all(c["pass"] for c in checks) else "fail", "checks": checks,
            "first_failure": next((c for c in checks if not c["pass"]), None)}


def evaluate_design(name, graph, run, library, cells):
    directory = run/"designs"/name
    compiled = corpus_scaling_backend.compile_graph(graph, directory/"compiled")
    if compiled["status"] != "complete":
        return {"status": "fail", "first_failure": "graph_compile", "compiled": compiled}
    verified = verify_rtl(compiled["rtl_files"], compiled["top"], 4, directory/"verification",
                          samples=128, seed=20261101, max_cycles=256)
    traced = run_witness(graph, compiled, directory/"witness")
    contract = witness_contract(name, traced)
    row = {"compiled": compiled, "verification": verified, "witness": traced, "witness_contract": contract,
           "active_identity": active_summary(graph)}
    if verified["status"] != "pass" or traced["status"] != "pass" or contract["status"] != "pass":
        row.update(status="fail", first_failure="functional_verification" if verified["status"] != "pass" else "witness_contract")
        write(directory/"result.json", row)
        return row
    print(f"Synthesize and inspect {name} (sequential native job)", flush=True)
    synthesis = synthesize_architecture(compiled["rtl_files"], compiled["top"], directory/"synthesis",
                                       liberty=library, timeout=300)
    row["synthesis"] = synthesis
    if synthesis["status"] != "complete":
        row.update(status="fail", first_failure="synthesis")
        write(directory/"result.json", row)
        return row
    mapped_files = [cells, synthesis["mapped_verilog"]]
    row["mapped_verification"] = verify_rtl(mapped_files, compiled["top"], 4, directory/"mapped-verification",
                                             samples=128, seed=20261101, max_cycles=256, timeout=180)
    row["mapped_witness"] = run_witness(graph, compiled, directory/"mapped-witness", rtl_files=mapped_files,
                                         mapped_json=synthesis["mapped_json"], registers_only=True)
    row["mapped_witness_contract"] = witness_contract(name, row["mapped_witness"])
    row["mapped_dependencies"] = inspect_mapped_dependencies(graph, compiled, synthesis["mapped_json"],
        liberty=library, requirements=requirements(name, graph), output_path=directory/"mapped-dependencies.json")
    failures = [key for key in ("mapped_verification", "mapped_witness", "mapped_witness_contract", "mapped_dependencies") if row[key]["status"] != "pass"]
    row.update(status="fail" if failures else "pass", first_failure=failures[0] if failures else None)
    write(directory/"result.json", row)
    return row


def controls(graph, run):
    result = {}
    for name, changed in [("renamed", rename_graph(graph)), ("unused_unit", add_unused_unit(graph))]:
        same = active_isomorphic(graph, changed)
        compiled = corpus_scaling_backend.compile_graph(changed, run/"controls"/name/"compiled")
        verified = verify_rtl(compiled["rtl_files"], compiled["top"], 4, run/"controls"/name/"verification",
                              seed=20261101, samples=8, max_cycles=256)
        result[name] = {"status": "pass" if same and verified["status"] == "pass" else "fail",
                        "same_active_architecture": same, "verification": verified, "compiled": compiled}
    faulty = bypass_partial_sum(graph, parity="odd")
    compiled = corpus_scaling_backend.compile_graph(faulty, run/"controls/bypass_odd/compiled")
    traced = run_witness(faulty, compiled, run/"controls/bypass_odd/witness")
    verified = verify_rtl(compiled["rtl_files"], compiled["top"], 4, run/"controls/bypass_odd/verification",
                          seed=20261101, samples=8, max_cycles=256)
    caught = compiled["status"] == "complete" and traced["status"] == "mismatch" and traced["observed_output"] == 26 and verified["status"] == "fail"
    result["bypass_odd"] = {"status": "pass" if caught else "fail", "expected_detection": True,
                            "compiled": compiled, "witness": traced, "verification": verified}
    write(run/"controls/summary.json", result)
    return result


def _new_invocations(row):
    if isinstance(row, dict):
        if "new_tool_invocations" in row:
            return row["new_tool_invocations"]
        return sum(_new_invocations(value) for value in row.values())
    if isinstance(row, list):
        return sum(_new_invocations(value) for value in row)
    return 0


def run_gate(run=DEFAULT_RUN, source_bundle=DEFAULT_RUN):
    run = Path(run).resolve()
    run.mkdir(parents=True, exist_ok=True)
    with (run/".run.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        compiler_sha = sha(corpus_scaling_backend.__file__)
        sources = prepare_source_evidence(run, source_bundle)
        library = default_liberty()
        protocol = {"version": VERSION, "task": "4x4 C=A*B; signed INT8 inputs, signed INT32 results; zero initial sums; no bias/saturation",
            "interface": "Identical row-major LSB-first packed inputs; synchronous active-high reset aborts; ready/valid; output held under backpressure; one transaction in flight",
            "io_bits": {"input": 256, "output": 512}, "verification_seed": 20261101,
            "random_vectors": 128, "directed_vectors": 8, "completion_bound_cycles": 256,
            "compiler_sha256": compiler_sha, "compiler_changed_for_rewrite": False,
            "synthesis": {"policy": "monolith-v03-constrained-abc-v1", "liberty": str(library),
                          "liberty_sha256": sha(library), "driving_cell": "BUF_X1", "load_ff": 5.0,
                          "keep_or_donttouch_added": False},
            "timing_claim": "None. Report observed cycles and mapped resource counts only; fewer cycles do not establish greater speed.",
            "mapped_dependency_scope": "Unconditioned shared-adder cones may retain other-cycle input-bank mux paths. Require distinct even/odd FF sets, both in final D cone, no other partial state, and observed postmapping26/44/70. Hold feedback alone is not accumulation proof.",
            "training": False, "corpus_expansion": False, "benchmark_optimization": False}
        freeze(run/"protocol.json", dump(protocol).encode())
        runtime = ["datapath_gate.py", "datapath_graphs.py", "datapath_rewrite.py", "datapath_trace.py", "datapath_synthesis.py",
                   "corpus_scaling_backend.py", "corpus_scaling_identity.py", "architecture_verification.py", "architecture_eda.py", "real_eda.py"]
        code_identity = {name: sha(ROOT/"monolith"/name) for name in runtime}
        freeze(run/"audit/code-identity.json", dump(code_identity).encode())
        for name in runtime:
            freeze(run/"audit/code"/name, (ROOT/"monolith"/name).read_bytes())
        graphs = {"A": design_a(), "B": design_b()}
        for name, graph in graphs.items():
            freeze(run/f"architectures/{name}.json", dump(graph).encode())
        # The decisive candidate is produced by reading the retained A artifact.
        graphs["C"] = rewrite_split_sums(run/"architectures/A.json")
        freeze(run/"architectures/C.json", dump(graphs["C"]).encode())
        rewrite_record = {**graphs["C"]["rewrite_audit"], "input_file_sha256": sha(run/"architectures/A.json"),
                          "output_file_sha256": sha(run/"architectures/C.json")}
        freeze(run/"rewrite.json", dump(rewrite_record).encode())
        cells, export = cell_models(run, library)
        designs = {}
        for name, graph in graphs.items():
            print(f"Verify {name}", flush=True)
            designs[name] = evaluate_design(name, graph, run, library, cells)
        negative = controls(graphs["C"], run)
        distinct = {pair: not active_isomorphic(graphs[pair[0]], graphs[pair[1]]) for pair in ("AB", "AC", "BC")}
        unchanged = sha(corpus_scaling_backend.__file__) == compiler_sha and all(
            result["compiled"]["compiler_sha256"] == compiler_sha for result in designs.values())
        multiply_preserved = multiplication_events(graphs["A"]) == multiplication_events(graphs["C"])
        correctness = all(all(row.get(key, {}).get("status") == "pass" for key in ("verification", "mapped_verification")) for row in designs.values())
        trace_fidelity = all(all(row.get(key, {}).get("status") == "pass" for key in ("witness_contract", "mapped_witness_contract")) for row in designs.values())
        dependencies_preserved = all(row.get("mapped_dependencies", {}).get("status") == "pass" for row in designs.values())
        verdicts = {"source_fidelity": "pass_bounded_specializations", "functional_correctness": "pass" if correctness else "fail",
                    "compiler_fidelity": "pass" if correctness and unchanged and trace_fidelity else "fail",
                    "active_reorganization": "pass" if correctness and trace_fidelity and dependencies_preserved and all(distinct.values()) and multiply_preserved and all(v["status"] == "pass" for v in negative.values()) else "fail"}
        summary = {"version": VERSION, "status": "pass" if all(value.startswith("pass") for value in verdicts.values()) else "fail",
            "verdicts": verdicts, "sources": sources, "designs": designs, "controls": negative,
            "distinct_active_organizations": distinct, "unchanged_compiler": unchanged,
            "multiply_events_preserved": multiply_preserved, "multiplications_per_matrix": 64,
            "cell_model_export": export, "training_invocations": 0, "corpus_families_added": 0,
            "formal_sequential_proof": False, "protocol_sha256": sha(run/"protocol.json")}
        summary["new_tool_invocations"] = _new_invocations({"designs": designs, "controls": negative, "cells": export})
        summary["first_failure"] = next(({"design": name, "case": row.get("first_failure")} for name, row in designs.items() if row.get("status") != "pass"), None)
        if any(sha(ROOT/"monolith"/name) != digest for name, digest in code_identity.items()):
            raise RuntimeError("Code changed during the experiment; preserve results and run a stable version")
        write(run/"summary.json", summary)
        from .datapath_report import write_report
        write_report(run, summary)
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--source-bundle", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    result = run_gate(args.run_dir, args.source_bundle)
    print(dump({"status": result["status"], "verdicts": result["verdicts"], "new_tool_invocations": result["new_tool_invocations"]}))
    if result["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
