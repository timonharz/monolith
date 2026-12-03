"""Audit both source traces against division identities and classify the restricted SAT cases."""
import argparse
import re
from pathlib import Path

from screen import MASK, checked, read, ref, save


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def signed(x, active):
    return x - (1 << 32) if active and x >= (1 << 31) else x


def check_trace(result_path):
    r = read(result_path)
    require(r["status"] == "passed_finite_source_screen" and r["performance_labels"] == 0, "Invalid source-only screen")
    for mode, job in r["runs"].items():
        log_path = result_path.parent / job["log"]
        require(ref(log_path)["sha256"] == job["log_sha256"], "Changed native log")
        if mode != "0":
            require(f"REJECTED_OUTPUT_MUTATION {mode} 0" in log_path.read_text() and job["exit_code"] != 0, "Mutation not rejected")
    vectors = [int(s, 16) for s in checked(r["vectors"]).read_text().splitlines()]
    job = r["runs"]["0"]
    lines = re.findall(r"^RESULT (\d+) (\w+) (\w+) (\w+) (\d+) (\d+)$", (result_path.parent / job["log"]).read_text(), re.M)
    require(job["exit_code"] == 0 and len(lines) == len(vectors) == 1024, "Missing a native response")
    answers = {}
    for i, (tag, gold, cv, pc, cv_edges, pc_edges) in enumerate(lines):
        require(int(tag) == i and min(int(cv_edges), int(pc_edges)) > 0, "Wrong response ordering")
        v = vectors[i]
        op, a, b = v >> 96, (v >> 64) & MASK, (v >> 32) & MASK
        require(int(gold,16) == v & MASK, "Wrong input association")
        for impl, value in (("cva6", cv), ("picorv32", pc)):
            outputs = answers.setdefault((impl, a, b, bool(op & 1)), {})
            kind = "r" if op & 2 else "q"
            require(kind not in outputs, "Duplicated arithmetic observation")
            outputs[kind] = int(value, 16)
    for (_, a, b, is_signed), outputs in answers.items():
        q, rem = outputs["q"], outputs["r"]
        if b == 0:
            require(q == MASK and rem == a, "Wrong division-by-zero behavior")
        elif is_signed and a == 0x80000000 and b == MASK:
            require(q == a and rem == 0, "Wrong signed overflow behavior")
        else:
            a, b, q, rem = [signed(x, is_signed) for x in (a, b, q, rem)]
            require(a == b*q + rem and abs(rem) < abs(b) and (rem == 0 or (a < 0) == (rem < 0)),
                    "Quotient and remainder violate the division identity")
    return lines, len(answers)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("first", "second", "proof", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    traces = [d.resolve() / "result.json" for d in (a.first, a.second)]
    require(traces[0] != traces[1], "A separate native simulation is required")
    runs = [check_trace(path) for path in traces]
    require(runs[0] == runs[1], "Replayed arithmetic responses or observed edge counts changed")
    path = a.proof.resolve() / "result.json"
    proof = read(path)
    require(proof["status"] == "case_split_classified" and proof["screen"] == ref(traces[0]), "Wrong proof intake")
    cases = {}
    for name, entry in proof["cases"].items():
        case = read(checked(entry["receipt"]))
        for k in ("script", "property", "file_list"):
            checked(case[k])
        log = checked(case["log"]).read_text()
        if "no model found: SUCCESS!" in log and case["solver"]["exit_code"] == 0:
            status = "proved"
        elif "model found: FAIL!" in log:
            checked(case["witness"])
            status = "counterexample"
        elif case["solver"]["status"] == "timeout" or re.search(r"time(?:d|s)?\s*out|timeout", log[-1200:], re.I):
            status = "timeout"
        else:
            status = "unresolved_tool_result"
        require(status == entry["status"], f"Solver classification differs for {name}: {status}")
        cases[name] = status
    require(len(cases) == 5 and all(cases[f"b-00000000-mut{m}"] == "counterexample" for m in (1, 2)), "Missing negative witness")
    save(a.out, {"status": "passed", "driver": ref(Path(__file__)), "screens": [ref(f) for f in traces],
                 "identical_request_response_and_edge_records": len(runs[0][0]),
                 "quotient_remainder_identities_checked_per_run": runs[0][1], "proof": ref(path), "restricted_source_cases": cases,
                 "admitted_performance_comparisons": 0})


if __name__ == "__main__":
    main()
