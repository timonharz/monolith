"""Screen native CVA6 and PicoRV32 RV32M source responses against an integer arithmetic oracle."""
import argparse
import collections
import hashlib
import json
import random
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "matrix-transition-equivalence"))
from close_contract import EDA, ROOT, checked, execute, read, ref, save

CV = HERE.parent / "upstream/cva6-v5.3.0"
CV_PIN = "2ef1c1b1fca419354920c5487293bc605294904e"
PC_PIN = "ef203c2b0a3fb793280f5114941416c425c5b461"
MASK = (1 << 32) - 1
OPS = ("DIVU", "DIV", "REMU", "REM")


def oracle(op, a, b):
    a = a - (1 << 32) if op & 1 and a >> 31 else a
    b = b - (1 << 32) if op & 1 and b >> 31 else b
    if b == 0:
        return (a if op & 2 else -1) & MASK
    quot = abs(a) // abs(b)
    if (a < 0) != (b < 0):
        quot = -quot
    return (a - b * quot if op & 2 else quot) & MASK


def stimulus(path):
    bounds = (0, 1, 2, 3, 0x7fff, 0x10000, 0x40000000, 0x7fffffff, 0x80000000,
              0x80000001, 0xfffffffe, 0xffffffff)
    pairs = [(a, b) for a in bounds for b in bounds]
    rng = random.Random(113901)
    while len(pairs) < 256:
        a = rng.getrandbits(32)
        b = rng.choice((rng.getrandbits(32), 1 << rng.randrange(32), rng.randrange(2, 32)))
        if (a, b) not in pairs:
            pairs.append((a, b))
    examples = [(op, a, b, oracle(op, a, b)) for a,b in pairs for op in range(4)]
    rng.shuffle(examples)
    path.write_text("".join(f"{op:01x}{a:08x}{b:08x}{gold:08x}\n" for op,a,b,gold in examples))
    return examples


def pins():
    cv_intake = read(HERE.parent / "cva6-ibex-register-file-pair-v1/source-pins-v2.json")["cva6"]
    if cv_intake["commit"] != CV_PIN:
        raise ValueError("Wrong CVA6 revision")
    core = CV / "core"
    inc = core / "include"
    cells = CV / "vendor/pulp-platform/common_cells/src"
    cv = [inc / name for name in ("config_pkg.sv", "cv32a6_imac_sv32_config_pkg.sv", "riscv_pkg.sv",
                                   "ariane_pkg.sv", "build_config_pkg.sv")]
    cv += [cells / "cf_math_pkg.sv", cells / "lzc.sv", core / "serdiv.sv"]
    tests = [CV / "corev_apu/tb/tb_serdiv/hdl" / name for name in ("tb_div.sv", "tb_udiv.sv", "tb_rem.sv", "tb_urem.sv")]
    for path in [*cv, *tests]:
        original = subprocess.check_output(["git", "-C", str(CV), "show", f"{CV_PIN}:{path.relative_to(CV)}"])
        if hashlib.sha256(original).hexdigest() != ref(path)["sha256"]:
            raise ValueError(f"CVA6 source pin differs: {path.name}")
    pc_intake = ROOT / "runs/monolith-real-1/sources/manifest.json"
    pc = next(s for s in read(pc_intake)["sources"] if s["source_id"] == "picorv32")
    original = next(s for s in pc["source_files"] if s["relative_path"] == "picorv32.v")
    source = checked(original)
    if pc["commit"] != PC_PIN:
        raise ValueError("Wrong PicoRV32 revision")
    return cv + [source], {"cva6": {"repository": cv_intake["repository"], "commit": CV_PIN,
                "rtl_and_packages": [ref(f) for f in cv], "upstream_test_sources": [ref(f) for f in tests]},
                "picorv32": {"repository": pc["repository_url"], "commit": PC_PIN, "source": ref(source),
                             "manifest": ref(pc_intake), "license_spdx": pc["license_spdx"]}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    source_files, versions = pins()
    examples = stimulus(out / "vectors.hex")
    vs = EDA / "verilator"
    bin_dir = out / "obj"
    result = {"status": "in_progress", "source_pins": versions, "driver": ref(Path(__file__)),
              "wrapper": ref(HERE / "interfaces.sv"), "bench": ref(HERE / "bench.sv"), "vectors": ref(out / "vectors.hex"),
              "simulator": subprocess.check_output([vs, "--version"], text=True).strip(), "seed": 113901,
              "formal_status": "not_attempted", "performance_labels": 0, "training_eligible": False, "admitted_pair": False}
    cmd = [vs, "--binary", "--timing", "--top-module", "bench", "--Mdir", bin_dir, "-j", "2", "-Wno-fatal",
           *source_files, HERE / "interfaces.sv", HERE / "bench.sv"]
    result["build"] = execute(cmd, out, "build.log", 100)
    if result["build"]["status"] != "finished":
        result["status"] = "source_build_unresolved"
        save(out / "result.json", result)
        raise SystemExit("Native source build failed, see " + str(out / "build.log"))
    sim = bin_dir / "Vbench"
    result["runs"] = {}
    for mode in (0, 1, 2):
        outcome = execute([sim, f"+mutate={mode}"], out, f"simulation-{mode}.log", 20)
        result["runs"][str(mode)] = outcome
    log = (out / "simulation-0.log").read_text()
    responses = re.findall(r"^RESULT (\d+) (\w+) (\w+) (\w+) (\d+) (\d+)$", log, re.M)
    ok = result["runs"]["0"]["status"] == "finished" and "COMPLETE 1024" in log and len(responses) == len(examples)
    if not ok:
        result["status"] = "source_workload_unresolved"
        save(out / "result.json", result)
        raise SystemExit("Incomplete native transaction waveform")
    hist = {name: collections.Counter() for name in ("cva6", "picorv32")}
    mismatches = []
    for index, (tag, gold, left, right, t1, t2) in enumerate(responses):
        op, a, b, expected = examples[index]
        if int(tag) != index or int(gold, 16) != expected:
            raise ValueError("Native trace and oracle input ordering differ")
        if int(left, 16) != expected or int(right, 16) != expected:
            mismatches.append({"index": index, "operation": OPS[op], "a": a, "b": b, "expected": expected,
                               "cva6": int(left,16), "picorv32": int(right,16)})
        hist["cva6"][int(t1)] += 1
        hist["picorv32"][int(t2)] += 1
    controls = {m: f"REJECTED_OUTPUT_MUTATION {m} 0" in (out / f"simulation-{m}.log").read_text()
                and result["runs"][str(m)]["status"] == "tool_error" for m in (1, 2)}
    status = "source_counterexample" if mismatches else "passed_finite_source_screen"
    result.update(status=status if all(controls.values()) else "negative_control_failed", transactions=len(examples),
                  distinct_operand_pairs=len({(a,b) for _,a,b,_ in examples}),
                  transaction_counts_by_operation=collections.Counter(OPS[op] for op,*_ in examples),
                  mismatch_count=len(mismatches), counterexamples=mismatches, rejected_output_mutations=controls,
                  observed_response_available_edges=hist, transaction_spacing="isolated requests; five idle ticks between, no output stalls")
    save(out / "result.json", result)
    print(result["status"], len(examples), "transactions,", len(mismatches), "arithmetic mismatches;", controls)
    if not all(controls.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
