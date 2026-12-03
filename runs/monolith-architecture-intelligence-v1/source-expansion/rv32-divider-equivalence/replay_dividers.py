"""Rebuild both division experiments from the pins and compare their scientific outputs."""
import argparse
import os
import sys
from pathlib import Path
from models import HERE, LIB, NAMES, checked, execute, read, ref, save


def graph_text(design, kind):
    graph = checked(design[kind])
    text = graph.read_text()
    # Slang and Yosys qualify source spans with filenames relative to their
    # invocation directory. Replace only exact input filenames, never span
    # coordinates, wire names, cell types, parameters or connection arrays.
    filenames = [*design["source_files"], design["netlist"], ref(LIB)]
    for entry in filenames:
        path = checked(entry)
        canonical = "@input_" + entry["sha256"] + "@"
        text = text.replace(str(path), canonical).replace(os.path.relpath(path, graph.parent), canonical)
    return text


def compare(original, replay):
    a, b = read(original), read(replay)
    if a["status"] != "qualified" or b["status"] != "qualified":
        raise ValueError("Both runs must qualify")
    checks = {}
    def equal(key, left, right):
        if left != right:
            raise ValueError(f"{key} differs between runs")
        checks[key] = True
    for key in ("contract", "library"):
        equal(key, a[key], b[key])
    equal("source_pins", read(checked(a["pins"])), read(checked(b["pins"])))
    equal("workload", a["vectors"]["sha256"], b["vectors"]["sha256"])
    for name in NAMES:
        x, y = a["designs"][name], b["designs"][name]
        for key in ("area_metrics", "timing_metrics", "controller", "timing_policy"):
            equal(name + "_" + key, x[key], y[key])
        for key in ("adapter", "netlist"):
            equal(name + "_" + key + "_bytes", x[key]["sha256"], y[key]["sha256"])
        for key in ("all", "by_operation", "reset_offsets"):
            equal(name + "_" + key, x["service"][key], y["service"][key])
        equal(name + "_waveform_bytes", x["service"]["waveform"]["sha256"], y["service"]["waveform"]["sha256"])
        for graph in ("hierarchy", "source_model", "mapped_model"):
            equal(name + "_" + graph + "_normalized", graph_text(x, graph), graph_text(y, graph))
        for side in ("source_cases", "mapped_cases"):
            for block in ("original", "output", "transition"):
                l, r = (read(checked(d[side][block])) for d in (x, y))
                equal(name + "_" + side + "_" + block, {k: v["status"] for k, v in l["cases"].items()},
                      {k: v["status"] for k, v in r["cases"].items()})
    for group in ("naturals", "word_signs_and_masks"):
        l, r = (read(checked(d["evidence"]["arithmetic"]))["groups"][group] for d in (a, b))
        equal(group + "_query_bytes", l["query"]["sha256"], r["query"]["sha256"])
        for solver in ("z3", "cvc5"):
            equal(group + "_" + solver, l["solvers"][solver]["observed"], r["solvers"][solver]["observed"])
    return {"status": "matched", "checks": checks, "primary": ref(original), "fresh": ref(replay)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--compare-to", type=Path, required=True)
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    def stage(script, *args):
        label = script.stem
        command = [sys.executable, script]
        for k, v in zip(args[::2], args[1::2], strict=True):
            command.extend(["--" + k, str(v)])
        rec = execute(command, out, label + ".log", 300)
        save(out / (label + ".job.json"), rec)
        print(label, rec["status"], rec["elapsed_seconds"], flush=True)
        if rec["status"] != "finished":
            raise RuntimeError(out / rec["log"])
    screen, models, source, maps, mapped, math, work = [out / s for s in ("screen", "models", "source", "maps", "mapped", "arithmetic", "workload")]
    protocol, qualification = out / "protocol.json", out / "qualification.json"
    stage(HERE.parent / "rv32-divider-screen/screen.py", "out", screen)
    stage(HERE / "models.py", "out", models)
    stage(HERE / "prove_steps.py", "models", models, "side", "source", "out", source)
    stage(HERE / "arithmetic.py", "steps", source, "out", math)
    stage(HERE / "map_timing.py", "models", models, "proof", source, "out", maps)
    stage(HERE / "mapped_steps.py", "maps", maps, "out", mapped)
    stage(HERE / "protocol.py", "source", source, "mapped", mapped, "arithmetic", math, "out", protocol)
    stage(HERE / "workloads.py", "maps", maps, "screen", screen, "protocol", protocol, "out", work)
    stage(HERE / "qualify_dividers.py", "models", models, "source", source, "maps", maps, "mapped", mapped,
          "arithmetic", math, "protocol", protocol, "workload", work, "out", qualification)
    result = compare(args.compare_to.resolve(), qualification)
    result.update(driver=ref(Path(__file__)), jobs=[ref(f) for f in sorted(out.glob("*.job.json"))])
    save(out / "comparison.json", result)
    print(result["status"], len(result["checks"]), "comparisons")


if __name__ == "__main__":
    main()
