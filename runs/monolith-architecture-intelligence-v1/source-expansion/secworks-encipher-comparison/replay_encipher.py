"""Rebuild both original AES cores, repaired maps, arithmetic proofs and ciphertext traces in a fresh directory."""
import argparse
import sys
from pathlib import Path
from aes_models import HERE, NAMES, checked, execute, read, ref, save
from replay_dividers import graph_text


def compare(original, fresh):
    a, b = read(original), read(fresh)
    if a["status"] != "qualified" or b["status"] != "qualified":
        raise ValueError("Missing complete qualification")
    checks = {}
    def equal(label, x, y):
        if x != y:
            raise ValueError(f"{label} differs between runs")
        checks[label] = True
    for k in ("library", "contract", "controller"):
        equal(k, a[k], b[k])
    equal("upstream_pins", read(checked(a["pins"])), read(checked(b["pins"])))
    equal("vectors", a["vectors"]["sha256"], b["vectors"]["sha256"])
    for n in NAMES:
        x, y = a["designs"][n], b["designs"][n]
        for k in ("metrics", "area_metrics", "timing_metrics", "timing_policy"):
            equal(n + "_" + k, x[k], y[k])
        for k in ("raw", "netlist", "adapter", "waveform"):
            equal(n + "_" + k + "_bytes", x[k]["sha256"], y[k]["sha256"])
        for graph in ("hierarchy", "source_model", "mapped_model"):
            equal(n+"_"+graph, graph_text(x, graph), graph_text(y, graph))
        for side in ("source_cases", "mapped_cases"):
            for block in ("original", "output", "state"):
                l, r = (read(checked(d[side][block])) for d in (x, y))
                equal(n+"_"+side+"_"+block, {k: v["status"] for k,v in l["cases"].items()}, {k: v["status"] for k,v in r["cases"].items()})
    return {"status": "matched", "checks": checks, "primary": ref(original), "fresh": ref(fresh)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--compare-to", type=Path, required=True)
    a = p.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    paths = {k: out / k for k in ("models", "source", "maps", "mapped", "source-sim", "mapped-sim", "initial")}
    def run(label, script, **kwargs):
        cmd = [sys.executable, HERE / (script + ".py")]
        for k, v in kwargs.items():
            cmd.extend(["--" + k.replace("_", "-"), str(v if k == "side" else paths.get(v, v))])
        res = execute(cmd, out, label + ".log", 300)
        save(out / (label + ".job.json"), res)
        print(label, res["status"], res["elapsed_seconds"], flush=True)
        if res["status"] != "finished":
            raise RuntimeError(out / res["log"])
    run("elaboration", "aes_models", out="models")
    run("source-formal", "prove_encipher_steps", models="models", side="source", out="source")
    run("source-simulation", "simulate_encipher", models="models", side="source", out="source-sim")
    run("initial-map", "map_encipher", models="models", proof="source", simulation="source-sim", out="initial")
    run("operating-map", "recheck_encipher_maps", maps="initial", out="maps")
    run("final-formal", "prove_encipher_steps", models="maps", side="mapped", out="mapped")
    run("final-simulation", "simulate_encipher", models="maps", side="mapped", out="mapped-sim")
    q = out / "qualification.json"
    run("qualification", "qualify_encipher", models="models", source="source", maps="maps", mapped="mapped",
        source_sim="source-sim", mapped_sim="mapped-sim", out=q)
    result = compare(a.compare_to.resolve(), q)
    result.update(driver=ref(Path(__file__)), jobs=[ref(f) for f in sorted(out.glob("*.job.json"))])
    save(out / "comparison.json", result)
    print(result["status"], len(result["checks"]))
