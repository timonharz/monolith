"""Map and time both clocked AES cores at matched, electrically qualified Nangate45 operating points."""
import argparse
from pathlib import Path
from aes_models import EDA, LIB, NAMES, binary, checked, read, ref, save
from map_timing import characterize, prove_postmap_equivalence, stat
from monolith.architecture_eda import synthesize_architecture
from monolith.nangate45_capacitance_repair import repair_netlist


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("models", "proof", "simulation", "out"):
        p.add_argument("--"+k, type=Path, required=True)
    a = p.parse_args()
    model, proof, sim = [d.resolve() / "result.json" for d in (a.models, a.proof, a.simulation)]
    for path in (proof, sim):
        ev = read(path)
        if ev["status"] != "passed" or ev["side"] != "source" or ev["models"] != ref(model):
            raise ValueError("Source evidence incomplete")
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    result = {"driver": ref(Path(__file__)), "models": ref(model), "source_proof": ref(proof), "source_simulation": ref(sim),
              "liberty": ref(LIB), "designs": {}}
    for n in NAMES:
        d = out / n
        d.mkdir()
        src = read(model)["designs"][n]
        top = src["top"]
        syn = synthesize_architecture(list(map(checked, src["source_files"])), top, d / "synthesis", frontend="slang", liberty=LIB,
                                      tool_root=EDA.parent, driving_cell="BUF_X1", output_load_ff=5.0, timeout=100, resume=False)
        if syn["status"] != "complete":
            raise RuntimeError(d / "synthesis")
        raw = Path(syn["mapped_verilog"])
        net = raw
        t = characterize(net, top, d / "sta-raw", True)
        repairs = []
        for i in range(1, 5):
            if t["measurement_status"] != "design_rule_violations":
                break
            repaired = d / f"repair-{i}/final.v"
            repair_netlist(net, Path(t["log_path"]), repaired, max_loads_per_buffer=3)
            eq = prove_postmap_equivalence(net, repaired, LIB, top, repaired.parent / "equivalence", timeout=60)
            rec = {"input": ref(net), "output": ref(repaired), "repair": ref(repaired.with_suffix(".v.repair.json")),
                   "equivalence": ref(repaired.parent / "equivalence/result.json"), "status": eq["status"]}
            repairs.append(rec)
            if eq["status"] != "pass":
                break
            net = repaired
            t = characterize(net, top, d / f"sta-repair-{i}", True)
            rec["timing"] = ref(Path(t["run_dir"]) / "result.json")
        entry = {**src, "netlist": ref(net), "raw": ref(raw), "synthesis": ref(d / "synthesis/result.json"), "repairs": repairs,
                 "initial_timing": ref(d / "sta-raw/result.json"), "timing": ref(Path(t["run_dir"]) / "result.json"),
                 "timing_status": t["measurement_status"], "area": stat(net, top, d / "area"),
                 "mapped_model": binary(d / "physical", [net], top, True)}
        result["designs"][n] = entry
        save(out / "result.json", result)
        print(n, entry["timing_status"], read(checked(entry["area"]))["area"], t["metrics"].get("operating_period_ns"), flush=True)
    result["status"] = "measured" if all(d["timing_status"] == "measured" for d in result["designs"].values()) else "unresolved"
    save(out / "result.json", result)
