"""Recheck AES maps with portable buffer declarations while preserving the original gate connectivity."""
import argparse
from pathlib import Path
from aes_models import HERE, LIB, NAMES, binary, checked, read, ref, save
from map_timing import characterize, prove_postmap_equivalence, stat
from monolith.nangate45_capacitance_repair import parse_cells, repair_netlist


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--maps", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    parent = a.maps.resolve() / "result.json"
    previous = read(parent)
    if previous["status"] != "measured":
        raise ValueError("Missing electrically qualified originals")
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    result = {k: previous[k] for k in ("models", "source_proof", "source_simulation", "liberty")}
    result.update(driver=ref(Path(__file__)), previous=ref(parent), designs={})
    for name in NAMES:
        old = previous["designs"][name]
        top = old["top"]
        d = out / name
        d.mkdir()
        net = checked(old["raw"])
        repairs = []
        for i, orig in enumerate(old["repairs"], 1):
            receipt = read(checked(orig["repair"]))
            cap = Path(receipt["violations_log"])
            if ref(cap)["sha256"] != receipt["violations_log_sha256"]:
                raise ValueError("Wrong repair input")
            next_net = d / f"repair-{i}/final.v"
            new = repair_netlist(net, cap, next_net, max_loads_per_buffer=receipt["max_loads_per_buffer"], declare_before_use=True)
            if new["buffer_instances"] != receipt["buffer_instances"]:
                raise ValueError("Different repaired loads")
            def connectivity(f):
                return [(c["cell"], c["instance"], c["ports"]) for c in parse_cells(f.read_text())]
            if connectivity(next_net) != connectivity(checked(orig["output"])):
                raise ValueError("Existing gates or named pin connections changed")
            eq = prove_postmap_equivalence(net, next_net, LIB, top, next_net.parent / "equivalence", timeout=60)
            if eq["status"] != "pass":
                raise ValueError("Failed post-buffer equivalence")
            repairs.append({"repair": ref(next_net.with_suffix(".v.repair.json")), "equivalence": ref(next_net.parent / "equivalence/result.json"),
                            "input": ref(net), "output": ref(next_net), "identical_gate_ports_to": orig["output"]})
            net = next_net
        t = characterize(net, top, d / "operating", True)
        if t["measurement_status"] != "measured":
            raise ValueError("Replayed timing failed")
        entry = {**old, "netlist": ref(net), "repairs": repairs, "timing": ref(d / "operating/result.json"),
                 "area": stat(net, top, d / "area"), "mapped_model": binary(d / "physical", [net], top, True)}
        if read(checked(entry["area"]))["cell_counts_by_type"] != read(checked(old["area"]))["cell_counts_by_type"]:
            raise ValueError("Physical populations changed")
        result["designs"][name] = entry
        print(name, read(checked(entry["area"]))["area"], t["metrics"]["operating_period_ns"], flush=True)
    result["status"] = "measured"
    save(out / "result.json", result)
