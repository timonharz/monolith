"""Use the common Nangate45 operating scenario and recheck synchronous reset on the PicoRV32 map."""
import argparse
import sys
from pathlib import Path
from models import EDA, HERE, LIB, NAMES, binary, checked, execute, read, ref, save
from monolith.architecture_eda import synthesize_architecture
from monolith.architecture_timing import run_sequential_timing
from monolith.nangate45_capacitance_repair import repair_netlist

sys.path.insert(0, str(HERE.parents[1] / "training"))
from measure_sequential_source_timing import prove_postmap_equivalence


def characterize(net, top, out, common):
    t = run_sequential_timing(net, top, LIB, out, clock_port="clk", reset_port="rst_n" if common else None,
                              reset_inactive_value=1, clock_period_ns=100, timeout=60, resume=False)
    if t["measurement_status"] == "measured":
        raw = t["verification"]
        if (raw["specification"]["mapped_verilog_sha256"] != ref(net)["sha256"] or
                raw["specification"]["liberty_sha256"] != ref(LIB)["sha256"] or
                min(t["metrics"]["verified_setup_slack_ns"], t["metrics"]["verified_hold_slack_ns"]) < 0 or
                any(int(raw["timing_data"][k+"_violation_count"]) for k in ("max_slew","max_capacitance","max_fanout")) or
                raw["timing_data"]["clock_check_violations"]):
            raise ValueError("Invalid operating point")
    return t


def stat(net, top, folder):
    folder.mkdir()
    script = folder / "area.ys"
    script.write_text(f'read_liberty -lib "{LIB}"\nread_verilog "{net}"\nhierarchy -check -top {top}\n'
                      f'tee -o area.json stat -json -liberty "{LIB}"\n')
    job = execute([EDA / "yosys", "-s", script.name], folder, "area.log", 30)
    if job["status"] != "finished":
        raise RuntimeError(folder / "area.log")
    area = read(folder / "area.json")["modules"]["\\"+top]
    cells = area["num_cells_by_type"]
    info = {"final_netlist": ref(net), "liberty": ref(LIB), "script": ref(script), "job": job, "statistics": ref(folder / "area.json"),
            "area": area["area"], "cells": sum(cells.values()), "flip_flops": sum(n for k,n in cells.items() if k.startswith("DFF")),
            "cell_counts_by_type": cells}
    save(folder / "result.json", info)
    return ref(folder / "result.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("models","proof","out"):
        p.add_argument("--"+k, type=Path, required=True)
    a = p.parse_args()
    source = a.models.resolve() / "result.json"
    positive = a.proof.resolve() / "result.json"
    steps = read(positive)
    if steps["status"] != "passed" or steps["models"] != ref(source) or steps["side"] != "source":
        raise ValueError("Missing source transition evidence")
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    report = {"driver": ref(Path(__file__)), "source": ref(source), "source_steps": ref(positive), "liberty": ref(LIB), "designs": {}}
    for name in NAMES:
        d = out / name
        d.mkdir()
        src = read(source)["designs"][name]
        top = src["top"]
        syn = synthesize_architecture([checked(r) for r in src["source_files"]], top, d / "synthesis", frontend="slang",
                liberty=LIB, tool_root=EDA.parent, driving_cell="BUF_X1", output_load_ff=5.0, timeout=90, resume=False)
        if syn["status"] != "complete":
            raise RuntimeError(d / "synthesis")
        net = Path(syn["mapped_verilog"])
        if ref(net)["sha256"] != syn["output_sha256"]["mapped.v"]:
            raise ValueError("Synthesis identity changed")
        repairs = []
        timing = characterize(net, top, d / "sta-raw", True)
        initial = ref(d / "sta-raw/result.json")
        for i in range(1, 5):
            if timing["measurement_status"] != "design_rule_violations":
                break
            next_net = d / f"repair-{i}/final.v"
            repair_netlist(net, Path(timing["log_path"]), next_net, max_loads_per_buffer=3)
            eq = prove_postmap_equivalence(net, next_net, LIB, top, d / f"repair-{i}/equivalence", timeout=60)
            if eq["status"] != "pass":
                raise ValueError("Buffer repair equivalence unresolved")
            timing = characterize(next_net, top, d / f"sta-repair-{i}", True)
            repairs.append({"repair": ref(next_net.with_suffix(".v.repair.json")), "equivalence": ref(d / f"repair-{i}/equivalence/result.json"),
                            "timing": ref(Path(timing["run_dir"]) / "result.json")})
            net = next_net
        entry = {**src, "netlist": ref(net), "synthesis": ref(d / "synthesis/result.json"), "initial_timing": initial, "repairs": repairs,
                 "timing": ref(Path(timing["run_dir"]) / "result.json"), "timing_status": timing["measurement_status"],
                 "area": stat(net, top, d / "area"), "mapped_model": binary(d / "physical", [net], top, True)}
        if name == "picorv32":
            sync = characterize(net, top, d / "sta-reset-timed", False)
            entry["timed_sync_reset"] = ref(d / "sta-reset-timed/result.json")
            entry["sync_reset_status"] = sync["measurement_status"]
        report["designs"][name] = entry
        save(out / "result.json", report)
        print(name, entry["timing_status"], read(checked(entry["area"]))["area"], timing["metrics"].get("operating_period_ns"), flush=True)
    report["status"] = "measured" if all(v["timing_status"] == "measured" and v.get("sync_reset_status","measured") == "measured"
                                          for v in report["designs"].values()) else "unqualified_timing"
    save(out / "result.json", report)


if __name__ == "__main__":
    main()
