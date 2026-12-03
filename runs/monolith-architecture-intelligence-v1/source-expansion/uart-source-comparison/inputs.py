"""Pinned original UART modules, transparent specializations and verified proof models."""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "matrix-transition-equivalence"))
from close_contract import ref
from run import EDA, ROOT, checked, execute, save

sys.path.insert(0, str(ROOT))
from monolith.architecture_eda import synthesize_architecture
from monolith.real_eda import elaborate_rtl

UPSTREAM = HERE.parent / "upstream/wbuart32-f43a6b8"
PIN = "f43a6b83c3a70fb2ac0696a45c5545b233fb860b"
REPOSITORY = "https://github.com/ZipCPU/wbuart32"
LIBERTY = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
CELLS = HERE.parent / "ibex-picorv32-mul-pair-v1/records/mapped-functional-simulation-v1/nangate45-cells.v"
CORES = {"full": "txuart", "lite": "txuartlite"}
RECOVERY = {"full": 129, "lite": 1}
FRAME = 80


def source_pin():
    git = ["git", "-C", str(UPSTREAM)]
    if subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip() != PIN:
        raise ValueError("Unexpected UART checkout")
    paths = ["LICENSE", "bench/cpp/uartsim.cpp"]
    for core in CORES.values():
        paths.extend([f"rtl/{core}.v", f"bench/formal/{core}.sby"])
    for name in paths:
        if (UPSTREAM / name).read_bytes() != subprocess.check_output(git + ["show", f"{PIN}:{name}"]):
            raise ValueError(f"Unpinned input {name}")
    return {"repository": REPOSITORY, "commit": PIN, "license_spdx": "GPL-3.0-or-later",
            "files": {name: ref(UPSTREAM / name) for name in paths}}


def wrapper(name):
    params = ".INITIAL_SETUP(31'h40000008)" if name == "full" else ".CLOCKS_PER_BAUD(8)"
    more = ".i_setup(31'h40000008),.i_break(1'b0),.i_cts_n(1'b0)," if name == "full" else ""
    return (f"module uart_{name}(input clk,rst,wr,input [7:0] data,output tx,busy);\n"
            f"{CORES[name]} #({params}) impl({more}.i_clk(clk),.i_reset(rst),.i_wr(wr),"
            ".i_data(data),.o_uart_tx(tx),.o_busy(busy));\nendmodule\n")


def binary_model(folder, files, top, mapped):
    folder.mkdir()
    if mapped:
        header = f'read_liberty -ignore_miss_func "{LIBERTY}"\nread_verilog "{files[0]}"'
    else:
        flags = ["--top", top, *map(str, files)]
        (folder / "sources.f").write_text("".join(json.dumps(arg) + "\n" for arg in flags))
        header = "read_slang -F sources.f"
    script = folder / "binary.ys"
    script.write_text(header + f"\nhierarchy -check -top {top}\nproc\nflatten\nopt\ntechmap\n"
                      "opt\ndffunmap\nopt_clean\ncheck -assert\nwrite_json binary.json\n")
    result = execute([EDA / "yosys", "-s", script.name], folder, "elaborate.log", 60)
    save(folder / "elaboration.json", result)
    if result["status"] != "finished":
        raise RuntimeError(folder / "elaborate.log")
    return ref(folder / "binary.json")


def prepare(folder, name, pins):
    folder.mkdir()
    top = f"uart_{name}"
    source = checked(pins["files"][f"rtl/{CORES[name]}.v"])
    adapter = folder / f"{top}.v"
    adapter.write_text(wrapper(name))
    sources = [source, adapter]
    raw = binary_model(folder / "source", sources, top, False)
    hierarchy = elaborate_rtl(sources, top, folder / "elaboration", frontend="slang",
                              tool_root=EDA.parent, timeout=60)
    synth = synthesize_architecture(sources, top, folder / "synthesis", frontend="slang",
                                    liberty=LIBERTY, tool_root=EDA.parent, driving_cell="BUF_X1",
                                    output_load_ff=5.0, timeout=90)
    if hierarchy["status"] != "complete" or synth["status"] != "complete":
        raise RuntimeError(f"UART synthesis or elaboration failed at {folder}")
    netlist = Path(synth["mapped_verilog"])
    physical = binary_model(folder / "mapped", [netlist], top, True)
    return {"source": ref(source), "wrapper": ref(adapter), "hierarchy": ref(folder / "elaboration/hierarchy.json"),
            "elaboration": ref(folder / "elaboration/result.json"), "synthesis": ref(folder / "synthesis/result.json"),
            "netlist": ref(netlist), "source_model": raw, "mapped_model": physical}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    pin = source_pin()
    save(out / "source-pins.json", pin)
    record = {"driver": ref(Path(__file__)), "pins": ref(out / "source-pins.json"),
              "contract": ref(HERE / "contract.md"), "liberty": ref(LIBERTY), "designs": {}}
    for kind in CORES:
        record["designs"][kind] = prepare(out / kind, kind, pin)
        save(out / "result.json", record)
        print(kind, "mapped", flush=True)
