"""Elaborate the original RV32 dividers and expose independent source models for transition proofs."""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rv32-divider-screen"))
from screen import EDA, ROOT, checked, execute, pins, read, ref, save
from monolith.real_eda import elaborate_rtl

NAMES = ("cva6", "picorv32")
PORTS = "input clk,rst_n,request,input [1:0] op,input [31:0] a,b,output valid,output [31:0] result"
CV_BODY = """
localparam config_pkg::cva6_cfg_t Cfg = build_config_pkg::build_config(cva6_config_pkg::cva6_cfg);
serdiv #(.CVA6Cfg(Cfg),.WIDTH(32),.STABLE_HANDSHAKE(0)) impl (
  .clk_i(clk),.rst_ni(rst_n),.id_i('0),.op_a_i(a),.op_b_i(b),.opcode_i(op),
  .in_vld_i(request),.in_rdy_o(),.flush_i(1'b0),.out_vld_o(valid),.out_rdy_i(1'b1),.id_o(),.res_o(result));
"""
PC_BODY = """
wire [2:0] funct3 = {1'b1,op[1],~op[0]};
wire [31:0] insn = {7'b0000001,5'd2,5'd1,funct3,5'd3,7'b0110011};
picorv32_pcpi_div impl (.clk(clk),.resetn(rst_n),.pcpi_valid(request),.pcpi_insn(insn),.pcpi_rs1(a),
 .pcpi_rs2(b),.pcpi_wr(),.pcpi_rd(result),.pcpi_wait(),.pcpi_ready(valid));
"""
LIB = ROOT / ".tools/real-1-technology/nangate45/NangateOpenCellLibrary_typical.lib"
CELLS = HERE.parent / "ibex-picorv32-mul-pair-v1/records/mapped-functional-simulation-v1/nangate45-cells.v"


def binary(folder, files, top, physical=False):
    folder.mkdir()
    if physical:
        prefix = f'read_liberty -ignore_miss_func "{LIB}"\nread_verilog "{files[0]}"'
    else:
        (folder / "sources.f").write_text("".join(json.dumps(s) + "\n" for s in ["--top", top, *map(str, files)]))
        prefix = "read_slang -F sources.f"
    script = folder / "binary.ys"
    script.write_text(prefix + f"\nhierarchy -check -top {top}\nproc\nflatten\nopt\ntechmap\nopt\ndffunmap\nopt_clean\ncheck -assert\nwrite_json binary.json\n")
    job = execute([EDA / "yosys", "-s", script.name], folder, "build.log", 60)
    save(folder / "build.json", job)
    if job["status"] != "finished":
        raise RuntimeError(folder / "build.log")
    return ref(folder / "binary.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    out = p.parse_args().out.resolve()
    files, versions = pins()
    out.mkdir(parents=True, exist_ok=False)
    save(out / "pins.json", versions)
    report = {"driver": ref(Path(__file__)), "pins": ref(out / "pins.json"), "contract": ref(HERE / "contract.md"), "designs": {}}
    for name in NAMES:
        d = out / name
        d.mkdir()
        top = name + "_rv32_div"
        wrapper = d / "interface.sv"
        wrapper.write_text(f"module {top}({PORTS});\n" + (CV_BODY if name == "cva6" else PC_BODY) + "endmodule\n")
        src = (files[:-1] if name == "cva6" else [files[-1]]) + [wrapper]
        el = elaborate_rtl(src, top, d / "hierarchy", frontend="slang", tool_root=EDA.parent, timeout=60)
        if el["status"] != "complete":
            raise RuntimeError(d / "hierarchy")
        report["designs"][name] = {"top": top, "source_files": [ref(f) for f in src], "adapter": ref(wrapper),
                                    "elaboration": ref(d / "hierarchy/result.json"), "hierarchy": ref(Path(el["hierarchical_json"])),
                                    "source_model": binary(d / "source", src, top)}
    report["status"] = "elaborated"
    save(out / "result.json", report)


if __name__ == "__main__":
    main()
