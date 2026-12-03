"""Materialize the prespecified typed AES edits and prove their actual source functions before measurement."""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "secworks-encipher-comparison"))
from aes_models import EDA, checked, execute, read, ref, save
from monolith.real_eda import elaborate_rtl

HELPER = """  function automatic [31:0] mixw_shared(input [31:0] w);
    reg [7:0] b0,b1,b2,b3,parity;
    begin
      {b0,b1,b2,b3} = w;
      parity = b0 ^ b1 ^ b2 ^ b3;
      mixw_shared = {b0 ^ parity ^ gm2(b0 ^ b1), b1 ^ parity ^ gm2(b1 ^ b2),
                     b2 ^ parity ^ gm2(b2 ^ b3), b3 ^ parity ^ gm2(b3 ^ b0)};
    end
  endfunction

"""


def emit(source, program):
    if not program or program[-1] != {"op": "STOP"}:
        raise ValueError("Missing STOP")
    columns = []
    for action in program[:-1]:
        if set(action) != {"op", "column"} or action["op"] != "share_column_parity" or type(action["column"]) is not int:
            raise ValueError("Invalid typed edit")
        c = action["column"]
        if not 0 <= c < 4 or (columns and c <= columns[-1]):
            raise ValueError("Expected distinct ascending columns")
        columns.append(c)
    if not columns:
        return source
    boundary = "  function automatic [127 : 0] mixcolumns"
    if source.count(boundary) != 1:
        raise ValueError("Unrecognized original MixColumns")
    result = source.replace(boundary, HELPER + boundary)
    for c in columns:
        old = f"ws{c} = mixw(w{c});"
        if result.count(old) != 1:
            raise ValueError("Unrecognized column implementation")
        result = result.replace(old, f"ws{c} = mixw_shared(w{c});")
    return result


def section(source):
    a = source.index("  function automatic [7 : 0] gm2")
    b = source.index("  endfunction // mixcolumns", a) + len("  endfunction // mixcolumns")
    return source[a:b]


def miter(folder, first, second, corrupt):
    folder.mkdir()
    defs = []
    for label, src in (("original", first), ("edited", second)):
        defs.append(f"module {label}(input [127:0] word,output [127:0] data);\n{section(src)}\nassign data=mixcolumns(word); endmodule\n")
    bench = folder / "miter.sv"
    bench.write_text("".join(defs) + "module proof(input [127:0] word,output good);\nwire [127:0] a,b; original u(word,a); edited v(word,b); assign good=(a==b); endmodule\n")
    script = folder / "prove.ys"
    script.write_text("read_verilog -sv miter.sv\nprep -top proof -flatten\n"
                      "sat -set-def-inputs -prove good 1 -show word -timeout 15 -dump_vcd witness.vcd -verify\n")
    job = execute([EDA/"yosys", "-s", script.name], folder, "proof.log", 30)
    log = (folder/"proof.log").read_text()
    if job["exit_code"] == 0 and "no model found: SUCCESS!" in log:
        status = "proved"
    elif "model found: FAIL!" in log and (folder/"witness.vcd").is_file():
        status = "counterexample"
    else:
        status = "timeout" if job["status"] == "timeout" or "proof did time out" in log.lower() else "unresolved"
    report = {"status": status, "job": job, "miter": ref(bench), "script": ref(script), "intentional_corruption": corrupt}
    if status == "counterexample":
        report["witness"] = ref(folder/"witness.vcd")
    save(folder/"result.json", report)
    return ref(folder/"result.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    out = p.parse_args().out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    qual = HERE.parent/"secworks-encipher-qualification-v1/result.json"
    q = read(qual)
    parent = q["designs"]["rom"]
    code, sbox, topfile = map(checked, parent["source_files"])
    source = code.read_text()
    report = {"driver": ref(Path(__file__)), "protocol": ref(HERE/"protocol.md"), "parent": ref(qual), "programs": {},
              "candidate_physical_evaluations": 0, "training_labels_added": 0}
    for mask in range(16):
        d = out / f"mask-{mask:02d}"
        d.mkdir()
        program = [{"op": "share_column_parity", "column": c} for c in range(4) if mask & (1 << c)] + [{"op":"STOP"}]
        candidate = d/"aes_encipher_block.v"
        candidate.write_text(emit(source, program))
        proof = miter(d/"proof", source, candidate.read_text(), False)
        if read(checked(proof))["status"] != "proved":
            raise ValueError(f"Unverified column edit {mask}")
        el = elaborate_rtl([candidate,sbox,topfile], parent["top"], d/"hierarchy", frontend="slang", tool_root=EDA.parent, timeout=60)
        if el["status"] != "complete":
            raise RuntimeError(d/"hierarchy")
        report["programs"][str(mask)] = {"program": program, "emitted_rtl": ref(candidate), "original_rtl": ref(code), "sbox": ref(sbox),
                   "adapter": ref(topfile), "proof": proof, "hierarchy": ref(Path(el["hierarchical_json"])), "elaboration": ref(d/"hierarchy/result.json")}
    require_text = checked(report["programs"]["15"]["emitted_rtl"]).read_text()
    if require_text.count("gm2(b3 ^ b0)") != 1:
        raise ValueError("Missing mutation target")
    corrupt = require_text.replace("gm2(b3 ^ b0)", "gm2(b3 ^ b1)")
    report["mutant"] = miter(out/"incorrect_mix_column", source, corrupt, True)
    invalid = [[{"op":"share_column_parity","column":4},{"op":"STOP"}],
               [{"op":"share_column_parity","column":1}]*2+[{"op":"STOP"}],
               [{"op":"share_column_parity","column":0}]]
    for script in invalid:
        try:
            emit(source,script)
        except ValueError:
            continue
        raise ValueError("Invalid typed edit accepted")
    if ref(code)["sha256"] != report["programs"]["0"]["emitted_rtl"]["sha256"] or read(checked(report["mutant"]))["status"]!="counterexample":
        raise ValueError("Unchanged parent or arithmetic mutation control failed")
    if len({v["emitted_rtl"]["sha256"] for v in report["programs"].values()}) != 16:
        raise ValueError("Duplicate emitted RTL")
    report.update(status="complete_before_candidate_synthesis", invalid_scripts_rejected=len(invalid))
    save(out/"result.json", report)
    print("15 distinct edits and the incumbent proved equivalent; wrong arithmetic rejected")
