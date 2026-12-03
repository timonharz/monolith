"""Reproduce the two native Secworks encipher datapaths, their upstream known vectors and their source models."""
import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rv32-divider-equivalence"))
from models import EDA, LIB, ROOT, checked, execute, read, ref, save
from monolith.real_eda import elaborate_rtl

ORIGINAL = HERE.parent / "secworks-aes-sbox-pair-v1/source-proof-v1"
NAMES = ("rom", "cmt")
PORTS = "input clk,rst_n,start,input [127:0] plaintext,round_key,output [3:0] round_o,output ready,output [127:0] ciphertext"


def sources():
    legacy = read(ORIGINAL / "source-pins.json")
    manifest = ROOT / "runs/monolith-real-1/sources/manifest.json"
    master = next(s for s in read(manifest)["sources"] if s["source_id"] == "aes")
    result = {}
    for name in NAMES:
        p = legacy["candidates"][name]
        base = checked(p["rtl"]).parents[2]
        files = [base / "src/rtl/aes_encipher_block.v", checked(p["rtl"]), base / "src/tb/tb_aes_encipher_block.v"]
        if name == "rom":
            if master["commit"] != p["commit"]:
                raise ValueError("Wrong mainline revision")
            for f in files:
                record = next(v for v in master["source_files"] if v["relative_path"] == str(f.relative_to(base)))
                if checked(record) != f:
                    raise ValueError("Wrong archived file")
        else:
            for f in files + [checked(p["license"])]:
                data = subprocess.check_output(["git", "-C", base, "show", p["commit"] + ":" + str(f.relative_to(base))])
                if hashlib.sha256(data).hexdigest() != ref(f)["sha256"]:
                    raise ValueError(f"Wrong alternative branch file {f}")
        result[name] = {"repository": legacy["repository"], "commit": p["commit"], "license_spdx": legacy["license_spdx"],
                        "license": p["license"], "rtl": [ref(f) for f in files[:2]], "upstream_testbench": ref(files[2])}
    return result


def binary(folder, files, top, physical=False):
    folder.mkdir()
    if physical:
        frontend = f'read_liberty -ignore_miss_func "{LIB}"\nread_verilog "{files[0]}"'
    else:
        (folder / "sources.f").write_text("".join(json.dumps(s) + "\n" for s in ["--top", top, *map(str, files)]))
        frontend = "read_slang -F sources.f"
    script = folder / "binary.ys"
    script.write_text(frontend + f"\nhierarchy -check -top {top}\nproc\nflatten\nopt\nmemory\nopt\ntechmap\nopt\ndffunmap\nopt_clean\ncheck -assert\nwrite_json binary.json\n")
    job = execute([EDA / "yosys", "-s", script.name], folder, "build.log", 60)
    if job["status"] != "finished":
        raise RuntimeError(folder / "build.log")
    save(folder / "build.json", job)
    return ref(folder / "binary.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    out = p.parse_args().out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    pins = sources()
    save(out / "pins.json", pins)
    report = {"driver": ref(Path(__file__)), "pins": ref(out / "pins.json"), "contract": ref(HERE / "contract.md"), "designs": {}}
    for name, info in pins.items():
        d = out / name
        d.mkdir()
        rtl = list(map(checked, info["rtl"]))
        tb = checked(info["upstream_testbench"])
        build = execute([EDA / "iverilog", "-g2012", "-s", "tb_aes_encipher_block", "-o", "native.vvp", *rtl, tb], d, "build.log", 45)
        run = execute([EDA / "vvp", "native.vvp"], d, "upstream.log", 30) if build["exit_code"] == 0 else None
        if not run or run["exit_code"] != 0 or not re.search(r"All\s+0*8 test cases completed successfully", (d / "upstream.log").read_text()):
            raise RuntimeError(d / "upstream.log")
        top = "secworks_aes128_" + name
        adapter = d / "interface.sv"
        adapter.write_text(f"module {top}({PORTS});\nwire [31:0] sw,sub;\n"
            "aes_sbox box(.sboxw(sw),.new_sboxw(sub));\n"
            "aes_encipher_block impl(.clk(clk),.reset_n(rst_n),.next(start),.keylen(1'b0),.block(plaintext),"
            ".round_key(round_key),.round(round_o),.sboxw(sw),.new_sboxw(sub),.new_block(ciphertext),.ready(ready));\nendmodule\n")
        files = rtl + [adapter]
        el = elaborate_rtl(files, top, d / "hierarchy", frontend="slang", tool_root=EDA.parent, timeout=60)
        if el["status"] != "complete":
            raise RuntimeError(d / "hierarchy")
        report["designs"][name] = {"top": top, "source_files": [ref(f) for f in files], "adapter": ref(adapter),
            "hierarchy": ref(Path(el["hierarchical_json"])), "elaboration": ref(d / "hierarchy/result.json"),
            "source_model": binary(d / "source", files, top), "upstream": {"build": build, "run": run, "log": ref(d / "upstream.log"),
            "aes128_known_blocks": 4, "aes256_known_blocks": 4}}
    report["status"] = "passed_source_intake"
    save(out / "result.json", report)
    print(report["status"], {n: d["top"] for n, d in report["designs"].items()})


if __name__ == "__main__":
    main()
