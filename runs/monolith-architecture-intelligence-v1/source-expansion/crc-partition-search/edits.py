"""Emit a typed split of the pinned CRC update and certify its full source recurrence."""
import argparse
import itertools
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "crc32-source-comparison"))
from campaign import EDA, FILES, PIN, ROOT, SRC, affine_check, checked, execute, mapped_sim, proof_ir, ref, samples, save

STYLES = ("LOOP", "REDUCTION")
DOMAIN = tuple(itertools.product(range(1, 8), STYLES, STYLES))
FIXED_WRAPPER = """module crc_split(input clk,rst,input [7:0] data_in,input data_in_valid,output [31:0] crc_out);
crc_partition_update impl(.clk(clk),.rst(rst),.data_in(data_in),.data_in_valid(data_in_valid),.crc_out(crc_out));
endmodule
"""


def key(choice):
    k, low, high = choice
    return f"{k}-{low.lower()}-{high.lower()}"


def emit(choice):
    if choice not in DOMAIN or type(choice[0]) is not int:
        raise ValueError(f"Illegal byte partition {choice}")
    split, low, high = choice
    return [{"op": "split_byte_update", "after_lsb_bits": split},
            {"op": "set_xor_style", "stage": 0, "style": low},
            {"op": "set_xor_style", "stage": 1, "style": high}, {"op": "stop"}]


def render(program, source, mutate=False):
    if not isinstance(program, list) or len(program) != 4:
        raise ValueError("A CRC split requires a complete four-operation script")
    choice = (program[0].get("after_lsb_bits"), program[1].get("style"), program[2].get("style"))
    if emit(choice) != program:
        raise ValueError("Invalid CRC edit ordering or arguments")
    split, low, high = choice
    marker = re.compile(r"^lfsr #\(\n.*?^\);\n", flags=re.MULTILINE | re.DOTALL)
    if len(list(marker.finditer(source))) != 1 or source.count("module lfsr_crc #") != 1:
        raise ValueError("Pinned CRC source no longer has the expected single update instance")
    stage_inputs = [(split, f"data_in[{split-1}:0]", "state_reg", "partial_state", low),
                    (8-split, f"data_in[7:{split}]", "partial_state", "lfsr_state", high)]
    if mutate:
        if split != 4:
            raise ValueError("Reachable order mutation uses two complete nibbles")
        stage_inputs[0] = (4, "data_in[7:4]", "state_reg", "partial_state", low)
        stage_inputs[1] = (4, "data_in[3:0]", "partial_state", "lfsr_state", high)
    stages = ["wire [LFSR_WIDTH-1:0] partial_state;"]
    for i, (n, data, prev, nxt, style) in enumerate(stage_inputs):
        stages.append(f"""lfsr #(
    .LFSR_WIDTH(LFSR_WIDTH), .LFSR_POLY(LFSR_POLY), .LFSR_CONFIG(LFSR_CONFIG),
    .LFSR_FEED_FORWARD(0), .REVERSE(REVERSE), .DATA_WIDTH({n}), .STYLE("{style}")
) update_{i} (.data_in({data}), .state_in({prev}), .data_out(), .state_out({nxt}));
""")
    return marker.sub(lambda _: "\n".join(stages), source).replace("module lfsr_crc #", "module crc_partition_update #", 1)


def generate(folder, choice, original, mutate=False):
    folder.mkdir()
    program = emit(choice)
    rtl = folder / "crc_partition_update.v"
    rtl.write_text(render(program, original.read_text(), mutate))
    wrap = folder / "crc_split.v"
    wrap.write_text(FIXED_WRAPPER)
    return [FILES[0], rtl, wrap], program


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    pinned = HERE.parent / "crc32-qualification-v4/source-pins.json"
    pins = json.loads(pinned.read_text())
    if pins["commit"] != PIN or [checked(x) for x in pins["source_files"]] != FILES:
        raise ValueError("CRC source no longer matches original admitted bytes")
    report = {"driver": ref(Path(__file__)), "protocol": ref(HERE / "protocol.md"), "pins": ref(pinned),
              "candidates": {}, "native_synthesis_or_performance_evaluations": 0, "ranking_or_optimizer_updates": 0}
    for choice in DOMAIN:
        folder = out / key(choice)
        files, program = generate(folder, choice, FILES[1])
        proofdir = folder / "source-proof"
        proofdir.mkdir()
        ir, model_build = proof_ir(proofdir, files, "crc_split", False)
        exact = affine_check(ir)
        if exact["status"] != "proved" or len(exact["modes"]) != 4:
            raise ValueError(f"Unproven source partition {choice}")
        proof = {"status": "proved", "program": program, "sources": [ref(f) for f in files], "model_build": model_build,
                 "binary_ir": ref(proofdir / "binary.json"), "algebraic_certificate": exact}
        save(folder / "result.json", proof)
        report["candidates"][key(choice)] = ref(folder / "result.json")
        save(out / "result.json", report)
    probe_choice = (4, "LOOP", "REDUCTION")
    samples(out)
    valid_folder = out / key(probe_choice)
    valid = json.loads((valid_folder / "result.json").read_text())
    report["source_workload"] = mapped_sim(valid_folder, "crc_split", [checked(f) for f in valid["sources"]],
                                          out / "vectors.hex", "correct_order")
    corrupt = out / "swapped-order-negative-control"
    files, _ = generate(corrupt, probe_choice, FILES[1], mutate=True)
    ir, prep = proof_ir(corrupt, files, "crc_split", False)
    try:
        affine_check(ir)
    except AssertionError:
        negative = "rejected"
    else:
        raise ValueError("Accepted reversed nibble order")
    sim = mapped_sim(corrupt, "crc_split", files, out / "vectors.hex", "reversed_order", mutant=True)
    report.update(status="complete_source_only", swapped_order={"algebraic_check": negative, "model": prep,
                  "sources": [ref(f) for f in files], "simulation": sim})
    save(out / "result.json", report)
    print(len(report["candidates"]), "source partitions proved; reversed nibble order rejected")


if __name__ == "__main__":
    main()
