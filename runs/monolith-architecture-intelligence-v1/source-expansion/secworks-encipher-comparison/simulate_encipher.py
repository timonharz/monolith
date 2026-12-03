"""Exercise the actual sequential designs on independently generated keys, ciphertexts and reset offsets."""
import argparse
import re
import shutil
from pathlib import Path
from aes_models import EDA, HERE, NAMES, PORTS, checked, execute, read, ref, save
from aes_reference import stimulus
from models import CELLS


def one(folder, side, design, vectors, mutate):
    folder.mkdir()
    top = design["top"]
    bench = folder / "bench.sv"
    bench.write_text((HERE / "block_bench.sv").read_text().replace("AES_TOP", top))
    shutil.copyfile(vectors, folder / "vectors.hex")
    files = [checked(s) for s in design["source_files"]] if side == "source" else [CELLS, checked(design["netlist"])]
    if mutate:
        mutant = folder / "changed.v"
        original = files[-1].read_text()
        if original.count("module " + top + "(") != 1:
            raise ValueError("Unexpected module boundary")
        mutant.write_text(original.replace("module "+top+"(", "module preserved(", 1) + f"\nmodule {top}({PORTS});\n"
            "wire [127:0] clean; preserved d(.ciphertext(clean),.*); "
            "assign ciphertext=clean ^ {127'd0,(rst_n && ready && round_o==11)}; endmodule\n")
        files[-1] = mutant
    build = execute([EDA / "iverilog", "-g2012", "-s", "bench", "-o", "sim.vvp", *files, bench], folder, "build.log", 60)
    run = execute([EDA / "vvp", "sim.vvp"], folder, "run.log", 90) if build["exit_code"] == 0 else None
    log = (folder / "run.log").read_text() if run else ""
    record = {"files": [ref(f) for f in files], "bench": ref(bench), "vectors": ref(folder / "vectors.hex"),
              "build": build, "run": run, "mutant": mutate, "status": "unresolved", "log": ref(folder / "run.log") if run else None}
    if mutate:
        if run and run["exit_code"] != 0 and "CIPHERTEXT_MISMATCH tag=0" in log:
            record["status"] = "counterexample"
    elif run and run["exit_code"] == 0 and "COMPLETE" in log:
        vectors_hex = vectors.read_text().splitlines()
        tx = []
        for i, (tag, edge, age, answer) in enumerate(re.findall(r"^RETURN (\d+) (\d+) (\d+) ([0-9a-f]{32})$", log, re.M)):
            idx = i % 160 if i < 161 else i-161
            expected_tag = i if i < 161 else 2000 + idx
            if int(tag) != expected_tag or answer != vectors_hex[idx][32:64]:
                raise ValueError("Scrambled request or wrong independent answer")
            tx.append({"tag": int(tag), "accept_edge": int(edge), "latency_cycles": int(age), "ciphertext": answer})
        canceled = [int(s) for s in re.findall(r"^CANCEL (\d+)$", log, re.M)]
        intervals = [y["accept_edge"] - x["accept_edge"] for x, y in zip(tx[:160], tx[1:161], strict=True)]
        if len(tx) != 213 or canceled != list(range(52)) or set(intervals) != {52} or {r["latency_cycles"] for r in tx} != {52}:
            raise ValueError("Wrong service or incomplete coverage")
        save(folder / "waveforms.json", {"transactions": tx, "intervals": intervals, "sampled_abort_offsets": canceled})
        record.update(status="passed", waveform=ref(folder / "waveforms.json"), latency_cycles=52,
                      initiation_interval_cycles=52, measured_intervals=len(intervals), sampled_aborts=len(canceled))
    save(folder / "result.json", record)
    return ref(folder / "result.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--side", required=True, choices=["source", "mapped"])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    parent = a.models.resolve() / "result.json"
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    vectors = out / "vectors.hex"
    details = stimulus(vectors)
    result = {"driver": ref(Path(__file__)), "oracle": ref(HERE / "aes_reference.py"), "template": ref(HERE / "block_bench.sv"),
              "models": ref(parent), "side": a.side, "inputs": details, "vectors": ref(vectors), "cases": {}}
    for n in NAMES:
        for mutant in (False, True):
            key = n + ("-mutant" if mutant else "")
            result["cases"][key] = one(out / key, a.side, read(parent)["designs"][n], vectors, mutant)
            print(key, read(checked(result["cases"][key]))["status"], flush=True)
    result["status"] = "passed" if all(read(checked(v))["status"] == ("counterexample" if k.endswith("mutant") else "passed")
                                       for k, v in result["cases"].items()) else "unresolved"
    save(out / "result.json", result)
