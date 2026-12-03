"""Reconcile both full AES transaction proofs with the exact operating-point netlists and independent ciphertexts."""
import argparse
import re
from pathlib import Path
from aes_models import HERE, LIB, NAMES, ORIGINAL, checked, read, ref, save, sources
from aes_reference import SBOX, encrypt
from encipher_protocol import certificate
from models import CELLS
from prove_encipher_steps import properties
from qualify_dividers import job_log, outputs, require, timing_facts, verify_refs


def formal(name, side, index, design):
    results, elapsed = {}, 0.0
    expected = properties()
    for mut in ("original", "output", "state"):
        pointer = index["blocks"][name + "-" + mut]
        path = checked(pointer)
        obj = read(path)
        verify_refs(obj)
        require(obj["status"] == "passed" and obj["model"] == design[side + "_model"] and
                obj["mutation"] == (None if mut == "original" else mut), "Wrong model or mutation")
        require(obj["coverage"]["directly_named"] == obj["coverage"]["flip_flops"] == 137, "Unaudited state bits")
        require(obj["gold"] == read(ORIGINAL / "result.json")["independent_oracle"], "Unbound S-box specification")
        require(set(obj["cases"]) == (set(expected) if mut == "original" else {"whiten_block"}), "Missing hardware transition")
        job_log(path.parent, obj["prepare"])
        for key, case in obj["cases"].items():
            log = job_log(path.parent, case["job"])
            script = checked(case["script"]).read_text()
            require("-set-init-def" in script and "-seq 2" in script and "-set-init-zero" not in script and
                    f"-prove {expected[key][0]} 1" in script, "Wrong certificate target")
            if mut == "original":
                require(expected[key][1] in script and case["status"] == "proved" and case["job"]["exit_code"] == 0
                        and "no model found: SUCCESS!" in log, "Unproved hardware target")
            else:
                require(case["status"] == "counterexample" and "model found: FAIL!" in log and
                        "$enddefinitions" in checked(case["witness"]).read_text(), "Missing gate mutation witness")
            elapsed += case["job"]["elapsed_seconds"]
        results[mut] = pointer
    return results, elapsed


def waveform(name, design, src, mapped):
    verified, seconds, traces = {}, {}, []
    require(src["vectors"]["sha256"] == mapped["vectors"]["sha256"] and src["inputs"] == mapped["inputs"], "Different stimulus")
    vectors = checked(src["vectors"]).read_text().splitlines()
    require(len(vectors) == 160 and src["inputs"]["standard_blocks"] == 128 and src["inputs"]["arbitrary_round_key_blocks"] == 32,
            "Incomplete frozen workload")
    answers = []
    for line in vectors:
        words = [bytes.fromhex(line[i:i+32]) for i in range(0, len(line), 32)]
        require(len(words) == 13 and encrypt(words[0], words[2:]) == words[1], "Different submitted AES reference")
        answers.append(words[1].hex())
    for side, index in (("source", src), ("mapped", mapped)):
        for mut in (False, True):
            tag = name + ("-mutant" if mut else "")
            file = checked(index["cases"][tag])
            record = read(file)
            verify_refs(record)
            require(record["mutant"] == mut and record["build"]["exit_code"] == 0 and
                    record["vectors"]["sha256"] == index["vectors"]["sha256"], "Wrong simulation inputs")
            job_log(file.parent, record["build"])
            log = job_log(file.parent, record["run"])
            verified[side + ("_mutant" if mut else "")] = index["cases"][tag]
            seconds[side + ("_mutant" if mut else "")] = record["build"]["elapsed_seconds"] + record["run"]["elapsed_seconds"]
            if mut:
                require(record["status"] == "counterexample" and record["run"]["exit_code"] != 0 and
                        "CIPHERTEXT_MISMATCH tag=0" in log, "Missing completed-block mutation counterexample")
                continue
            require(record["files"] == (design["source_files"] if side == "source" else [ref(CELLS), design["netlist"]])
                    and record["status"] == "passed" and record["run"]["exit_code"] == 0, "Wrong simulated hardware")
            wave = read(checked(record["waveform"]))
            returns = re.findall(r"^RETURN (\d+) (\d+) (\d+) ([0-9a-f]{32})$", log, re.M)
            require(len(returns) == len(wave["transactions"]) == 213 and "COMPLETE" in log, "Incomplete responses")
            require([int(i) for i in re.findall(r"^CANCEL (\d+)$", log, re.M)] == list(range(52)) ==
                    wave["sampled_abort_offsets"], "Missing abort or recovery")
            for i, ((tag, edge, age, answer), t) in enumerate(zip(returns, wave["transactions"], strict=True)):
                require(int(tag) == (i if i < 161 else 2000+i-161) and t == dict(tag=int(tag), accept_edge=int(edge),
                        latency_cycles=52, ciphertext=answer) and int(age) == 52 and answer == answers[i % 160 if i < 161 else i-161],
                        "Incorrect ordered ciphertext or latency")
            tx = wave["transactions"]
            require(wave["intervals"] == [b["accept_edge"]-a["accept_edge"] for a,b in zip(tx[:160], tx[1:161], strict=True)] ==
                    [52]*160, "Incorrect initiation interval")
            traces.append(record["waveform"])
    require(traces[0]["sha256"] == traces[1]["sha256"], "Source and mapped traces differ")
    return verified, seconds, traces[1]


def qualify(paths):
    model, source, maps, mapped, sruns, mruns = (read(p) for p in paths)
    pointers = dict(zip(("models", "source", "maps", "mapped", "source_sim", "mapped_sim"), map(ref, paths), strict=True))
    require(all(obj["status"] == s for obj, s in zip((model, source, maps, mapped, sruns, mruns),
            ("passed_source_intake", "passed", "measured", "passed", "passed", "passed"), strict=True)), "Unresolved AES stage")
    require(source["models"] == sruns["models"] == maps["models"] == pointers["models"] and
            mapped["models"] == mruns["models"] == pointers["maps"] and maps["source_proof"] == pointers["source"] and
            maps["source_simulation"] == pointers["source_sim"], "Mixed AES runs")
    for obj in (model, source, maps, mapped, sruns, mruns):
        verify_refs(obj)
    pins = sources()
    require(read(checked(model["pins"])) == pins, "Different upstream checkout")
    basis = read(ORIGINAL / "result.json")
    table = [int(s, 16) for s in checked(basis["oracle_table"]).read_text().splitlines()]
    literal = {int(k,16): int(v,16) for k,v in re.findall(r"8'h(..): substitute = 8'h(..);", checked(basis["independent_oracle"]).read_text())}
    require(tuple(table) == SBOX and literal == dict(enumerate(SBOX)), "S-box table differs from finite-field definition")
    result = {"status": "qualified", "driver": ref(Path(__file__)), "contract": model["contract"], "pins": model["pins"],
              "library": ref(LIB), "evidence": pointers, "schedule_driver": ref(HERE / "encipher_protocol.py"),
              "oracle": sruns["oracle"], "vectors": sruns["vectors"], "controller": certificate(), "designs": {}}
    for name in NAMES:
        d = maps["designs"][name]
        require(d["source_files"] == pins[name]["rtl"] + [d["adapter"]] and all(d[k] == v for k,v in model["designs"][name].items()),
                "Unknown AES source or adapter")
        el, sy, area = (read(checked(d[k])) for k in ("elaboration", "synthesis", "area"))
        for run, deps in ((el, d["source_files"]), (sy, d["source_files"]+[ref(LIB)])):
            outputs(run)
            require(run["status"] == "complete" and run["specification"]["source"]["dependency_sha256"] ==
                    {str(checked(f)): f["sha256"] for f in deps}, "EDA source closure differs")
        require(ref(Path(el["hierarchical_json"])) == d["hierarchy"] and sy["output_sha256"]["mapped.v"] == d["raw"]["sha256"],
                "Wrong synthesis or graph")
        net = d["raw"]
        for track in d["repairs"]:
            rep, eq = read(checked(track["repair"])), read(checked(track["equivalence"]))
            require(rep["input_netlist_sha256"] == net["sha256"] and rep["output_netlist_sha256"] == track["output"]["sha256"]
                    and rep["timing_constraints_modified"] is False and rep["protocol"].endswith("-v2") and eq["status"] == "pass",
                    "Unverified timing repair")
            net = track["output"]
        require(net == d["netlist"] == area["final_netlist"] and area["liberty"] == ref(LIB), "Different timing/area netlist")
        verify_refs(area)
        raw_area = read(checked(area["statistics"]))["modules"]["\\"+d["top"]]
        require(raw_area["area"] == area["area"] and raw_area["num_cells_by_type"] == area["cell_counts_by_type"], "Incorrect area")
        tt, policy = timing_facts(d, d["timing"], True)
        for side in ("source", "mapped"):
            folder = checked(d[side + "_model"]).parent
            job_log(folder, read(folder / "build.json"))
            if side == "mapped":
                script = (folder / "binary.ys").read_text()
                require(str(checked(net)) in script and str(LIB) in script, "Different formal netlist or library")
        srcp, sec1 = formal(name, "source", source, d)
        mapp, sec2 = formal(name, "mapped", mapped, d)
        sims, runtimes, wave = waveform(name, d, sruns, mruns)
        operating = tt["operating_period_ns"]
        result["designs"][name] = {**d, "area_metrics": {k: area[k] for k in ("area", "cells", "flip_flops", "cell_counts_by_type")},
            "timing_metrics": tt, "timing_policy": policy, "source_cases": srcp, "mapped_cases": mapp, "simulations": sims,
            "waveform": wave, "metrics": {"mapped_area_library_units_after_buffer_repair": area["area"],
                "minimum_period_ns": tt["estimated_min_period_ns"], "operating_period_ns": operating, "mean_latency_cycles": 52,
                "mean_latency_ns": 52*operating, "mean_initiation_interval_cycles": 52,
                "mean_sustained_operations_per_second": 1e9/(52*operating), "power_watts": None},
            "evaluation_runtime_seconds": {"elaboration": el["elapsed_seconds"], "synthesis": sy["elapsed_seconds"],
                "final_sta": read(checked(d["timing"]))["elapsed_seconds"], "area_recount": area["job"]["elapsed_seconds"],
                "source_sat_with_mutants": sec1, "mapped_sat_with_mutants": sec2, "simulation_build_and_run": runtimes}}
    require(result["designs"]["rom"]["timing_policy"] == result["designs"]["cmt"]["timing_policy"], "Different timing policy")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("models", "source", "maps", "mapped", "source-sim", "mapped-sim", "out"):
        p.add_argument("--"+k, type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    result = qualify([d.resolve() / "result.json" for d in (a.models, a.source, a.maps, a.mapped, a.source_sim, a.mapped_sim)])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    save(a.out, result)
    print(result["status"], {n: d["metrics"] for n,d in result["designs"].items()})
