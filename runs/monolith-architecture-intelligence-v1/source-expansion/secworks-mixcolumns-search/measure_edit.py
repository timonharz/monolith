"""Verify an already charged AES program from emitted RTL through the final timed gates."""
import argparse
import json
import time
import traceback
from pathlib import Path

from prepare_menu import HERE, checked, emit, read, ref, save
from aes_models import EDA, LIB, binary
from encipher_protocol import certificate
from map_timing import characterize, prove_postmap_equivalence, stat
from prove_encipher_steps import evaluate
from qualify_dividers import job_log, outputs, require, timing_facts, verify_refs
from qualify_encipher import formal, waveform
from simulate_encipher import one
from monolith.architecture_eda import synthesize_architecture
from monolith.nangate45_capacitance_repair import repair_netlist


class Unqualified(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def prove_and_simulate(side, folder, design, simulation, progress):
    proofs, cases = {}, {}
    for mut in (None, "output", "state"):
        tag = mut or "original"
        pointer = evaluate(folder/f"{side}-{tag}", design, "rom", side, mut)
        proofs["rom-"+tag] = pointer
        progress[side+"_proofs"] = proofs
        proof = read(checked(pointer))
        if proof["status"] != "passed":
            states = {c["status"] for c in proof["cases"].values()}
            if mut:
                status = "negative_control_unresolved"
            elif "counterexample" in states:
                status = "formal_counterexample"
            else:
                status = "formal_timeout" if "timeout" in states else "formal_unresolved"
            raise Unqualified(status, str(pointer["path"]))
    formal("rom", side, {"blocks": proofs}, design)
    for mutant in (False, True):
        tag = "rom-mutant" if mutant else "rom"
        pointer = one(folder/f"{side}-sim-{tag}", side, design, checked(simulation["vectors"]), mutant)
        cases[tag] = pointer
        progress[side+"_simulations"] = cases
        if read(checked(pointer))["status"] != ("counterexample" if mutant else "passed"):
            raise Unqualified("simulation_unresolved", str(pointer["path"]))
    return {"cases": cases, "inputs": simulation["inputs"], "vectors": simulation["vectors"]}


def map_design(folder, design):
    top = design["top"]
    sources = list(map(checked, design["source_files"]))
    synthesis = synthesize_architecture(sources, top, folder/"synthesis", frontend="slang", liberty=LIB,
        tool_root=EDA.parent, driving_cell="BUF_X1", output_load_ff=5.0, timeout=100, resume=False)
    design["synthesis"] = ref(folder/"synthesis/result.json")
    if synthesis["status"] != "complete":
        raise Unqualified("synthesis_unresolved", str(design["synthesis"]["path"]))
    outputs(synthesis)
    require(synthesis["specification"]["source"]["dependency_sha256"] ==
            {str(f):ref(f)["sha256"] for f in sources+[LIB]}, "Mapping source closure differs")
    net = Path(synthesis["mapped_verilog"])
    design["raw"] = ref(net)
    require(design["raw"]["sha256"] == synthesis["output_sha256"]["mapped.v"], "Wrong raw map")
    timing = characterize(net, top, folder/"sta-raw", True)
    design["initial_timing"] = ref(folder/"sta-raw/result.json")
    design["repairs"] = []
    for i in range(1,5):
        if timing["measurement_status"] != "design_rule_violations":
            break
        repaired = folder/f"repair-{i}/final.v"
        repair_netlist(net, Path(timing["log_path"]), repaired, max_loads_per_buffer=3, declare_before_use=True)
        eq = prove_postmap_equivalence(net, repaired, LIB, top, repaired.parent/"equivalence", timeout=60)
        repair = ref(repaired.with_suffix(".v.repair.json"))
        detail = read(checked(repair))
        require(detail["protocol"].endswith("-v2") and detail["timing_constraints_modified"] is False
                and detail["input_netlist_sha256"] == ref(net)["sha256"]
                and detail["output_netlist_sha256"] == ref(repaired)["sha256"], "Unexpected repair provenance")
        entry = {"input": ref(net), "output": ref(repaired), "repair": repair,
                 "equivalence": ref(repaired.parent/"equivalence/result.json"), "status": eq["status"]}
        design["repairs"].append(entry)
        if eq["status"] != "pass":
            raise Unqualified("repair_equivalence_unresolved", str(entry["equivalence"]["path"]))
        net = repaired
        timing = characterize(net, top, folder/f"sta-repair-{i}", True)
        entry["timing"] = ref(Path(timing["run_dir"])/"result.json")
    design["netlist"] = ref(net)
    design["timing"] = ref(Path(timing["run_dir"])/"result.json")
    design["area"] = stat(net, top, folder/"area")
    design["mapped_model"] = binary(folder/"mapped-binary", [net], top, True)
    return timing


def measure(mask, folder, seal_file, request_file):
    seal = read(seal_file)
    request = read(request_file)
    require(request["seal"] == ref(seal_file) and any(p["mask"] == mask for p in request["proposals"]),
            "Physical evaluation lacks a prior proposal")
    folder.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    design = {}
    rec = {"mask": mask, "driver": ref(Path(__file__)), "request": ref(request_file), "seal": ref(seal_file),
           "legal": False, "correct": False, "qualified": False, "metrics": None, "design": design}
    try:
        source = read(checked(seal["source_menu"]))
        item = source["programs"][str(mask)]
        parent_info = read(checked(source["parent"]))
        parent = parent_info["designs"]["rom"]
        simulation = read(checked(parent_info["evidence"]["source_sim"]))
        rec["parent"] = source["parent"]
        rec["program"] = item["program"]
        rec["graph"] = seal["candidates"][str(mask)]["graph"]
        canonical = emit(checked(parent["source_files"][0]).read_text(), item["program"])
        require(mask in range(1,16) and canonical == checked(item["emitted_rtl"]).read_text() and
                read(checked(item["proof"]))["status"] == "proved" and parent["source_files"][1:] == [item["sbox"],item["adapter"]],
                "Different emitted hardware from the scored proposal")
        design.update(top=parent["top"], source_files=[item["emitted_rtl"],item["sbox"],item["adapter"]],
                      hierarchy=item["hierarchy"], elaboration=item["elaboration"], mixcolumns_proof=item["proof"])
        el = read(checked(design["elaboration"]))
        outputs(el)
        require(ref(Path(el["hierarchical_json"])) == design["hierarchy"] and el["specification"]["source"]["dependency_sha256"] ==
                {str(checked(f)): f["sha256"] for f in design["source_files"]}, "Edited hierarchy closure differs")
        rec["legal"] = True
        rec["controller"] = parent_info["controller"]
        require(json.loads(json.dumps(certificate())) == rec["controller"] and simulation["vectors"] == parent_info["vectors"],
                "Different transaction or simulation contract")
        design["source_model"] = binary(folder/"source-binary", list(map(checked, design["source_files"])), design["top"])
        src = prove_and_simulate("source", folder, design, simulation, rec)
        timing = map_design(folder, design)
        gate = prove_and_simulate("mapped", folder, design, simulation, rec)
        sims, seconds, trace = waveform("rom", design, src, gate)
        rec.update(correct=True, simulations=sims, simulation_seconds=seconds, verified_waveform=trace)
        for side in ("source","mapped"):
            where = checked(design[side+"_model"]).parent
            job_log(where, read(where/"build.json"))
        require(str(checked(design["netlist"])) in (folder/"mapped-binary/binary.ys").read_text(), "Proof consumed a different netlist")
        if timing["measurement_status"] != "measured":
            raise Unqualified("timing_"+timing["measurement_status"], design["timing"]["path"])
        metrics, policy = timing_facts(design, design["timing"], True)
        require(policy == parent["timing_policy"], "Operating constraints differ from the incumbent")
        area = read(checked(design["area"]))
        verify_refs(area)
        stat_values = read(checked(area["statistics"]))["modules"]["\\"+design["top"]]
        require(area["area"] == stat_values["area"] and area["final_netlist"] == design["netlist"] and area["liberty"] == ref(LIB),
                "Area and timing identify different gates")
        period = metrics["operating_period_ns"]
        latency, ii = rec["controller"]["latency_including_accept_cycles"], rec["controller"]["minimum_initiation_interval_cycles"]
        rec.update(status="qualified", qualified=True, metrics={"area":area["area"],"cells":area["cells"],"flip_flops":area["flip_flops"],
            "estimated_min_period_ns":metrics["estimated_min_period_ns"], "operating_period_ns":period,
            "hold_slack_ns":metrics["verified_hold_slack_ns"], "setup_slack_ns":metrics["verified_setup_slack_ns"],
            "latency_cycles":latency,"initiation_interval_cycles":ii,"latency_ns":period*latency,
            "blocks_per_second":1e9/(period*ii),"power_watts":None})
    except Unqualified as exc:
        rec.update(status=exc.status, reason=str(exc))
    except Exception as exc:
        rec.update(status="evaluator_error", reason=str(exc), traceback=traceback.format_exc())
    rec["elapsed_seconds"] = time.perf_counter()-start
    save(folder/"result.json", rec)
    print(mask, rec["status"], rec["metrics"], rec.get("reason",""), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mask", type=int, required=True)
    for arg in ("out", "seal", "request"):
        p.add_argument("--"+arg, type=Path, required=True)
    a = p.parse_args()
    measure(a.mask, a.out.resolve(), a.seal.resolve(), a.request.resolve())
