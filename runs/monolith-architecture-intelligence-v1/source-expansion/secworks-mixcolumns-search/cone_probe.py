"""Measure input collisions and bit-level circuit observability using only formally bound source functions."""
import argparse
import copy
import hashlib
import json
import random
from collections import Counter
from functools import lru_cache
from pathlib import Path

from prepare_menu import EDA, HERE, checked, execute, read, ref, save


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",",":")).encode()).hexdigest()


def cones(module, width):
    drivers, leaves = {}, set()
    for port in module["ports"].values():
        if port["direction"] == "input":
            leaves.update(port["bits"])
    outputs = module["ports"]["data"]["bits"]
    if not width or len(outputs)%width:
        raise ValueError("Output group width mismatch")
    for cell in module["cells"].values():
        outs = [b for pin,v in cell["connections"].items() if cell["port_directions"][pin] == "output" for b in v]
        inputs = [b for pin,v in sorted(cell["connections"].items()) if cell["port_directions"][pin] == "input" for b in v]
        if len(outs) != 1 or outs[0] in drivers or not cell["type"].startswith("$_") or "FF" in cell["type"]:
            raise ValueError("Expected a single-driver combinational gate")
        drivers[outs[0]] = (cell["type"],inputs)
    @lru_cache(maxsize=None)
    def trace(bit):
        if bit in leaves or bit in ("0","1"):
            return frozenset(), frozenset([bit]) if bit in leaves else frozenset(), 0
        if bit not in drivers:
            raise ValueError("Unbound net or unsupported unknown bit")
        children = [trace(b) for b in drivers[bit][1]]
        return (frozenset({bit}).union(*(x[0] for x in children)),
                frozenset().union(*(x[1] for x in children)), 1+max(x[2] for x in children))
    result = []
    for start in range(0,len(outputs),width):
        terms = [trace(b) for b in outputs[start:start+width]]
        gates = set().union(*(t[0] for t in terms))
        use = Counter(b for t in terms for b in t[0])
        result.append({"gates_by_type":dict(sorted(Counter(drivers[b][0] for b in gates).items())),
                       "gate_counts_per_bit": [len(t[0]) for t in terms],
                       "depths_per_bit":[t[2] for t in terms],"input_bits_per_bit":[len(t[1]) for t in terms],
                       "gates_reaching_multiple_outputs":sum(n>1 for n in use.values())})
    return result


def renamed(module):
    result = copy.deepcopy(module)
    buses = [port["bits"] for port in result["ports"].values()]
    buses.extend(bus for cell in result["cells"].values() for bus in cell["connections"].values())
    old = sorted({v for bus in buses for v in bus if isinstance(v,int)})
    new = list(range(10000,10000+len(old)))
    random.Random(20261203).shuffle(new)
    mapping = dict(zip(old,new,strict=True))
    for bus in buses:
        bus[:] = [mapping.get(v,v) for v in bus]
    result["cells"] = {f"renamed_{i}":c for i,c in enumerate(reversed(list(result["cells"].values())))}
    return result


def main(source, sealed, out):
    menu = read(source)
    s = read(sealed)
    if s["source_menu"] != ref(source):
        raise ValueError("Source menu and training input provenance disagree")
    out.mkdir(parents=True,exist_ok=False)
    records = {}
    for key,p in sorted(menu["programs"].items(),key=lambda it:int(it[0])):
        d = out/f"mask-{int(key):02d}"
        d.mkdir()
        proof = read(checked(p["proof"]))
        if proof["status"] != "proved" or proof["intentional_corruption"]:
            raise ValueError("Untested function")
        miter = checked(proof["miter"])
        script = d/"source-gates.ys"
        script.write_text(f'read_verilog -sv "{miter}"\nhierarchy -check -top edited\nproc\nflatten\nopt\ntechmap\nopt\ncheck -assert\nwrite_json gates.json\n')
        job = execute([EDA/"yosys","-s",script.name],d,"elaborate.log",30)
        if job["exit_code"] != 0:
            raise RuntimeError(d/"elaborate.log")
        module = read(d/"gates.json")["modules"]["edited"]
        counts = cones(module,32)
        if cones(renamed(module),32) != counts:
            raise ValueError("Generated identifiers leaked into the structural features")
        records[key] = {"program":p["program"],"rtl":p["emitted_rtl"],"proof":p["proof"],"source_function":proof["miter"],
            "gate_json":ref(d/"gates.json"), "script":ref(script),"elaboration":job, "ordered_word_cones_lsb_first":counts,
            "descriptor_sha256":digest(counts),"frozen_encoder_input":s["candidates"][key]["input_tensor_sha256"],
            "operator_counts":s["candidates"][key]["operators"]}
    def classes(key):
        mapping = {}
        for mask,row in records.items():
            mapping.setdefault(digest(row[key]),[]).append(int(mask))
        return sorted(mapping.values(), key=lambda v:v[0])
    words = records["0"]["ordered_word_cones_lsb_first"]
    recovered = {}
    for key,row in records.items():
        changed = [3-i for i,(l,r) in enumerate(zip(words,row["ordered_word_cones_lsb_first"],strict=True)) if l!=r]
        recovered[key] = sum(1<<c for c in changed)
    save(out/"result.json", {"driver":ref(Path(__file__)), "status":"measured_source_observability",
        "source_menu":ref(source),"sealed_input_audit":ref(sealed), "physical_labels_read":0, "optimizer_updates":0,
        "model_input_groups":classes("frozen_encoder_input"),"operator_groups":classes("operator_counts"),
        "ordered_cone_groups":classes("descriptor_sha256"),"recovered_column_masks":recovered,
        "matching_masks":sum(int(k)==v for k,v in recovered.items()),"rename_controls":len(records), "records":records})
    print("input classes",*[len(classes(k)) for k in ("frozen_encoder_input","operator_counts","descriptor_sha256")],
          "recovered",sum(int(k)==v for k,v in recovered.items()),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("source","seal","out"):
        p.add_argument("--"+arg,type=Path,required=True)
    a = p.parse_args()
    main(a.source.resolve(),a.seal.resolve(),a.out.resolve())
