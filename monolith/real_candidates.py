"""Generate local edits of authentic RTL and validate them with independent EDA.

The neural model proposes edits; it never supplies correctness or PPA labels.
Every raw proposal consumes the declared proposal budget, including no-ops and
duplicates. These experiments concern local circuit edits, not new processors.
"""
from __future__ import annotations

from collections import Counter
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import time


CANDIDATE_VERSION = "monolith-real-candidates-v1"
METHODS = ("trained", "untrained", "frequency", "random")
# Each group has the same RTLIL port/parameter interface. Arithmetic, bitwise
# and comparison operators are separate to keep the edit grammar inspectable.
TYPE_GROUPS = (
    ("$and", "$or", "$xor", "$xnor"),
    ("$add", "$sub"),
    ("$not", "$pos", "$neg"),
    ("$eq", "$ne"),
    ("$lt", "$le", "$gt", "$ge"),
    ("$_AND_", "$_OR_", "$_XOR_", "$_XNOR_", "$_NAND_", "$_NOR_"),
    ("$_NOT_", "$_BUF_"),
)


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _load(value):
    return json.loads(Path(value).read_text()) if isinstance(value, (str, Path)) else copy.deepcopy(value)


def _seed(seed, *namespace) -> int:
    return int(_digest([seed, *namespace])[:8], 16)


def compatible_types(cell_type: str, vocabulary=None) -> list[str]:
    choices = next((list(group) for group in TYPE_GROUPS if cell_type in group), [])
    return [value for value in choices if vocabulary is None or value in vocabulary]


def circuit_digest(netlist: dict) -> str:
    """Hash circuit content, excluding source locations and metadata names.

    Names and port ordering remain significant here. We never perform renaming
    proposals, and this hash is not advertised as a graph-isomorphism result.
    """
    modules = {}
    for name, module in netlist.get("modules", {}).items():
        modules[name] = {key: copy.deepcopy(module.get(key, {})) for key in ("ports", "memories")}
        modules[name]["cells"] = {cell_name: {key: copy.deepcopy(cell.get(key, {}))
                                             for key in ("type", "parameters", "port_directions", "connections")}
                                 for cell_name, cell in module.get("cells", {}).items()}
    return _digest(modules)


def edit_actions(netlist: dict, view: dict, vocabulary=None) -> list[dict]:
    """Inspect bounded edit sites. No simulator or target labels are consulted."""
    module = netlist.get("modules", {}).get(view.get("source_module"), {})
    cells = module.get("cells", {})
    actions = []
    for node in view.get("nodes", []):
        name = node.get("source_cell")
        if name not in cells:
            continue
        cell = cells[name]
        if node.get("cell_type") != cell.get("type"):
            continue
        choices = compatible_types(cell["type"], vocabulary)
        if len(choices) >= 2:
            actions.append({"kind": "cell_type", "node_id": node["id"], "cell": name, "choices": choices})
        directions = cell.get("port_directions", {})
        for port, bits in sorted(cell.get("connections", {}).items()):
            if directions.get(port) != "input" or not bits:
                continue
            # Clocks, resets and unknown-control ports are not local data edits.
            role = node.get("ports", {}).get(port, {}).get("role", "data")
            if role not in ("data", "address", "select"):
                continue
            sources = []
            for source in view.get("nodes", []):
                if source["id"] == node["id"] or source.get("source_cell") not in cells:
                    continue
                source_cell = cells[source["source_cell"]]
                for source_port, source_bits in sorted(source_cell.get("connections", {}).items()):
                    if source_cell.get("port_directions", {}).get(source_port) == "output" and len(source_bits) == len(bits):
                        sources.append({"node_id": source["id"], "cell": source["source_cell"],
                                        "port": source_port, "bits": list(source_bits),
                                        "cell_type": source_cell["type"]})
            if sources:
                actions.append({"kind": "rewire", "node_id": node["id"], "cell": name,
                                "port": port, "width": len(bits), "choices": sources})
    return actions


def apply_edit(netlist: dict, module_name: str, edit: dict) -> dict:
    """Apply one exact type or bus-binding edit; never repair failed designs."""
    result = copy.deepcopy(netlist)
    module = result.get("modules", {}).get(module_name)
    if module is None or edit.get("cell") not in module.get("cells", {}):
        raise ValueError("Edit does not address a cell in the source module")
    cell = module["cells"][edit["cell"]]
    if edit["kind"] == "cell_type":
        replacement = edit["replacement_type"]
        if replacement not in compatible_types(cell["type"]):
            raise ValueError("Cell-type edit changes the supported port/parameter interface")
        cell["type"] = replacement
    elif edit["kind"] == "rewire":
        port = edit["port"]
        if cell.get("port_directions", {}).get(port) != "input":
            raise ValueError("Only an input port can be rewired")
        bits = edit["replacement_bits"]
        if len(bits) != len(cell["connections"].get(port, [])):
            raise ValueError("Rewiring requires an exact bus-width match")
        source = module["cells"].get(edit["source_cell"], {})
        source_port = edit["source_port"]
        if source.get("port_directions", {}).get(source_port) != "output" or source.get("connections", {}).get(source_port) != bits:
            raise ValueError("Rewire bits are not the stated source output bus")
        cell["connections"][port] = list(bits)
    else:
        raise ValueError("Unsupported local edit")
    return result


def negative_control(netlist: dict, top: str) -> dict:
    """Invert one defined output bit, retaining the original design otherwise."""
    result = copy.deepcopy(netlist)
    module = result["modules"][top]
    output = next(((name, port) for name, port in sorted(module.get("ports", {}).items())
                   if port.get("direction") == "output" and any(isinstance(bit, int) or bit in ("0", "1") for bit in port["bits"])), None)
    if output is None:
        raise ValueError("Negative control requires at least one defined output bit")
    output_name, port = output
    position = next(i for i, bit in enumerate(port["bits"]) if isinstance(bit, int) or bit in ("0", "1"))
    bit = port["bits"][position]
    if bit in ("0", "1"):
        port["bits"][position] = "1" if bit == "0" else "0"
    else:
        all_bits = [b for p in module.get("ports", {}).values() for b in p.get("bits", [])]
        all_bits += [b for cell in module.get("cells", {}).values() for bus in cell.get("connections", {}).values() for b in bus]
        new_bit = max([b for b in all_bits if isinstance(b, int)], default=1) + 1
        name = "__monolith_negative_not"
        while name in module["cells"]:
            name += "_"
        module["cells"][name] = {"type": "$not", "parameters": {"A_SIGNED": "0", "A_WIDTH": "1", "Y_WIDTH": "1"},
                                 "attributes": {}, "port_directions": {"A": "input", "Y": "output"},
                                 "connections": {"A": [bit], "Y": [new_bit]}}
        port["bits"][position] = new_bit
    if output_name in module.get("netnames", {}):
        # Yosys reconstructs a port from its same-named net alias on read_json.
        module["netnames"][output_name]["bits"] = list(port["bits"])
    return result


def derive_combinational_target(design: dict, output_dir, *, max_cells=24) -> dict:
    """Cut actual connected cells, exposing every external dependency as input.

    All defined boundary inputs are universally quantified by the later proof.
    This proves a local cut replacement, not a complete sequential machine.
    Derived views are evaluation inputs and never added to authentic training.
    """
    from .rtl_graph import cell_semantics, extract_training_views, extract_yosys_graph
    if max_cells < 2:
        raise ValueError("A region requires at least two cells")
    source = _load(design["netlist_json"])
    parent = source["modules"][design["top"]]
    cells = parent.get("cells", {})
    eligible = set()
    for name, cell in cells.items():
        semantics = cell_semantics(cell["type"], source["modules"])
        if (semantics["sequential"] is False and semantics["semantic_class"] not in
                {"opaque", "verification_or_metadata", "module_instance", "memory"}
                and "tribuf" not in cell["type"].lower()
                and not any(x in cell["type"].lower() for x in ("dff", "latch", "$_sr"))
                and all(x in {"input", "output"} for x in cell.get("port_directions", {}).values())):
            eligible.add(name)
    drivers, consumers = {}, {}
    for name, cell in cells.items():
        for port, bits in cell.get("connections", {}).items():
            destination = drivers if cell.get("port_directions", {}).get(port) == "output" else consumers
            for bit in bits:
                if isinstance(bit, int):
                    destination.setdefault(bit, set()).add(name)
    adjacency = {name: set() for name in eligible}
    for bit, owners in drivers.items():
        for a in owners & eligible:
            for b in (consumers.get(bit, set()) & eligible) - {a}:
                adjacency[a].add(b)
                adjacency[b].add(a)
    # This predeclared deterministic selector never sees model/EDA scores.
    choices = sorted(eligible, key=lambda name: (-int(bool(compatible_types(cells[name]["type"]))), -len(adjacency[name]), name))
    chosen = []
    for start in choices:
        region, frontier = [], [start]
        while frontier and len(region) < max_cells:
            name = frontier.pop(0)
            if name in region:
                continue
            region.append(name)
            frontier.extend(sorted(adjacency[name] - set(region)))
        if len(region) >= 2:
            chosen = sorted(region)
            break
    if not chosen:
        raise ValueError(f"No connected combinational region with two cells in {design['top']}")
    selected = set(chosen)
    input_bits, output_bits = set(), set()
    parent_outputs = {bit for port in parent.get("ports", {}).values() if port["direction"] == "output" for bit in port["bits"]}
    for name in chosen:
        for port, bits in cells[name]["connections"].items():
            for bit in bits:
                if not isinstance(bit, int):
                    continue
                owners = drivers.get(bit, set())
                if len(owners) > 1:
                    raise ValueError("Multiply-driven signals cannot be cut into a combinational target")
                if cells[name]["port_directions"][port] == "input" and not owners & selected:
                    input_bits.add(bit)
                if cells[name]["port_directions"][port] == "output" and (consumers.get(bit, set()) - selected or bit in parent_outputs):
                    output_bits.add(bit)
    if not input_bits or not output_bits:
        raise ValueError("A candidate region requires observable outputs and boundary inputs")
    top = "monolith_region"
    ports = {"boundary_inputs": {"direction": "input", "bits": sorted(input_bits)},
             "boundary_outputs": {"direction": "output", "bits": sorted(output_bits)}}
    module = {"attributes": {"top": "1"}, "ports": ports,
              "cells": {name: copy.deepcopy(cells[name]) for name in chosen},
              "netnames": {name: {"hide_name": 0, "bits": list(port["bits"]), "attributes": {}}
                           for name, port in ports.items()}}
    derived = {"creator": "Monolith exact combinational cut from Yosys JSON", "modules": {top: module}}
    provenance = {"family": design.get("family"), "design_id": design["design_id"],
                  "source_id": design.get("source_id", design.get("family")),
                  "provenance_kind": "eda_derived_combinational_region",
                  "authentic_parent_netlist_sha256": _sha(design["netlist_json"]),
                  "parent_top": design["top"], "independent_architecture": False,
                  "training_eligible": False}
    graph = extract_yosys_graph(derived, provenance, top=top)
    views = extract_training_views(graph, max_cells=max_cells, min_cells=2, max_views_per_module=1)
    for view in views:
        view.update(sample_kind="eda_derived_evaluation_region", trainable=False,
                    excluded_training_reason="Held-out local candidate evaluation only")
    if not views or not edit_actions(derived, views[0]):
        raise ValueError("Selected source region has no supported local edit sites")
    folder = Path(output_dir).resolve()
    region_path = folder / "region.json"
    description = {**provenance, "parent_netlist_json": str(Path(design["netlist_json"]).resolve()),
                   "parent_source_files": [str(Path(x).resolve()) for x in design.get("files", [])],
                   "source_cells": chosen, "boundary_binding": ports,
                   "selection_rule": "Highest-degree editable seed, then breadth-first connected neighbors; independent of model and EDA scores",
                   "max_cells": max_cells,
                   "proof_scope": "All defined boundary inputs; local cut replacement only, not full sequential machine behavior"}
    artifacts = {region_path: derived, folder / "parent-netlist.json": source,
                 folder / "region-graph.json": graph, folder / "derivation.json": description}
    for path, value in artifacts.items():
        if path.exists() and _load(path) != value:
            raise ValueError("Derived target inputs changed; preserve this experiment and choose a new directory")
    for path, value in artifacts.items():
        if not path.exists():
            _write(path, value)
    return {**design, "top": top, "netlist_json": str(region_path), "views": views, "files": [],
            "parameters": {}, "include_dirs": [], "defines": [], "derivation": description}


def _choice(rng: random.Random, choices: list, scores: list[float]):
    finite_scores = [float(score) for score in scores if math.isfinite(float(score))]
    if not finite_scores:
        raise ValueError("No finite learned score for any compatible edit")
    maximum = max(finite_scores)
    weights = [math.exp(max(-80, float(score) - maximum)) if math.isfinite(float(score)) else 0. for score in scores]
    return rng.choices(choices, weights=weights, k=1)[0]


def propose_local_edits(netlist_json, views: list[dict], count: int, method: str, seed: int,
                        checkpoint=None, *, device="auto", metadata=None) -> list[dict]:
    """Emit exactly count raw proposals, including unsupported/no-op proposals."""
    if count < 1 or method not in METHODS:
        raise ValueError("Positive proposal count and a supported method are required")
    from .real_learning import edit_scores, load_real_checkpoint_metadata
    if metadata is None:
        if checkpoint is None:
            raise ValueError("A train-only vocabulary/checkpoint is required for all matched controls")
        metadata = load_real_checkpoint_metadata(checkpoint)
    vocabulary = set(metadata.get("vocabulary", metadata.get("vocabularies", {})).get("cell_types", []))
    if not vocabulary:
        raise ValueError("Checkpoint has no training-fitted cell-type vocabulary")
    netlist = _load(netlist_json)
    sites = [(view, action) for view in views for action in edit_actions(netlist, view, vocabulary)]
    # Target contexts are paired across methods; stochastic action choices are
    # method-specific independent streams. No evaluator result guides proposals.
    contexts = random.Random(_seed(seed, "contexts"))
    rng = random.Random(_seed(seed, "choices", method))
    original = circuit_digest(netlist)
    result = []
    model_checkpoint = (metadata.get("initial_checkpoint") or str(Path(checkpoint).with_name("initial.pt"))) if method == "untrained" else checkpoint
    for number in range(count):
        row = {"proposal": number + 1, "method": method, "seed": seed,
               "provenance_class": "model_generated" if method in ("trained", "untrained") else "control_generated",
               "original_circuit_digest": original, "repair_applied": False}
        if not sites:
            row.update(valid_edit=False, invalid_reason="No supported edit site in these authentic source views", no_op=False, changed=False)
            result.append(row)
            continue
        view, action = contexts.choice(sites)
        row.update(view_id=view.get("view_id"), source_module=view["source_module"], provenance=copy.deepcopy(view.get("provenance", {})))
        try:
            scores = edit_scores(model_checkpoint, view, action["node_id"],
                                 mask_kind="type" if action["kind"] == "cell_type" else "edge",
                                 dst_port=action.get("port"), device=device) if method in ("trained", "untrained") else None
            if action["kind"] == "cell_type":
                values = ([scores["cell_types"].get(value, -math.inf) for value in action["choices"]] if scores else
                          [math.log(metadata.get("type_frequencies", {}).get(value, 0) + 1) for value in action["choices"]] if method == "frequency" else
                          [0.] * len(action["choices"]))
                replacement = _choice(rng, action["choices"], values)
                edit = {"kind": "cell_type", "cell": action["cell"], "node_id": action["node_id"],
                        "original_type": netlist["modules"][view["source_module"]]["cells"][action["cell"]]["type"],
                        "replacement_type": replacement}
            else:
                values = ([scores["sources"].get(value["node_id"], scores["sources"].get(str(value["node_id"]), -math.inf)) for value in action["choices"]] if scores else
                          [math.log(metadata.get("source_type_frequencies", {}).get(value["cell_type"], 0) + 1) for value in action["choices"]] if method == "frequency" else
                          [0.] * len(action["choices"]))
                source = _choice(rng, action["choices"], values)
                edit = {"kind": "rewire", "cell": action["cell"], "node_id": action["node_id"], "port": action["port"],
                        "original_bits": netlist["modules"][view["source_module"]]["cells"][action["cell"]]["connections"][action["port"]],
                        "source_cell": source["cell"], "source_port": source["port"], "replacement_bits": source["bits"]}
            candidate = apply_edit(netlist, view["source_module"], edit)
            digest = circuit_digest(candidate)
            row.update(edit=edit, valid_edit=True, candidate_circuit_digest=digest, no_op=digest == original,
                       changed=digest != original, netlist=candidate,
                       novelty_scope="Exact edit relative to its source circuit; not a claim of novelty relative to all known hardware")
        except (ValueError, KeyError) as error:
            row.update(valid_edit=False, invalid_reason=str(error), no_op=False, changed=False)
        result.append(row)
    return result


def _renamed(netlist, suffix):
    mapping = {name: name + suffix for name in netlist["modules"]}
    result = copy.deepcopy(netlist)
    result["modules"] = {mapping[name]: module for name, module in result["modules"].items()}
    for module in result["modules"].values():
        for cell in module.get("cells", {}).values():
            if cell.get("type") in mapping:
                cell["type"] = mapping[cell["type"]]
    return result


def _testbench(module, reference_top, candidate_top, seed=11, vectors=32, parameters=None):
    ports = module.get("ports", {})
    if any(port.get("direction") not in ("input", "output") or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_$]*", name)
           for name, port in ports.items()):
        raise ValueError("Finite simulation supports named two-direction ports only")
    inputs = [(name, len(port["bits"])) for name, port in sorted(ports.items()) if port["direction"] == "input"]
    outputs = [(name, len(port["bits"])) for name, port in sorted(ports.items()) if port["direction"] == "output"]
    if not outputs or any(width < 1 for _, width in inputs + outputs):
        raise ValueError("Simulation needs nonempty output ports")
    lines = ["module monolith_tb;"]
    for name, width in inputs:
        lines.append(f"reg [{width-1}:0] in_{name};")
    for name, width in outputs:
        lines.append(f"wire [{width-1}:0] gold_{name}, gate_{name};")
    for top, instance, prefix in ((reference_top, "gold", "gold"), (candidate_top, "gate", "gate")):
        parameter_text = ""
        if instance == "gold" and parameters:
            if any(not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_$]*", name) or not isinstance(value, int) for name, value in parameters.items()):
                raise ValueError("Finite simulation parameter overrides must be named integers")
            parameter_text = " #(" + ",".join(f".{name}({value})" for name, value in sorted(parameters.items())) + ")"
        bindings = [f".{name}(in_{name})" for name, _ in inputs] + [f".{name}({prefix}_{name})" for name, _ in outputs]
        lines.append(f"{top}{parameter_text} {instance} (" + ",".join(bindings) + ");")
    lines.append("initial begin")
    rng = random.Random(seed)
    for vector in range(vectors):
        for name, width in inputs:
            value = 0 if vector == 0 else (1 << width) - 1 if vector == 1 else rng.getrandbits(width)
            lines.append(f"in_{name} = {width}'h{value:x};")
        lines.append("#1;")
        for name, _ in outputs:
            lines.append(f'if (gold_{name} !== gate_{name}) $fatal(1, "MONOLITH_MISMATCH vector={vector} port={name}");')
    lines.extend(['$display("MONOLITH_SIM_PASS");', "$finish;", "end", "endmodule"])
    return "\n".join(lines) + "\n"


def run_candidate_experiment(run_dir, designs: list[dict], checkpoint, *, budget=24, seed=11,
                             methods=METHODS, device="auto", liberty=None, timeout=120, resume=True,
                             simulation_vectors=32, timing=True) -> dict:
    """Execute bounded proposals, formal controls, and technology-matched synthesis."""
    import fcntl
    from . import real_eda as eda
    from .real_timing import discover_opensta, run_static_timing
    from .real_learning import load_real_checkpoint_metadata
    if budget < 1 or not designs or any(method not in METHODS for method in methods):
        raise ValueError("A positive proposal budget, design targets and supported methods are required")
    root = Path(run_dir).resolve() / "candidates"
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".candidate.lock").open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another candidate experiment is using this run directory") from exc
        metadata = load_real_checkpoint_metadata(checkpoint)
        normalized = []
        for design in designs:
            item = copy.deepcopy(design)
            item["netlist_json"] = str(Path(item["netlist_json"]).resolve())
            from .rtl_graph import cell_semantics
            source = _load(item["netlist_json"])
            semantics = [cell_semantics(cell["type"], source["modules"]) for cell in source["modules"][item["top"]].get("cells", {}).values()]
            needs_cut = any(cell["sequential"] is not False or cell["semantic_class"] == "module_instance" for cell in semantics)
            if needs_cut and not item.get("derivation"):
                item = derive_combinational_target(item, root / "derived" / _digest([item["design_id"], item["top"]])[:16])
            if "views" not in item:
                item["views"] = [json.loads(line) for line in Path(item["views_path"]).read_text().splitlines() if line.strip()]
            item["views"] = [view for view in item["views"] if view["source_module"] == item["top"]]
            normalized.append(item)
        toolchain = eda.discover_toolchain()
        specification = {"protocol": CANDIDATE_VERSION, "budget": budget, "seed": seed, "methods": list(methods),
                         "checkpoint_sha256": _sha(checkpoint), "initial_checkpoint_sha256": _sha(metadata["initial_checkpoint"]),
                         "liberty": str(Path(liberty).resolve()) if liberty else None, "liberty_sha256": _sha(liberty) if liberty else None,
                         "toolchain": toolchain, "timing_toolchain": discover_opensta() if timing and liberty else None,
                         "timing_requested": bool(timing), "timeout": timeout, "simulation_vectors": simulation_vectors,
                         "designs": [{"design_id": d["design_id"], "family": d["family"], "top": d["top"],
                                      "netlist_sha256": _sha(d["netlist_json"]), "views_digest": _digest(d["views"]),
                                      "files": {str(Path(p).resolve()): _sha(p) for p in d.get("files", [])},
                                      "parameters": d.get("parameters", {}), "defines": d.get("defines", []),
                                      "derivation": d.get("derivation"),
                                      "include_dirs": list(map(str, d.get("include_dirs", [])))} for d in normalized]}
        identity = _digest(specification)
        manifest = root / "manifest.json"
        if manifest.exists() and _load(manifest)["identity"] != identity:
            raise ValueError("Candidate source/model/tool/options changed; preserve this experiment and use a new directory")
        _write(manifest, {"identity": identity, "specification": specification})
        new_calls = Counter()
        jobs = {}
        started = time.monotonic()

        def remember(kind, result, new=True):
            if result.get("job_id"):
                jobs[result["job_id"]] = {"kind": kind, "tool_calls": result.get("tool_calls", result.get("tool_invocations", 0)),
                                           "run_dir": result.get("run_dir")}
            if new:
                new_calls[kind] += result.get("new_tool_calls", result.get("new_tool_invocations", 0))
            return result

        def timing_result(synthesis, top, directory):
            if not timing or not liberty or synthesis.get("status") != "complete":
                return {"measurement_status": "not_requested_or_unavailable", "metrics": {"critical_path_ns": None}}
            if not specification["timing_toolchain"].get("available"):
                return {"measurement_status": "unavailable", "reason": "OpenSTA not installed", "metrics": {"critical_path_ns": None}}
            return remember("timing", run_static_timing(synthesis["mapped_verilog"], top, liberty, directory,
                            input_slew_ns=.05, output_load_ff=5., wire_load_model="5K_hvratio_1_1", timeout=timeout, resume=resume))

        def simulation(design, candidate, directory, *, original_files=False):
            directory.mkdir(parents=True, exist_ok=True)
            renamed = _renamed(candidate, "__monolith_gate")
            candidate_json = directory / "gate.json"
            _write(candidate_json, renamed)
            exported = remember("export", eda.export_rtl(candidate_json, design["top"] + "__monolith_gate", directory / "export", timeout=timeout, resume=resume))
            if exported["status"] != "complete":
                return {"status": "unavailable", "reason": "Candidate RTL export failed", "export": exported}
            files = design.get("files", []) if original_files else []
            ref_top = design["top"]
            exports = [exported]
            if not files:
                gold_json = directory / "gold.json"
                _write(gold_json, _renamed(_load(design["netlist_json"]), "__monolith_gold"))
                ref_top += "__monolith_gold"
                gold_export = remember("export", eda.export_rtl(gold_json, ref_top, directory / "gold_export", timeout=timeout, resume=resume))
                exports.append(gold_export)
                if gold_export["status"] != "complete":
                    return {"status": "unavailable", "reason": "Reference RTL export failed", "exports": exports}
                files = [gold_export["rtl_path"]]
            try:
                bench = _testbench(candidate["modules"][design["top"]], ref_top, design["top"] + "__monolith_gate",
                                   seed=seed, vectors=simulation_vectors, parameters=design.get("parameters") if original_files else None)
            except ValueError as exc:
                return {"status": "unavailable", "reason": str(exc), "exports": exports}
            bench_path = directory / "testbench.v"
            bench_path.write_text(bench)
            result = remember("simulation", eda.simulate_iverilog([*files, exported["rtl_path"], bench_path], "monolith_tb", directory / "run",
                              include_dirs=design.get("include_dirs", []), defines=design.get("defines", []),
                              expected_marker="MONOLITH_SIM_PASS", timeout=timeout, resume=resume))
            return {**result, "exports": exports, "vectors": simulation_vectors,
                    "scope": "Finite deterministic combinational input vectors; not a sequential workload or formal proof"}

        all_records, targets = [], []
        for design in normalized:
            folder = root / _digest([design["design_id"], design["top"]])[:16]
            folder.mkdir(exist_ok=True)
            original = _load(design["netlist_json"])
            baseline_path = folder / "baseline.json"
            if baseline_path.exists() and resume:
                baseline = _load(baseline_path)
            else:
                common = dict(reference_top=design["top"], candidate_top=design["top"],
                              include_dirs=design.get("include_dirs", []), defines=design.get("defines", []),
                              parameters=design.get("parameters", {}), frontend=design.get("frontend", "slang"),
                              timeout=timeout, resume=resume)
                reference = {"reference_files": design["files"]} if design.get("files") else {"reference_json": design["netlist_json"]}
                roundtrip = remember("formal", eda.verify_equivalence(**reference, candidate_json=design["netlist_json"],
                                     run_dir=folder / "roundtrip", **common))
                negative_json = folder / "negative.json"
                _write(negative_json, negative_control(original, design["top"]))
                negative = remember("formal", eda.verify_equivalence(reference_json=design["netlist_json"], candidate_json=negative_json,
                                    run_dir=folder / "negative_formal", **common))
                synthesis = remember("synthesis", eda.synthesize_rtl([], design["top"], folder / "baseline_synthesis",
                                      netlist_json=design["netlist_json"], liberty=liberty, timeout=timeout, resume=resume)) if roundtrip.get("equivalent") is True else {}
                sim = simulation(design, original, folder / "roundtrip_simulation", original_files=True) if simulation_vectors else {"status": "disabled"}
                negative_sim = simulation(design, _load(negative_json), folder / "negative_simulation") if simulation_vectors else {"status": "disabled"}
                baseline = {"roundtrip": roundtrip, "negative_control": negative, "synthesis": synthesis,
                            "simulation": sim, "negative_simulation": negative_sim,
                            "timing": timing_result(synthesis, design["top"], folder / "baseline_timing"),
                            "controls_passed": roundtrip.get("equivalent") is True and negative.get("equivalent") is False,
                            "original_circuit_digest": circuit_digest(original)}
                _write(baseline_path, baseline)
            # A failed compiler or missing simulator is not a successful
            # negative control. Require the testbench's actual mismatch marker.
            negative_log = baseline.get("negative_simulation", {}).get("log_path")
            mismatch = bool(negative_log and Path(negative_log).is_file() and re.search(
                r"(?m)^FATAL: .*: MONOLITH_MISMATCH vector=\d+ port=", Path(negative_log).read_text(errors="replace")))
            baseline["formal_controls_passed"] = (baseline["roundtrip"].get("equivalent") is True and
                                                   baseline["negative_control"].get("equivalent") is False)
            baseline["simulation_controls_passed"] = ((baseline["simulation"].get("simulation_passed") is True and
                baseline["negative_simulation"].get("simulation_passed") is False and mismatch) if simulation_vectors else None)
            baseline["negative_simulation_mismatch_detected"] = mismatch if simulation_vectors else None
            baseline["controls_passed"] = baseline["formal_controls_passed"] and (
                not simulation_vectors or baseline["simulation_controls_passed"] is True)
            _write(baseline_path, baseline)
            for kind, key in (("formal", "roundtrip"), ("formal", "negative_control"), ("synthesis", "synthesis"), ("simulation", "simulation"), ("simulation", "negative_simulation"), ("timing", "timing")):
                remember(kind, baseline.get(key, {}), new=False)
                for export in baseline.get(key, {}).get("exports", []):
                    remember("export", export, new=False)
            target = {"design_id": design["design_id"], "family": design["family"], "top": design["top"],
                      "derivation": design.get("derivation"),
                      "baseline": baseline, "methods": {}, "scope": "Local edits of one authentic module; not an independent generated processor architecture"}
            for method in methods:
                plan_path = folder / method / "proposal_plan.json"
                if plan_path.exists() and resume:
                    plan = _load(plan_path)
                else:
                    plan = propose_local_edits(original, design["views"], budget, method,
                                               _seed(seed, design["design_id"], design["top"]), checkpoint, device=device, metadata=metadata)
                    for row in plan:
                        if row.get("netlist"):
                            path = folder / "netlists" / (row["candidate_circuit_digest"] + ".json")
                            _write(path, row.pop("netlist"))
                            row["netlist_json"] = str(path)
                    _write(plan_path, plan)
                records, seen = [], set()
                for proposal in plan:
                    record_path = folder / method / "results" / f"{proposal['proposal']:04d}.json"
                    if record_path.exists() and resume:
                        row = _load(record_path)
                    else:
                        row = {**proposal, "design_id": design["design_id"], "family": design["family"], "top": design["top"],
                               "duplicate": proposal.get("candidate_circuit_digest") in seen,
                               "verified_local_edit": False, "performance_improvement_established": False}
                        if row["valid_edit"] and baseline["controls_passed"]:
                            artifact_dir = folder / "evaluations" / row["candidate_circuit_digest"]
                            if row["no_op"]:
                                row.update(formal=baseline["roundtrip"], synthesis=baseline["synthesis"], timing=baseline["timing"],
                                           validation_reused_from_identical_source=True)
                            else:
                                formal = remember("formal", eda.verify_equivalence(reference_json=design["netlist_json"], candidate_json=row["netlist_json"],
                                                  reference_top=design["top"], candidate_top=design["top"], run_dir=artifact_dir / "formal",
                                                  timeout=timeout, resume=resume))
                                row["formal"] = formal
                                if formal.get("equivalent") is True:
                                    row["synthesis"] = remember("synthesis", eda.synthesize_rtl([], design["top"], artifact_dir / "synthesis",
                                                                   netlist_json=row["netlist_json"], liberty=liberty, timeout=timeout, resume=resume))
                                    row["simulation"] = simulation(design, _load(row["netlist_json"]), artifact_dir / "simulation") if simulation_vectors else {"status": "disabled"}
                                    row["timing"] = timing_result(row["synthesis"], design["top"], artifact_dir / "timing")
                                    row["verified_local_edit"] = row["synthesis"].get("status") == "complete"
                                    if simulation_vectors and row["simulation"].get("simulation_passed") is not True:
                                        row["verified_local_edit"] = False
                                    for metric in ("cell_count", "cell_area_library_units"):
                                        a, b = row["synthesis"].get("metrics", {}).get(metric), baseline["synthesis"].get("metrics", {}).get(metric)
                                        if isinstance(a, (float, int)) and isinstance(b, (float, int)) and b > 0:
                                            row.setdefault("relative_synthesis_metrics", {})[metric + "_reduction_fraction"] = (b - a) / b
                                    measured = row["timing"].get("metrics", {}).get("critical_path_ns")
                                    reference_delay = baseline["timing"].get("metrics", {}).get("critical_path_ns")
                                    if row["timing"].get("measurement_status") == "measured" and baseline["timing"].get("measurement_status") == "measured" and reference_delay > 0:
                                        row.setdefault("relative_synthesis_metrics", {})["critical_path_reduction_fraction"] = (reference_delay-measured)/reference_delay
                                    # Area alone is not performance. The field
                                    # stays false absent actual timing/workload measurements.
                        elif not baseline["controls_passed"]:
                            row["not_evaluated_reason"] = "Required source formal/simulation controls did not all pass"
                        _write(record_path, row)
                    if (not baseline["controls_passed"] or
                            (simulation_vectors and row.get("verified_local_edit") and
                             row.get("simulation", {}).get("simulation_passed") is not True)):
                        row["verified_local_edit"] = False
                        row["verification_reassessment"] = "Required source controls and requested candidate simulation must explicitly pass"
                    if row.get("candidate_circuit_digest"):
                        seen.add(row["candidate_circuit_digest"])
                    for kind in ("formal", "synthesis", "simulation", "timing"):
                        remember(kind, row.get(kind, {}), new=False)
                        for export in row.get(kind, {}).get("exports", []):
                            remember("export", export, new=False)
                    records.append(row)
                counts = Counter({key: 0 for key in ("no_op", "changed", "duplicate", "verified_local_edit", "invalid",
                    "formal_proven", "formal_disproven", "formal_inconclusive", "changed_formal_proven",
                    "changed_unique_formal_proven", "unique_verified_local_edits")})
                counts["raw_proposals"] = len(records)
                for row in records:
                    for key in ("no_op", "changed", "duplicate", "verified_local_edit"):
                        counts[key] += bool(row.get(key))
                    counts["invalid"] += not row.get("valid_edit", False)
                    proof = row.get("formal", {}).get("equivalent")
                    counts["formal_proven" if proof is True else "formal_disproven" if proof is False else "formal_inconclusive"] += 1
                    counts["changed_formal_proven"] += bool(row.get("changed") and proof is True)
                    counts["changed_unique_formal_proven"] += bool(row.get("changed") and not row.get("duplicate") and proof is True)
                    counts["unique_verified_local_edits"] += bool(row.get("verified_local_edit") and not row.get("duplicate"))
                target["methods"][method] = {"counts": dict(counts), "proposal_budget": budget,
                    "synthesis_comparisons": [{"proposal": row["proposal"], "changed": row.get("changed"), "duplicate": row.get("duplicate"),
                                                "metrics": row.get("synthesis", {}).get("metrics"), "timing": row.get("timing"), "relative_metrics": row.get("relative_synthesis_metrics", {})}
                                               for row in records if row.get("formal", {}).get("equivalent") is True],
                    "artifacts": {"proposal_plan": str(plan_path), "results": str(folder / method / "results")}}
                all_records.extend(records)
            targets.append(target)
        destination = root / "proposals.jsonl"
        destination.write_text("".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in all_records))
        # Recover every nested job, including exports that failed before a
        # simulation could run. Costs remain stable when loading saved results.
        def recover_jobs(value):
            if isinstance(value, dict):
                if value.get("job_id"):
                    kind = {"json_to_rtl": "export", "combinational_equivalence": "formal", "static_timing": "timing"}.get(value.get("specification", {}).get("kind"), value.get("specification", {}).get("kind", "unknown"))
                    remember(kind, value, new=False)
                for item in value.values():
                    recover_jobs(item)
            elif isinstance(value, list):
                for item in value:
                    recover_jobs(item)
        recover_jobs(targets)
        recover_jobs(all_records)
        cost = {"unique_jobs": dict(Counter(value["kind"] for value in jobs.values())),
                "recorded_tool_invocations": sum(value["tool_calls"] for value in jobs.values()),
                "new_tool_invocations_this_invocation": dict(new_calls),
                "new_tool_invocations_total_this_invocation": sum(new_calls.values()),
                "scope": "Independent tool process invocations, including source controls, exports, formal proofs, synthesis and finite simulations; duplicate jobs reuse exact input/tool caches"}
        summary = {"protocol": CANDIDATE_VERSION, "identity": identity,
                   "status": "complete" if all(target["baseline"]["controls_passed"] for target in targets) else "partial",
                   "methods": list(methods), "proposal_budget_per_method_target": budget,
                   "raw_proposals": len(all_records), "targets": targets, "cost": cost,
                   "unique_candidate_circuits": len({(row["design_id"], row["candidate_circuit_digest"]) for row in all_records if row.get("candidate_circuit_digest")}),
                   "unique_verified_changed_circuits": len({(row["design_id"], row["candidate_circuit_digest"]) for row in all_records if row.get("verified_local_edit") and row.get("changed")}),
                   "elapsed_seconds_this_invocation": time.monotonic() - started,
                   "limitations": ["Local circuit editing is not generation of a new processor architecture.",
                                   "No-op and duplicate proposals are counted; no hidden retries or fallback architectures are used.",
                                   "Formal proof covers defined two-state combinational inputs only; finite simulation is supplementary.",
                                   "Mapped cell area is a library-based synthesis estimate, not post-layout chip area or silicon measurement.",
                                   "Timing, power and workload performance remain unmeasured unless an independent tool explicitly supplies them.",
                                   "Candidate generation uses held-out source context but no held-out correctness or synthesis labels for training."],
                   "artifacts": {"summary": str(root / "summary.json"), "proposals": str(destination), "manifest": str(manifest)}}
        _write(root / "summary.json", summary)
        return summary
