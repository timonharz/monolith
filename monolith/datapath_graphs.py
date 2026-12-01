"""Small source-backed organizations for the datapath rewrite experiment.

These are documented experimental specializations, not copies of complete
upstream accelerators and not authentic training records. All implementations
use the same scheduled architecture schema and the unchanged generic compiler.
"""
from __future__ import annotations

from .corpus_scaling_backend import SCHEMA

GEMMINI_COMMIT = "8c3f9923a44a2fe2c7930587be297d6d4f8c09ca"
SNAX_COMMIT = "12b52d5629e53bd4d6eae65bda2666543d4ea9b0"


def reg(name, width=32, depth=1, read_ports=1, write_ports=1, tensor=None):
    value = {"id": name, "width": width, "depth": depth,
             "read_ports": read_ports, "write_ports": write_ports}
    if tensor:
        value.update(tensor=tensor, tensor_indices={str(i): i for i in range(depth)})
    else:
        value["init"] = 0
    return value


def bank(name, address=0):
    return {"bank": name, "addr": address}


def unit(name):
    return {"unit": name}


def arithmetic(name, kind, width, a, b):
    return {"id": name, "kind": kind, "width": width, "input_widths": {"a": a, "b": b}}


def _base(read_ports):
    return {"schema": SCHEMA, "size": 4,
            "banks": [reg(name, 8, 16, read_ports, 1, name) for name in "AB"],
            "units": [], "cycles": [], "outputs": [],
            "provenance": {"record_class": "source_backed_experimental_specialization",
                "training_eligible": False, "neural_discovery": False,
                "generated_adapter": "Full matrix input snapshots, synchronous zero/reset, one transaction in flight, final output snapshot held under backpressure",
                "omitted": ["DMA", "system bus", "external memories", "whole accelerator controller"]}}


def design_a():
    """One running local sum per output, following Gemmini's OS MAC recurrence."""
    graph = _base(4)
    graph["provenance"].update(
        source_repository="https://github.com/ucb-bar/gemmini", source_commit=GEMMINI_COMMIT,
        source_files=["src/main/scala/gemmini/PE.scala", "src/main/scala/gemmini/Arithmetic.scala"],
        supported_choice="PE output-stationary branch: local c1/c2 feedback into MacUnit, one selected accumulator updated on valid",
        simplifications=["Single selected INT32 accumulator instead of ping-pong c1/c2",
                         "Signed INT8 inputs and exact signed16 products sign-extended for INT32 addition",
                         "Sixteen independent PEs supplied four K beats by an explicit schedule",
                         "Zero initial sum; no shifts, clipping, propagation/preload or weight-stationary mode",
                         "No claim of reproducing the complete Gemmini PE or mesh"])
    for output in range(16):
        graph["banks"].append(reg(f"acc{output}"))
        graph["units"] += [arithmetic(f"product{output}", "mul", 16, 8, 8),
                            arithmetic(f"sum{output}", "add", 32, 32, 32)]
        graph["outputs"].append(bank(f"acc{output}"))
    for k in range(4):
        bindings, writes = {}, []
        for output in range(16):
            i, j = divmod(output, 4)
            bindings[f"product{output}"] = {"a": bank("A", i*4+k), "b": bank("B", k*4+j)}
            bindings[f"sum{output}"] = {"a": bank(f"acc{output}"), "b": unit(f"product{output}")}
            writes.append({"bank": f"acc{output}", "addr": 0, "value": unit(f"sum{output}")})
        graph["cycles"].append({"bindings": bindings, "writes": writes})
    graph["observation"] = {"output_index": 0, "registers": {"running": bank("acc0")},
                             "products": {"product": "product0"}, "combinations": {"sum": "sum0"}}
    return graph


def design_b():
    """SNAX tileSize4 dot reduction followed by one result register per tile.

    The original Tile.sv emitted by firtool1.162.0 at the pinned source/config
    groups p1+p0 (signed19), and p3+p2 plus that group (signed32). Those groups
    are explicit here; no register is introduced between multiply and reduce.
    """
    graph = _base(16)
    graph["provenance"].update(
        source_repository="https://github.com/KULeuven-MICAS/snax-gemm", source_commit=SNAX_COMMIT,
        source_files=["src/main/scala/gemm/GemmArray.scala", "src/main/scala/gemm/Parameter.scala"],
        supported_choice="Tile parallel lane products and combinational reduction feed accumulation_reg",
        source_configuration={"tileSize": 4, "meshRow": 4, "meshCol": 4,
                              "subtraction_a_i": 0, "subtraction_b_i": 0, "accumulate_i": 0},
        simplifications=["Four lanes per tile; one complete K=4 dot before storage",
                         "Zero subtraction specializes signed9 source operands to sign-extended INT8",
                         "Reduction grouping follows locally emitted original Tile.sv",
                         "Sixteen tiles receive the appropriate rows/columns simultaneously",
                         "Use source replace-result mode; no accumulation across separate dot transactions"])
    bindings, writes = {}, []
    for output in range(16):
        i, j = divmod(output, 4)
        graph["banks"].append(reg(f"dot{output}"))
        for k in range(4):
            name = f"product{output}_{k}"
            graph["units"].append(arithmetic(name, "mul", 18, 9, 9))
            bindings[name] = {"a": bank("A", i*4+k), "b": bank("B", k*4+j)}
        graph["units"] += [arithmetic(f"pair01_{output}", "add", 19, 19, 19),
                            arithmetic(f"pair23_{output}", "add", 32, 32, 32),
                            arithmetic(f"merge{output}", "add", 32, 32, 32)]
        bindings[f"pair01_{output}"] = {"a": unit(f"product{output}_1"), "b": unit(f"product{output}_0")}
        bindings[f"pair23_{output}"] = {"a": unit(f"product{output}_3"), "b": unit(f"product{output}_2")}
        bindings[f"merge{output}"] = {"a": unit(f"pair23_{output}"), "b": unit(f"pair01_{output}")}
        writes.append({"bank": f"dot{output}", "addr": 0, "value": unit(f"merge{output}")})
        graph["outputs"].append(bank(f"dot{output}"))
    graph["cycles"] = [{"bindings": bindings, "writes": writes}]
    graph["observation"] = {"output_index": 0, "registers": {"dot": bank("dot0")},
        "products": {f"product{k}": f"product0_{k}" for k in range(4)},
        "combinations": {"pair01": "pair01_0", "pair23": "pair23_0", "merge": "merge0"}}
    return graph
