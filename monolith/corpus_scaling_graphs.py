"""Source-backed, bounded specializations for the corpus acceptance gate.

These records describe observed datapaths. The common matrix transaction
adapter and its input/output storage are generated integration hardware and
are explicitly excluded from any authentic training records. No random or
mutated architecture is admitted as a source example here.
"""
from __future__ import annotations

SNAX_COMMIT = "12b52d5629e53bd4d6eae65bda2666543d4ea9b0"
NVDLA_COMMIT = "1a65f1f5b48268accaa47c95f95c2601918be095"


def bank(name, width, depth, reads=1, writes=1, tensor=None):
    result = {"id": name, "width": width, "depth": depth,
              "read_ports": reads, "write_ports": writes}
    if tensor:
        result.update(tensor=tensor, tensor_indices={str(i): i for i in range(depth)})
    return result


def ref(name, address=0):
    return {"bank": name, "addr": address}


def unit(name):
    return {"unit": name}


def arithmetic(name, kind, width, a, b):
    return {"id": name, "kind": kind, "width": width, "input_widths": {"a": a, "b": b}}


def _base(family, commit, repository, source):
    return {"schema": "corpus-scaling-scheduled-v1", "size": 4,
            "banks": [bank("A", 8, 16, 4, 1, "A"), bank("B", 8, 16, 4, 1, "B")],
            "units": [], "cycles": [], "outputs": [],
            "provenance": {"family": family, "repository": repository, "commit": commit,
                "source_url": f"{repository}/blob/{commit}/{source}",
                "record_class": "source_datapath_specialization_with_generated_transaction_adapter",
                "training_eligible": False,
                "training_exclusion": "Full executable record includes generated matrix transaction scheduling and boundary storage. Only separately audited source observations may train a model.",
                "generated_adapter": {"input_snapshot_bits": 256, "output_snapshot_bits": 512,
                    "parallel_input_load": True, "parallel_output_snapshot": True,
                    "one_transaction_in_flight": True},
                "unknown": ["physical placement", "routed timing", "power"]}}


def snax_stationary():
    """Original 4x1x4 GemmArray, zero subtraction, four accepted K beats.

    GemmArray.scala Tile lines 32–94: one stationary accumulation_reg per
    tile; Mesh lines 132–156 broadcasts A along rows and B along columns.
    No operand-forwarding registers or invented intermediate partial sums.
    """
    graph = _base("snax_gemm", SNAX_COMMIT, "https://github.com/KULeuven-MICAS/snax-gemm",
                  "src/main/scala/gemm/GemmArray.scala")
    graph["provenance"].update(
        configuration={"meshRow": 4, "tileSize": 1, "meshCol": 4,
                       "dataWidthA": 8, "dataWidthB": 8, "dataWidthAccum": 32,
                       "subtraction_a_i": 0, "subtraction_b_i": 0},
        preserved_difference="16 stationary recurrent accumulators; operands broadcast by row/column for each K beat",
        exact_specializations=["Zero subtraction reduces signed9 operands to sign-extended signed8",
                               "K=0 replaces each accumulator; K=1..3 adds into the same register"],
        adapter_changes=["Buffers full input matrix; supplies four source-legal K beats",
                         "Publishes only the final K beat as the matrix result; adds one output snapshot edge"])
    for index in range(16):
        graph["banks"].append(bank(f"acc{index}", 32, 1))
        # Original subtraction produces signed9 operands, product is signed18.
        graph["units"] += [arithmetic(f"product{index}", "mul", 18, 9, 9),
                            arithmetic(f"sum{index}", "add", 32, 32, 32)]
        graph["outputs"].append(ref(f"acc{index}"))
    for k in range(4):
        bindings, writes = {}, []
        for index in range(16):
            i, j = divmod(index, 4)
            bindings[f"product{index}"] = {"a": ref("A", i*4+k), "b": ref("B", k*4+j)}
            result = unit(f"product{index}")
            if k:
                bindings[f"sum{index}"] = {"a": ref(f"acc{index}"), "b": result}
                result = unit(f"sum{index}")
            writes.append({"bank": f"acc{index}", "addr": 0, "value": result})
        graph["cycles"].append({"bindings": bindings, "writes": writes})
    return graph


def nvdla_pipeline():
    """Original nv_small CMAC active four-lane slice and three dot registers.

    Other four lanes are masked inactive in both the original source test and
    this faithful constant specialization. Original 19-bit reduction is
    combinational: no register is inserted between multiply and addition.
    """
    graph = _base("nvdla_cmac", NVDLA_COMMIT, "https://github.com/nvdla/hw",
                  "vmod/nvdla/cmac/NV_NVDLA_CMAC_CORE_mac.v")
    graph["provenance"].update(
        configuration={"project": "nv_small", "USE_DESIGNWARE": 0,
                       "active_lanes": [0, 1, 2, 3], "inactive_lanes": [4, 5, 6, 7]},
        preserved_difference="Whole combinational dot product then three 19-bit pipeline registers; no recurrent sum",
        exact_specializations=["Four masked lanes are identically zero and removed from the active slice",
                               "NVDLA signed18 products and signed19 left-associated sum retained",
                               "K=4 dot range [-65024,65536] fits signed19; output sign-extends to INT32"],
        adapter_changes=["Buffers full input matrix and sends sixteen row/column dot products",
                         "Captures each output into generated C storage before final matrix snapshot",
                         "Both source clocks tied to the common clock; valid schedule is explicit"])
    graph["banks"] += [bank(f"pipe{i}", 19, 1) for i in range(3)] + [bank("C", 32, 16, 16)]
    graph["units"] = [arithmetic(f"product{k}", "mul", 18, 8, 8) for k in range(4)]
    graph["units"] += [arithmetic(f"sum{k}", "add", 19, 19, 19) for k in range(3)]
    for t in range(19):
        bindings, writes = {}, []
        if t < 16:
            i, j = divmod(t, 4)
            for k in range(4):
                bindings[f"product{k}"] = {"a": ref("A", i*4+k), "b": ref("B", k*4+j)}
            for k in range(3):
                bindings[f"sum{k}"] = {"a": unit("product0") if k == 0 else unit(f"sum{k-1}"),
                                         "b": unit(f"product{k+1}")}
            writes.append({"bank": "pipe0", "addr": 0, "value": unit("sum2")})
        if 1 <= t <= 16:
            writes.append({"bank": "pipe1", "addr": 0, "value": ref("pipe0")})
        if 2 <= t <= 17:
            writes.append({"bank": "pipe2", "addr": 0, "value": ref("pipe1")})
        if 3 <= t <= 18:
            writes.append({"bank": "C", "addr": t-3, "value": ref("pipe2")})
        graph["cycles"].append({"bindings": bindings, "writes": writes})
    graph["outputs"] = [ref("C", index) for index in range(16)]
    return graph


def acceptance_graphs():
    return {"snax_stationary": snax_stationary(), "nvdla_pipeline": nvdla_pipeline()}
