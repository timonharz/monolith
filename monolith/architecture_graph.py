"""Hierarchical hardware architecture IR, exact schedule checks and composition.

Observed source graphs and executable proposals share static graph structure,
but only a fully specified executable graph has a mathematical transaction
contract. The constructive composer is inference infrastructure, never a
source of authentic pretraining examples.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import copy
import hashlib
import json
from typing import Mapping

import networkx as nx


SCHEMA_VERSION = "monolith-architecture-v03"
MODULUS = 1 << 32
COMPUTE_KINDS = {"mul", "mac", "add"}


def _integer(value, minimum=0):
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def matmul_workload(size):
    if not _integer(size, 1):
        raise ValueError("Matrix size must be a positive integer")
    return {"kind": "matmul", "size": size, "input_bits": 8, "accumulator_bits": 32,
            "signed": True, "overflow": "wrap32"}


def _workload(value):
    result = matmul_workload(value) if isinstance(value, int) else dict(value)
    expected = matmul_workload(result.get("size"))
    if result != expected:
        raise ValueError("Executable v0.3 requires signed8 inputs, signed32 wrap accumulation and a square matmul")
    return result


def _polynomial_add(a, b):
    result = dict(a)
    for key, value in b.items():
        result[key] = (result.get(key, 0) + value) % MODULUS
        if not result[key]:
            del result[key]
    return result


def _polynomial_mul(a, b):
    result = {}
    for left, av in a.items():
        for right, bv in b.items():
            key = tuple(sorted(left + right))
            result[key] = (result.get(key, 0) + av * bv) % MODULUS
    return {key: value for key, value in result.items() if value}


def _ref(value):
    if isinstance(value, dict) and set(value) == {"const"} and value["const"] == 0:
        return None
    if not isinstance(value, dict) or set(value) != {"bank", "addr"}:
        raise ValueError("An operand must be exactly {bank,addr} or {const:0}")
    if not isinstance(value["bank"], str) or not _integer(value["addr"]):
        raise ValueError("Bank references need a string bank ID and nonnegative integer address")
    return value["bank"], value["addr"]


def _structure(graph):
    if graph.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported architecture schema version")
    if graph.get("mode") not in {"observed", "executable"}:
        raise ValueError("Architecture mode must be observed or executable")
    nodes, hierarchy = graph.get("nodes", []), graph.get("hierarchy", [])
    if not isinstance(nodes, list) or not nodes:
        raise ValueError("Architecture needs a nonempty physical node list")
    all_ids = [node.get("id") for node in nodes + hierarchy]
    if any(not isinstance(value, str) or not value for value in all_ids) or len(set(all_ids)) != len(all_ids):
        raise ValueError("Physical nodes and hierarchy groups require globally unique string IDs")
    node_map = {node["id"]: node for node in nodes}
    groups = {group["id"]: group for group in hierarchy}
    ancestry = nx.DiGraph()
    ancestry.add_nodes_from(groups)
    for item in nodes + hierarchy:
        parent = item.get("parent")
        if parent is not None and parent not in groups:
            raise ValueError(f"Unknown hierarchy parent {parent!r}")
        if item["id"] in groups and parent is not None:
            ancestry.add_edge(parent, item["id"])
    if not nx.is_directed_acyclic_graph(ancestry):
        raise ValueError("Architecture hierarchy contains a cycle")
    seen = set()
    for edge in graph.get("edges", []):
        if edge.get("src") not in node_map or edge.get("dst") not in node_map:
            raise ValueError("Architecture edge references a missing physical node")
        if not isinstance(edge.get("port"), str) or not _integer(edge.get("width"), 1):
            raise ValueError("Every transfer needs a typed port and positive bit width")
        identity = edge["src"], edge["dst"], edge["port"]
        if identity in seen:
            raise ValueError("Duplicate physical transfer resource")
        seen.add(identity)
    return node_map, groups


def _validate_executable(graph, node_map, check_function):
    workload = _workload(graph.get("workload", {}))
    n = workload["size"]
    banks, units = {}, {}
    tensor_slots = {tensor: {} for tensor in "ABC"}
    for name, node in node_map.items():
        if node.get("kind") == "bank":
            banks[name] = node
            for key in ("width", "depth", "read_ports", "write_ports"):
                if not _integer(node.get(key), 1):
                    raise ValueError(f"Bank {name} needs positive integer {key}")
            tensor = node.get("tensor")
            if tensor not in {None, "A", "B", "C"}:
                raise ValueError(f"Unsupported tensor binding on {name}")
            expected_width = 8 if tensor in {"A", "B"} else 32
            if node["width"] != expected_width:
                raise ValueError(f"Bank {name} width must be {expected_width}")
            if node.get("role") not in {"operand", "accumulator", "scratchpad", "result"}:
                raise ValueError(f"Unsupported storage role on {name}")
            mapping = node.get("tensor_indices", {})
            if not isinstance(mapping, dict) or (tensor is None and mapping):
                raise ValueError("Tensor indices must be an address-to-index dictionary on a tensor bank")
            for address, index in mapping.items():
                if not isinstance(address, str) or not address.isdecimal() or str(int(address)) != address:
                    raise ValueError("Tensor slot addresses must be canonical decimal strings")
                if int(address) >= node["depth"] or not _integer(index) or index >= n*n:
                    raise ValueError("Tensor mapping exceeds its bank or matrix dimensions")
                if index in tensor_slots[tensor]:
                    raise ValueError(f"Tensor {tensor} index {index} is mapped more than once")
                tensor_slots[tensor][index] = (name, int(address))
        elif node.get("kind") in COMPUTE_KINDS:
            if node.get("latency") != 1:
                raise ValueError("The executable backend currently supports one-cycle arithmetic units only")
            units[name] = node
        else:
            raise ValueError(f"Unsupported executable primitive {node.get('kind')!r}")
    for tensor, mapping in tensor_slots.items():
        if set(mapping) != set(range(n*n)):
            raise ValueError(f"Tensor {tensor} must map every row-major matrix entry exactly once")
    links = {(edge["src"], edge["dst"], edge["port"]): edge for edge in graph.get("edges", [])}
    for (source, target, port), edge in links.items():
        if source in banks and target in units:
            kind = units[target]["kind"]
            allowed = {"a", "b", "c"} if kind == "mac" else {"a", "b"}
            width = 32 if kind == "add" or port == "c" else 8
            if port not in allowed or banks[source]["width"] != width or edge["width"] != width:
                raise ValueError("Operand transfer has incompatible primitive, port or width")
        elif source in units and target in banks:
            if port != "write" or edge["width"] != 32 or banks[target]["width"] != 32:
                raise ValueError("Arithmetic results require a 32-bit write link")
        else:
            raise ValueError("Executable links must connect a bank and an arithmetic unit")
    program = graph.get("program")
    if not isinstance(program, list) or not program:
        raise ValueError("Executable architecture requires an explicit nonempty program")
    state, lineage = {}, {}
    for tensor in "AB":
        for index, slot in tensor_slots[tensor].items():
            state[slot] = {(f"{tensor}:{index}",): 1}
            lineage[slot] = set()
    per_cycle = defaultdict(list)
    for index, operation in enumerate(program):
        if not _integer(operation.get("cycle")):
            raise ValueError("Operation cycles must be nonnegative integers")
        per_cycle[operation["cycle"]].append((index, operation))
    used_nodes, used_edges, operation_inputs = set(), set(), {}
    max_reads, max_writes = Counter(), Counter()
    for cycle in sorted(per_cycle):
        used_units, read_addresses, writes, updates = set(), defaultdict(set), {}, []
        for index, operation in per_cycle[cycle]:
            unit, kind = operation.get("unit"), operation.get("op")
            if unit not in units or kind != units[unit]["kind"]:
                raise ValueError("Program opcode and physical arithmetic unit must agree")
            if unit in used_units:
                raise ValueError(f"Arithmetic unit {unit} is used twice in cycle {cycle}")
            used_units.add(unit)
            used_nodes.add(unit)
            ports = ("a", "b", "c") if kind == "mac" else ("a", "b")
            values, dependencies, accessed = {}, set(), []
            for port in ports:
                reference = _ref(operation.get(port, {"const": 0}) if port == "c" else operation.get(port))
                if reference is None:
                    values[port] = {}
                    continue
                bank, address = reference
                if bank not in banks or address >= banks[bank]["depth"]:
                    raise ValueError("Program operand exceeds declared storage")
                if reference not in state:
                    raise ValueError(f"Read before an earlier-cycle producer: {bank}[{address}] in cycle {cycle}")
                if (bank, unit, port) not in links:
                    raise ValueError(f"Program uses undeclared {port} transfer from {bank} to {unit}")
                values[port] = state[reference]
                dependencies.update(lineage[reference])
                read_addresses[bank].add(address)
                accessed.append(reference)
                used_nodes.add(bank)
                used_edges.add((bank, unit, port))
            destination = _ref(operation.get("dst"))
            if destination is None:
                raise ValueError("Program destination cannot be a constant")
            bank, address = destination
            if bank not in banks or address >= banks[bank]["depth"] or banks[bank].get("tensor") in {"A", "B"}:
                raise ValueError("Program writes outside result storage or to an input tensor")
            if destination in writes:
                raise ValueError(f"Conflicting writes to {bank}[{address}] in cycle {cycle}")
            if (unit, bank, "write") not in links:
                raise ValueError("Program writes through an undeclared transfer")
            writes[destination] = index
            used_nodes.add(bank)
            used_edges.add((unit, bank, "write"))
            result = (_polynomial_add(values["a"], values["b"]) if kind == "add" else
                      _polynomial_mul(values["a"], values["b"]))
            if kind == "mac":
                result = _polynomial_add(result, values["c"])
            updates.append((destination, result, (dependencies | {index}) if result else set()))
            operation_inputs[index] = {"unit": unit, "reads": accessed, "write": destination}
        for bank, addresses in read_addresses.items():
            if len(addresses) > banks[bank]["read_ports"]:
                raise ValueError(f"Read bandwidth exceeded on {bank} in cycle {cycle}")
            max_reads[bank] = max(max_reads[bank], len(addresses))
        counts = Counter(bank for bank, _ in writes)
        for bank, count in counts.items():
            if count > banks[bank]["write_ports"]:
                raise ValueError(f"Write bandwidth exceeded on {bank} in cycle {cycle}")
            max_writes[bank] = max(max_writes[bank], count)
        for slot, value, producers in updates:
            state[slot], lineage[slot] = value, producers
    contributing_ops = set()
    for index, slot in tensor_slots["C"].items():
        i, j = divmod(index, n)
        expected = {tuple(sorted((f"A:{i*n+k}", f"B:{k*n+j}"))): 1 for k in range(n)}
        if slot not in state:
            raise ValueError(f"Result C[{i},{j}] is never produced")
        if check_function and state[slot] != expected:
            raise ValueError(f"Symbolic contributions for C[{i},{j}] do not equal the exact matrix product")
        contributing_ops.update(lineage[slot])
    contributing_nodes, contributing_edges = set(), set()
    for index in contributing_ops:
        operation, access = program[index], operation_inputs[index]
        contributing_nodes.add(access["unit"])
        contributing_nodes.add(access["write"][0])
        contributing_nodes.update(bank for bank, _ in access["reads"])
        for port in ("a", "b", "c"):
            reference = _ref(operation.get(port, {"const": 0}))
            if reference is not None:
                contributing_edges.add((reference[0], access["unit"], port))
        contributing_edges.add((access["unit"], access["write"][0], "write"))
    connected = {edge[key] for edge in graph.get("edges", []) for key in ("src", "dst")}
    activity = {name: {"physically_present": True, "structurally_connected": name in connected,
                       "used": name in used_nodes, "contributing": name in contributing_nodes}
                for name in node_map}
    return {"cycles": max(per_cycle)+1, "operation_count": len(program), "tensor_slots": tensor_slots,
            "symbolic_correct": True if check_function else None, "activity": activity,
            "contributing_operations": sorted(contributing_ops),
            "used_edges": sorted(used_edges), "contributing_edges": sorted(contributing_edges),
            "unit_count": len(units), "active_unit_count": sum(name in contributing_nodes for name in units),
            "bank_count": len(banks), "storage_bits": sum(b["width"]*b["depth"] for b in banks.values()),
            "max_reads_per_bank": dict(max_reads), "max_writes_per_bank": dict(max_writes),
            "arithmetic_proof_scope": "Exact polynomial contributions modulo 2^32 for the explicit schedule; this is not an RTL or handshake proof."}


def validate_architecture(graph, *, check_function=True):
    """Return validity without repairing a topology, schedule or source record."""
    try:
        nodes, _ = _structure(graph)
        if graph["mode"] == "observed":
            if "program" in graph:
                raise ValueError("Observed corpus graphs must not contain an invented executable program")
            return {"valid": True, "errors": [], "executable": False, "symbolic_correct": None,
                    "activity": {name: {"physically_present": True,
                        "structurally_connected": any(name in (edge["src"], edge["dst"]) for edge in graph.get("edges", [])),
                        "used": None, "contributing": None} for name in nodes},
                    "scope": "Observed source relationships only; dynamic contribution is not inferred from connectivity."}
        result = _validate_executable(graph, nodes, check_function)
        return {"valid": True, "errors": [], "executable": True, **result}
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        return {"valid": False, "errors": [str(exc)], "executable": graph.get("mode") == "executable"}


def require_valid_architecture(graph, *, check_function=True):
    result = validate_architecture(graph, check_function=check_function)
    if not result["valid"]:
        raise ValueError("Invalid architecture: " + "; ".join(result["errors"]))
    return result


def execute_architecture(graph, A, B):
    """Interpret the explicit schedule for tests; hardware is verified separately."""
    report = require_valid_architecture(graph)
    if not report["executable"]:
        raise ValueError("Observed source graphs have no invented executable semantics")
    n = graph["workload"]["size"]
    def flatten(matrix):
        values = [value for row in matrix for value in row] if matrix and isinstance(matrix[0], (list, tuple)) else list(matrix)
        if len(values) != n*n or any(not isinstance(value, int) or isinstance(value, bool) or not -128 <= value <= 127 for value in values):
            raise ValueError("Input matrix must contain exactly N*N signed8 integers")
        return values
    state = {}
    for tensor, values in (("A", flatten(A)), ("B", flatten(B))):
        state.update({report["tensor_slots"][tensor][i]: value for i, value in enumerate(values)})
    cycles = defaultdict(list)
    for operation in graph["program"]:
        cycles[operation["cycle"]].append(operation)
    def read(reference):
        slot = _ref(reference)
        return 0 if slot is None else state[slot]
    for cycle in sorted(cycles):
        updates = {}
        for operation in cycles[cycle]:
            a, b = read(operation["a"]), read(operation["b"])
            value = a+b if operation["op"] == "add" else a*b
            if operation["op"] == "mac":
                value += read(operation.get("c", {"const": 0}))
            value = (value + (1 << 31)) % MODULUS - (1 << 31)
            updates[_ref(operation["dst"])] = value
        state.update(updates)
    flat = [state[report["tensor_slots"]["C"][i]] for i in range(n*n)]
    return [flat[i*n:(i+1)*n] for i in range(n)]


def _canonical_graph(graph, active_only=False):
    report = require_valid_architecture(graph)
    if active_only and not report["executable"]:
        raise ValueError("Dynamic active novelty is unknown for observed graphs without execution evidence")
    keep = {node["id"] for node in graph["nodes"]
            if not active_only or report["activity"][node["id"]]["contributing"]}
    result = nx.DiGraph()
    groups = {group["id"]: group for group in graph.get("hierarchy", [])}
    ancestors = set()
    for node in graph["nodes"]:
        if node["id"] not in keep:
            continue
        fields = ("kind", "width", "depth", "read_ports", "write_ports", "role", "tensor", "latency",
                  "input_bits", "output_bits", "signed")
        label = {key: node[key] for key in fields if key in node}
        # Address-to-tensor bindings are functional placement, not source IDs.
        if node.get("tensor_indices"):
            label["tensor_indices"] = node["tensor_indices"]
        result.add_node(("node", node["id"]), label=json.dumps(label, sort_keys=True))
        parent = node.get("parent")
        while parent is not None:
            ancestors.add(parent)
            parent = groups[parent].get("parent")
    for name in ancestors:
        group = groups[name]
        result.add_node(("group", name), label=json.dumps({"kind": group.get("kind", "group")}))
        if group.get("parent") is not None:
            result.add_edge(("group", group["parent"]), ("group", name), label="contains")
    for node in graph["nodes"]:
        if node["id"] in keep and node.get("parent") is not None:
            result.add_edge(("group", node["parent"]), ("node", node["id"]), label="contains")
    active_edges = set(map(tuple, report.get("contributing_edges", [])))
    for index, edge in enumerate(graph.get("edges", [])):
        if edge["src"] not in keep or edge["dst"] not in keep:
            continue
        if active_only and (edge["src"], edge["dst"], edge["port"]) not in active_edges:
            continue
        transfer = ("transfer", index)
        result.add_node(transfer, label=json.dumps({key: edge[key] for key in ("port", "width")}))
        result.add_edge(("node", edge["src"]), transfer, label="source")
        result.add_edge(transfer, ("node", edge["dst"]), label="target")
    return result


def architecture_fingerprint(graph, *, active_only=False):
    """Structural shortlist only; confirm equality with architectures_isomorphic."""
    value = _canonical_graph(graph, active_only)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        key = nx.weisfeiler_lehman_graph_hash(value, node_attr="label", edge_attr="label", iterations=4)
    return _digest([SCHEMA_VERSION, value.number_of_nodes(), value.number_of_edges(), key])


def architectures_isomorphic(left, right, *, active_only=False):
    a, b = _canonical_graph(left, active_only), _canonical_graph(right, active_only)
    return nx.is_isomorphic(a, b,
        node_match=nx.algorithms.isomorphism.categorical_node_match("label", None),
        edge_match=nx.algorithms.isomorphism.categorical_edge_match("label", None))


def algorithmic_signature(graph):
    """Coarse computational organization, excluding precision/count-only tuning.

    This is a stratification descriptor, not proof of a novel computing
    principle. Observed graphs lack an executable schedule, so their descriptor
    is explicitly limited to source-defined structural motifs.
    """
    report = require_valid_architecture(graph)
    if not report["executable"]:
        groups = {group.get("kind") for group in graph.get("hierarchy", [])}
        kinds = {node["kind"] for node in graph["nodes"]}
        strategies = set()
        if "mac_region" in groups or "processing_element" in groups:
            strategies.add("mac_accumulation")
        if "dot_product" in groups:
            strategies.add("multiply_reduction")
        if "pipeline_multiplier" in groups:
            strategies.add("multiply_pipeline")
        if not strategies:
            strategies.add("unclassified_observed_structure")
        return {"evidence_scope": "observed_static_motifs_only", "computation_strategies": sorted(strategies),
                "mixed_mac_and_reduction": False if len(strategies) == 1 else None,
                "heterogeneous_output_strategies": None, "reduction_shapes": [],
                "operand_storage": "fifo_queues" if any(node.get("role") == "fifo" for node in graph["nodes"]) else "register_or_interface",
                "temporal_unit_reuse_across_outputs": None,
                "scope": "No output schedule inferred. Count, bit precision and matrix dimension are deliberately absent."}
    program = graph["program"]
    producers, dependencies = {}, {}
    by_cycle = defaultdict(list)
    for index, operation in enumerate(program):
        by_cycle[operation["cycle"]].append((index, operation))
    for cycle in sorted(by_cycle):
        writes = {}
        for index, operation in by_cycle[cycle]:
            dependencies[index] = {port: producers.get(_ref(operation.get(port, {"const": 0})))
                                   for port in ("a", "b", "c")}
            writes[_ref(operation["dst"])] = index
        producers.update(writes)
    output_ancestry, strategies, shapes = [], [], set()
    for slot in report["tensor_slots"]["C"].values():
        root = producers[slot]
        ancestry, pending = set(), [root]
        while pending:
            index = pending.pop()
            if index in ancestry:
                continue
            ancestry.add(index)
            pending.extend(parent for parent in dependencies[index].values() if parent is not None)
        output_ancestry.append(ancestry)
        kinds = {program[index]["op"] for index in ancestry}
        if "mac" in kinds and "add" in kinds:
            strategies.append("mixed_mac_reduction")
        elif "mac" in kinds:
            strategies.append("mac_accumulation")
        elif "add" in kinds:
            strategies.append("multiply_reduction")
        else:
            strategies.append("multiply_only")
        def depths(index, depth=0):
            if program[index]["op"] != "add":
                return [depth]
            parents = [dependencies[index][port] for port in ("a", "b")]
            return [value for parent in parents for value in
                    ([depth+1] if parent is None else depths(parent, depth+1))]
        values = depths(root)
        if max(values) > 0:
            shapes.add("balanced" if max(values)-min(values) <= 1 else "unbalanced")
    ownership = defaultdict(set)
    for output, ancestry in enumerate(output_ancestry):
        for index in ancestry:
            ownership[program[index]["unit"]].add(output)
    operand_banks = {tensor: sum(node.get("tensor") == tensor and report["activity"][node["id"]]["contributing"]
                                 for node in graph["nodes"]) for tensor in "AB"}
    return {"evidence_scope": "explicit_active_program", "computation_strategies": sorted(set(strategies)),
            "mixed_mac_and_reduction": "mixed_mac_reduction" in strategies,
            "heterogeneous_output_strategies": len(set(strategies)) > 1, "reduction_shapes": sorted(shapes),
            "operand_storage": "partitioned_banks" if max(operand_banks.values()) > 1 else "shared_banks",
            "temporal_unit_reuse_across_outputs": any(len(outputs) > 1 for outputs in ownership.values()),
            "scope": "Active computation only; count, precision and matrix dimension excluded. Coarse signature differences require detailed source comparison."}


def algorithmic_fingerprint(graph):
    # Observed sources have no execution trace. Unknown dynamic properties or
    # an evidence-scope string must never make every generated graph "novel".
    # This conservative class key can match source MAC/reduction motifs across
    # precision, matrix-size, physical-placement and component-count changes.
    signature = algorithmic_signature(graph)
    return _digest({"computation_strategies": signature["computation_strategies"]})


def _tree_leaves(tree):
    if _integer(tree):
        return [tree]
    if not isinstance(tree, list) or len(tree) != 2:
        raise ValueError("A reduction tree is a chunk index or a two-child list")
    return _tree_leaves(tree[0]) + _tree_leaves(tree[1])


def build_architecture(workload, decisions, *, constraints=None):
    """Compose an inference-only graph from partitions, trees and placements.

    This does not choose from architecture templates. A learned or conventional
    proposer supplies decomposition decisions; this routine materializes those
    choices and schedules their dependencies under the declared bank ports.
    """
    workload = _workload(workload)
    n = workload["size"]
    decisions = copy.deepcopy(dict(decisions))
    partitions = decisions.get("chunk_sizes")
    if not isinstance(partitions, list) or len(partitions) != n*n:
        raise ValueError("chunk_sizes must supply a K partition for every row-major output")
    for partition in partitions:
        if not isinstance(partition, list) or not partition or any(not _integer(x, 1) for x in partition) or sum(partition) != n:
            raise ValueError("Every output partition must contain positive lengths summing to N")
    transformations = []
    orders = decisions.get("k_orders")
    if orders is None:
        orders = [list(range(n)) for _ in partitions]
        transformations.append({"kind": "explicit_default", "field": "k_orders", "value": "ascending K"})
    if len(orders) != n*n or any(sorted(order) != list(range(n)) for order in orders):
        raise ValueError("Every k_order must be a complete permutation of K")
    trees = decisions.get("reduction_trees")
    if trees is None:
        trees = []
        for partition in partitions:
            tree = 0
            for index in range(1, len(partition)):
                tree = [tree, index]
            trees.append(tree)
        transformations.append({"kind": "explicit_default", "field": "reduction_trees", "value": "left-associated chunk reduction"})
    if len(trees) != n*n or any(sorted(_tree_leaves(tree)) != list(range(len(partition)))
                              for tree, partition in zip(trees, partitions)):
        raise ValueError("Each reduction tree must use every chunk exactly once")
    unit_counts = decisions.get("unit_counts")
    bank_counts = decisions.get("bank_counts")
    if not isinstance(unit_counts, dict) or set(unit_counts) != COMPUTE_KINDS or any(not _integer(v) for v in unit_counts.values()):
        raise ValueError("unit_counts explicitly specifies nonnegative mul, mac and add counts")
    if not isinstance(bank_counts, dict) or set(bank_counts) != {"A", "B", "C", "temp"} or any(not _integer(v, 1) for v in bank_counts.values()):
        raise ValueError("bank_counts explicitly specifies positive A, B, C and temp counts")
    groups = decisions.get("hierarchy_groups", 1)
    if not _integer(groups, 1):
        raise ValueError("hierarchy_groups must be a positive integer")
    hierarchy = [{"id": "accelerator", "kind": "accelerator", "parent": None}]
    hierarchy += [{"id": f"cluster{index}", "kind": "compute_cluster", "parent": "accelerator"} for index in range(groups)]
    nodes = []
    units = {}
    for kind in sorted(COMPUTE_KINDS):
        units[kind] = [f"{kind}{index}" for index in range(unit_counts[kind])]
        nodes += [{"id": name, "kind": kind, "latency": 1, "parent": f"cluster{index % groups}"}
                  for index, name in enumerate(units[kind])]
    reads, writes = decisions.get("read_ports", 2), decisions.get("write_ports", 1)
    if not _integer(reads, 1) or not _integer(writes, 1):
        raise ValueError("read_ports and write_ports must be positive integers")
    banks = {}
    for tensor in ("A", "B", "C", "temp"):
        banks[tensor] = []
        for index in range(bank_counts[tensor]):
            bank = {"id": f"{tensor}{index}", "kind": "bank", "width": 8 if tensor in "AB" else 32,
                    "depth": 1, "read_ports": reads, "write_ports": writes,
                    "role": "operand" if tensor in "AB" else "result" if tensor == "C" else "scratchpad",
                    "tensor": None if tensor == "temp" else tensor, "tensor_indices": {},
                    "parent": f"cluster{index % groups}"}
            banks[tensor].append(bank)
            nodes.append(bank)
    memberships = decisions.get("hierarchy_assignments", {})
    if not isinstance(memberships, dict) or any(key not in COMPUTE_KINDS | {"bank"} for key in memberships):
        raise ValueError("hierarchy_assignments supports mul, mac, add and bank membership lists")
    for kind in (*sorted(COMPUTE_KINDS), "bank"):
        members = [node for node in nodes if node["kind"] == kind]
        choices = memberships.get(kind)
        if choices is not None:
            if len(choices) != len(members) or any(not _integer(choice) or choice >= groups for choice in choices):
                raise ValueError("Hierarchy assignments must choose a declared group for every physical member")
            for node, choice in zip(members, choices):
                node["parent"] = f"cluster{choice}"
        else:
            transformations.append({"kind": "explicit_default", "field": f"hierarchy_assignments.{kind}",
                                    "value": "round-robin cluster membership"})
    allocation_counts = Counter()
    assignments = decisions.get("bank_assignments", {})
    assignment_positions = Counter()
    def allocate(tensor, logical_index):
        position = assignment_positions[tensor]
        assignment_positions[tensor] += 1
        sequence = assignments.get(tensor)
        if sequence is None:
            selected = position % len(banks[tensor])
        else:
            if position >= len(sequence) or not _integer(sequence[position]) or sequence[position] >= len(banks[tensor]):
                raise ValueError(f"Invalid or missing {tensor} bank assignment at {position}")
            selected = sequence[position]
        bank = banks[tensor][selected]
        address = allocation_counts[bank["id"]]
        allocation_counts[bank["id"]] += 1
        bank["depth"] = max(1, address+1)
        if tensor != "temp":
            bank["tensor_indices"][str(address)] = logical_index
        return {"bank": bank["id"], "addr": address}
    slots = {tensor: [allocate(tensor, index) for index in range(n*n)] for tensor in "ABC"}
    tasks, finals = [], {}
    def task(kind, a, b, c=None):
        index = len(tasks)
        record = {"op": kind, "a": a, "b": b}
        if c is not None:
            record["c"] = c
        tasks.append(record)
        return {"task": index}
    for output, (partition, order, tree) in enumerate(zip(partitions, orders, trees)):
        i, j = divmod(output, n)
        chunks, offset = [], 0
        for size in partition:
            value = {"const": 0}
            for k in order[offset:offset+size]:
                value = task("mul" if size == 1 else "mac", slots["A"][i*n+k], slots["B"][k*n+j],
                             value if size > 1 else None)
            offset += size
            chunks.append(value)
        def reduction(branch):
            return chunks[branch] if isinstance(branch, int) else task("add", reduction(branch[0]), reduction(branch[1]))
        final = reduction(tree)["task"]
        finals[final] = output
    destinations = {index: slots["C"][finals[index]] if index in finals else allocate("temp", index)
                    for index in range(len(tasks))}
    for tensor, sequence in assignments.items():
        if tensor not in banks or len(sequence) != assignment_positions[tensor]:
            raise ValueError("Bank assignment length does not match allocated logical values")
    for tensor in banks:
        if tensor not in assignments:
            transformations.append({"kind": "explicit_default", "field": f"bank_assignments.{tensor}", "value": "round-robin allocation"})
    assigned_units, unit_positions = decisions.get("unit_assignments", {}), Counter()
    dependencies = {}
    for index, operation in enumerate(tasks):
        kind = operation["op"]
        if not units[kind]:
            raise ValueError(f"Chosen decomposition needs a {kind} unit")
        position = unit_positions[kind]
        unit_positions[kind] += 1
        sequence = assigned_units.get(kind)
        if sequence is None:
            selected = position % len(units[kind])
        else:
            if position >= len(sequence) or not _integer(sequence[position]) or sequence[position] >= len(units[kind]):
                raise ValueError("Unit assignment is invalid or incomplete")
            selected = sequence[position]
        operation["unit"] = units[kind][selected]
        operation["dst"] = destinations[index]
        dependencies[index] = set()
        for port in ("a", "b", "c"):
            reference = operation.get(port)
            if reference and "task" in reference:
                dependencies[index].add(reference["task"])
                operation[port] = destinations[reference["task"]]
    for kind, sequence in assigned_units.items():
        if kind not in units or len(sequence) != unit_positions[kind]:
            raise ValueError("Unit assignment length differs from the chosen computation")
    for kind in units:
        if kind not in assigned_units:
            transformations.append({"kind": "explicit_default", "field": f"unit_assignments.{kind}", "value": "round-robin physical unit allocation"})
    edge_map = {}
    node_map = {node["id"]: node for node in nodes}
    for operation in tasks:
        for port in ("a", "b", "c"):
            reference = operation.get(port, {"const": 0})
            if "bank" in reference:
                key = reference["bank"], operation["unit"], port
                edge_map[key] = {"src": key[0], "dst": key[1], "port": port, "width": node_map[key[0]]["width"]}
        key = operation["unit"], operation["dst"]["bank"], "write"
        edge_map[key] = {"src": key[0], "dst": key[1], "port": "write", "width": 32}
    pending, completed, scheduled, cycle = set(range(len(tasks))), set(), [], 0
    while pending:
        occupied, bank_reads, bank_writes, selected = set(), defaultdict(set), Counter(), []
        for index in sorted(pending):
            operation = tasks[index]
            if not dependencies[index] <= completed or operation["unit"] in occupied:
                continue
            requested = defaultdict(set)
            for port in ("a", "b", "c"):
                reference = operation.get(port, {"const": 0})
                if "bank" in reference:
                    requested[reference["bank"]].add(reference["addr"])
            if any(len(bank_reads[bank] | addresses) > node_map[bank]["read_ports"] for bank, addresses in requested.items()):
                continue
            destination = operation["dst"]["bank"]
            if bank_writes[destination] >= node_map[destination]["write_ports"]:
                continue
            occupied.add(operation["unit"])
            for bank, addresses in requested.items():
                bank_reads[bank].update(addresses)
            bank_writes[destination] += 1
            selected.append(index)
            scheduled.append({"cycle": cycle, **operation})
        if not selected:
            raise ValueError("Chosen bank ports cannot execute a ready operation; no hidden bandwidth repair")
        pending.difference_update(selected)
        completed.update(selected)
        cycle += 1
    transformations.append({"kind": "deterministic_legal_schedule", "algorithm": "stable dependency-ready list scheduling",
                            "cycles": cycle, "operation_count": len(tasks), "repairs": []})
    graph = {"schema_version": SCHEMA_VERSION, "mode": "executable", "workload": workload,
             "nodes": nodes, "edges": list(edge_map.values()), "hierarchy": hierarchy,
             "program": [copy.deepcopy(operation) for operation in scheduled],
             "provenance": {"authentic_source": False, "augmentation": True, "inference_only": True,
                            "evidence_tier": "generated_candidate", "construction": "explicit composition decisions"},
             "decisions": decisions, "transformations": transformations, "labels": {}}
    graph["constraints"] = copy.deepcopy(dict(constraints or {}))
    report = require_valid_architecture(graph)
    fields = {"max_units": "unit_count", "max_compute_units": "unit_count", "max_banks": "bank_count",
              "max_storage_bits": "storage_bits", "max_register_bits": "storage_bits", "max_cycles": "cycles"}
    for key, limit in (constraints or {}).items():
        if key not in fields or not _integer(limit, 1):
            raise ValueError("Unknown or invalid architecture resource constraint")
        if report[fields[key]] > limit:
            raise ValueError(f"Architecture exceeds {key}")
    return graph
