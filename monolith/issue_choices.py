"""Pre-decision issue states, legal actions and identity-free equivalence.

The grammar describes operations on *observed* hardware. Enumerated alternative
actions are not new accelerator designs or positive human scheduling examples.
Only a native observed action may be a target. All reads observe pre-edge values.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import copy
from itertools import combinations, product
import math

import networkx as nx

SCHEMA = "source-issue-state-v1"
FEATURE_NAMES = (
    "selected_operations", "selected_mac_operations", "selected_publish_operations", "published_words",
    "selected_independent_pairs", "units_used", "feedback_reads", "completed_result_reads", "seed_writes",
    "distinct_read_words", "distinct_write_words", "read_port_fraction", "write_port_fraction",
    "read_broadcast_savings", "selected_groups", "pending_mac_operations", "pending_publish_operations",
    "available_units", "dependency_ready_operations", "live_completed_words", "live_feedback_words",
    "readable_resources", "writable_resources", "remaining_terms", "remaining_blocks", "controller_active",
)


def validate_state(state):
    if set(state) != {"schema", "operations", "resources", "units", "groups", "context"} or state["schema"] != SCHEMA:
        raise ValueError("Unsupported issue state or non-input fields")
    for name in ("operations", "resources", "units", "groups"):
        ids = [row["id"] for row in state[name]]
        if len(ids) != len(set(ids)):
            raise ValueError("Repeated state identifier")
    if set(state["context"]) != {"remaining_terms", "remaining_blocks", "controller_active"}:
        raise ValueError("Only explicit pre-decision context is supported")
    operations = {op["id"]: op for op in state["operations"]}
    groups = {group["id"]: group for group in state["groups"]}
    resources = {resource["id"]: resource for resource in state["resources"]}
    units = {unit["id"]: unit for unit in state["units"]}
    grouped = []
    for group in groups.values():
        if not group["operations"]:
            raise ValueError("An issue group must contain operations")
        if any(op not in operations for op in group["operations"]):
            raise ValueError("Group names an absent operation")
        grouped.extend(group["operations"])
    if Counter(grouped) != Counter(operations.keys()):
        raise ValueError("Every pending operation must belong to exactly one atomic issue group")
    for resource in resources.values():
        if resource["read_ports"] < 0 or resource["write_ports"] < 0 or resource["width"] < 1:
            raise ValueError("Invalid storage-port description")
        if resource.get("overwrite_requires") not in {None, *groups}:
            raise ValueError("Unknown completed-result consumer")
    for op in operations.values():
        if op["kind"] not in {"mac", "publish"}:
            raise ValueError("Unsupported operation kind")
        if op["kind"] == "mac" and not op["compatible_units"]:
            raise ValueError("MAC has no physically compatible unit")
        if any(unit not in units for unit in op["compatible_units"]):
            raise ValueError("Unknown compatible unit")
        for reference in op["reads"] + op["writes"]:
            if reference["resource"] not in resources:
                raise ValueError("Unknown storage reference")
    return state


def _selected(state, action):
    groups = {g["id"]: g for g in state["groups"]}
    selected = action.get("groups", [])
    if len(selected) != len(set(selected)) or any(g not in groups for g in selected):
        raise ValueError("Unknown or repeated issue group")
    ids = {op for g in selected for op in groups[g]["operations"]}
    return [op for op in state["operations"] if op["id"] in ids]


def legality(state, action):
    """Check dependencies, wiring, units, port counts and live-value overwrites."""
    validate_state(state)
    try:
        selected = _selected(state, action)
    except ValueError as error:
        return {"legal": False, "reasons": [str(error)]}
    reasons, reads, writes, used = [], defaultdict(set), Counter(), Counter()
    fixed_reads, fixed_writes = defaultdict(set), Counter()
    resources = {r["id"]: r for r in state["resources"]}
    units = {u["id"]: u for u in state["units"]}
    bindings = action.get("bindings", {})
    expected = {op["id"] for op in selected if op["compatible_units"]}
    if set(bindings) != expected:
        reasons.append("Bindings must cover exactly the issued arithmetic operations")
    for op in selected:
        if any(not dependency["available"] for dependency in op["dependencies"]):
            reasons.append("unavailable dependency")
        if op["compatible_units"]:
            unit = bindings.get(op["id"])
            if unit not in op["compatible_units"]:
                reasons.append("incompatible physical unit")
            elif not units[unit]["available"]:
                reasons.append("unit unavailable before issue")
            used[unit] += 1
        for ref in op["reads"]:
            resource = resources[ref["resource"]]
            if not resource["readable"]:
                reasons.append("operand/result read unavailable")
            # Identical pre-edge words may fan out to multiple operations.
            reads[ref["resource"]].add(ref["word"])
            if "port" in ref:
                if not 0 <= ref["port"] < resource["read_ports"]:
                    reasons.append("read port absent")
                fixed_reads[(ref["resource"], ref["port"])].add(ref["word"])
        for ref in op["writes"]:
            resource = resources[ref["resource"]]
            if not resource["writable"]:
                reasons.append("destination unavailable")
            consumer = resource.get("overwrite_requires")
            if consumer is not None and consumer not in action["groups"]:
                reasons.append("would overwrite an unconsumed completed result")
            writes[ref["resource"]] += 1
            if "port" in ref:
                if not 0 <= ref["port"] < resource["write_ports"]:
                    reasons.append("write port absent")
                fixed_writes[(ref["resource"], ref["port"])] += 1
    if any(count > 1 for count in used.values()):
        reasons.append("multiple operations on one unit")
    if any(len(words) > resources[r]["read_ports"] for r, words in reads.items()):
        reasons.append("read-port capacity exceeded")
    if any(count > resources[r]["write_ports"] for r, count in writes.items()):
        reasons.append("write-port capacity exceeded")
    if any(len(words) > 1 for words in fixed_reads.values()):
        reasons.append("multiple words on one read port")
    if any(count > 1 for count in fixed_writes.values()):
        reasons.append("multiple writes on one write port")
    return {"legal": not reasons, "reasons": sorted(set(reasons)),
            "read_words": {r: sorted(v) for r, v in reads.items()}, "write_counts": dict(writes),
            "unit_bindings": dict(bindings)}


def legal_actions(state, *, limit=4096):
    validate_state(state)
    groups = [group["id"] for group in state["groups"]]
    if len(groups) > 12:
        raise ValueError("Explicit issue enumeration bound exceeded")
    actions, considered = [], 0
    for count in range(len(groups) + 1):
        for subset in combinations(groups, count):
            action = {"groups": list(subset), "bindings": {}}
            compute = [op for op in _selected(state, action) if op["compatible_units"]]
            for choices in product(*(op["compatible_units"] for op in compute)):
                considered += 1
                if considered > limit:
                    raise ValueError("Explicit binding enumeration bound exceeded")
                candidate = {"groups": list(subset), "bindings": {op["id"]: unit for op, unit in zip(compute, choices)}}
                if legality(state, candidate)["legal"]:
                    actions.append(candidate)
    return actions


def action_features(state, action):
    """Only pre-state and candidate structure; no names, trace IDs or outcomes."""
    check = legality(state, action)
    if not check["legal"]:
        raise ValueError("Cannot featurize an illegal issue action")
    ops = _selected(state, action)
    resources = {r["id"]: r for r in state["resources"]}
    read_refs = [ref for op in ops for ref in op["reads"]]
    write_refs = [ref for op in ops for ref in op["writes"]]
    nmac = sum(op["kind"] == "mac" for op in ops)
    npublish = sum(op["kind"] == "publish" for op in ops)
    read_words = sum(len(v) for v in check["read_words"].values())
    write_words = sum(check["write_counts"].values())
    rp = sum(r["read_ports"] for r in resources.values())
    wp = sum(r["write_ports"] for r in resources.values())
    counts = [len(ops), nmac, npublish, sum(op.get("result_words", 0) for op in ops),
              nmac * (nmac - 1) // 2, len(set(action["bindings"].values())),
              sum(ref.get("role") == "feedback" for ref in read_refs),
              sum(ref.get("role") == "completed_result" for ref in read_refs),
              sum(op["kind"] == "mac" and not any(r.get("role") == "feedback" for r in op["reads"]) for op in ops),
              read_words, write_words]
    values = [math.log1p(value) for value in counts]
    values += [read_words / max(1, rp), write_words / max(1, wp)]
    values += [math.log1p(value) for value in (
        len(read_refs) - read_words, len(action["groups"]),
        sum(op["kind"] == "mac" for op in state["operations"]),
        sum(op["kind"] == "publish" for op in state["operations"]),
        sum(unit["available"] for unit in state["units"]),
        sum(all(d["available"] for d in op["dependencies"]) for op in state["operations"]),
        sum(r.get("value_role") == "completed_result" for r in resources.values()),
        sum(r.get("value_role") == "feedback" for r in resources.values()),
        sum(r["readable"] for r in resources.values()), sum(r["writable"] for r in resources.values()),
        state["context"]["remaining_terms"], state["context"]["remaining_blocks"])]
    values.append(float(state["context"]["controller_active"]))
    assert len(values) == len(FEATURE_NAMES) and all(math.isfinite(v) for v in values)
    return values


def equivalence_graph(state, action):
    """Attributed structure for exact equivalence, ignoring every identifier."""
    check = legality(state, action)
    if not check["legal"]:
        raise ValueError("Equivalence requires a legal action")
    graph = nx.DiGraph()
    chosen = {op["id"] for op in _selected(state, action)}
    for resource in state["resources"]:
        attrs = {k: resource[k] for k in ("kind", "width", "read_ports", "write_ports", "readable", "writable", "value_role")}
        graph.add_node(("r", resource["id"]), label=("resource", tuple(sorted(attrs.items()))))
        if resource.get("overwrite_requires"):
            graph.add_edge(("r", resource["id"]), ("g", resource["overwrite_requires"]), label="must_consume_before_overwrite")
    for unit in state["units"]:
        graph.add_node(("u", unit["id"]), label=("unit", unit["kind"], unit["available"], unit["input_width"], unit["accumulator_width"]))
    for group in state["groups"]:
        graph.add_node(("g", group["id"]), label=("atomic_group", group["id"] in action["groups"]))
        for op in group["operations"]:
            graph.add_edge(("g", group["id"]), ("o", op), label="contains")
    for op in state["operations"]:
        key = ("o", op["id"])
        graph.add_node(key, label=("operation", op["kind"], op["id"] in chosen, op.get("result_words", 0)))
        for unit in op["compatible_units"]:
            graph.add_edge(key, ("u", unit), label=("compatible", action["bindings"].get(op["id"]) == unit))
        for ref in op["reads"] + op["writes"]:
            value = ("word", ref["resource"], ref["word"])
            graph.add_node(value, label=("storage_word",))
            graph.add_edge(value, ("r", ref["resource"]), label="stored_in")
        for i, ref in enumerate(op["reads"]):
            # Separate access nodes retain multiple roles to one pre-edge word.
            access = ("read", op["id"], i)
            graph.add_node(access, label=("read", ref.get("role", "operand"), ref.get("port"), ref.get("bit_offset")))
            graph.add_edge(key, access, label="reads")
            graph.add_edge(access, ("word", ref["resource"], ref["word"]), label="value")
        for i, ref in enumerate(op["writes"]):
            access = ("write", op["id"], i)
            graph.add_node(access, label=("write", ref.get("port"), ref.get("bit_offset")))
            graph.add_edge(key, access, label="writes")
            graph.add_edge(access, ("word", ref["resource"], ref["word"]), label="value")
        for dep in op["dependencies"]:
            value = ("dependency", dep["id"])
            graph.add_node(value, label=("dependency", dep["available"], dep["role"]))
            graph.add_edge(value, key, label="needed_before")
    return graph


def equivalent_actions(left_state, left_action, right_state, right_action, *, node_mapping=None):
    if action_features(left_state, left_action) != action_features(right_state, right_action):
        return False
    if left_state == right_state and left_action == right_action:
        return True
    left, right = equivalence_graph(left_state, left_action), equivalence_graph(right_state, right_action)
    if node_mapping is not None:
        # A renaming test already knows its bijection. Verify every label and
        # edge directly instead of rediscovering one among factorial lane symmetries.
        return (set(node_mapping) == set(left) and set(node_mapping.values()) == set(right)
                and len(set(node_mapping.values())) == len(left) and len(left.edges) == len(right.edges)
                and all(data == right.nodes[node_mapping[node]] for node, data in left.nodes(data=True))
                and all(data == right.get_edge_data(node_mapping[src], node_mapping[dst])
                        for src, dst, data in left.edges(data=True)))
    # Generic search is suitable for bounded alternatives. Use a known bijection
    # for large symmetric renaming audits to avoid factorial searches.
    def labelled_edges(graph):
        result = nx.DiGraph()
        result.add_nodes_from(graph.nodes(data=True))
        for index, (src, dst, data) in enumerate(graph.edges(data=True)):
            edge = ("typed_edge", index)
            result.add_node(edge, label=("edge", data["label"]))
            result.add_edge(src, edge)
            result.add_edge(edge, dst)
        return result
    return nx.vf2pp_is_isomorphic(labelled_edges(left), labelled_edges(right), node_label="label")


def rename_state_and_action(state, action, *, reverse=True, include_mapping=False):
    """Deterministic adversarial renaming/reordering for invariance checks."""
    state, action = copy.deepcopy(state), copy.deepcopy(action)
    maps = {key: {row["id"]: f"renamed_{key}_{len(state[key])-i}" for i, row in enumerate(state[key])}
            for key in ("operations", "resources", "units", "groups")}
    for op in state["operations"]:
        op["id"] = maps["operations"][op["id"]]
        op["compatible_units"] = [maps["units"][u] for u in op["compatible_units"]][::-1]
        for ref in op["reads"] + op["writes"]:
            ref["resource"] = maps["resources"][ref["resource"]]
            ref["word"] = "rename_" + ref["word"]
        for dependency in op["dependencies"]:
            dependency["id"] = "rename_" + dependency["id"]
    for group in state["groups"]:
        group["id"] = maps["groups"][group["id"]]
        group["operations"] = [maps["operations"][op] for op in group["operations"]][::-1]
    for resource in state["resources"]:
        resource["id"] = maps["resources"][resource["id"]]
        if resource.get("overwrite_requires"):
            resource["overwrite_requires"] = maps["groups"][resource["overwrite_requires"]]
    for unit in state["units"]:
        unit["id"] = maps["units"][unit["id"]]
    action["groups"] = [maps["groups"][g] for g in action["groups"]][::-1]
    action["bindings"] = {maps["operations"][op]: maps["units"][u] for op, u in action["bindings"].items()}
    if reverse:
        for key in maps:
            state[key].reverse()
    if include_mapping:
        def node_name(node):
            category = {"r": "resources", "u": "units", "o": "operations", "g": "groups"}.get(node[0])
            if category:
                return (node[0], maps[category][node[1]])
            if node[0] == "word":
                return ("word", maps["resources"][node[1]], "rename_" + node[2])
            if node[0] == "dependency":
                return ("dependency", "rename_" + node[1])
            return (node[0], maps["operations"][node[1]], node[2])
        inverse = {category: {new: old for old, new in mapping.items()} for category, mapping in maps.items()}
        # Enumerate the original node keys from the renamed graph, applying the
        # known inverse map. This map is evidence only; no scorer consumes it.
        def original_name(node):
            category = {"r": "resources", "u": "units", "o": "operations", "g": "groups"}.get(node[0])
            if category:
                return (node[0], inverse[category][node[1]])
            if node[0] == "word":
                return ("word", inverse["resources"][node[1]], node[2].removeprefix("rename_"))
            if node[0] == "dependency":
                return ("dependency", node[1].removeprefix("rename_"))
            return (node[0], inverse["operations"][node[1]], node[2])
        original_nodes = [original_name(node) for node in equivalence_graph(state, action)]
        return state, action, {node: node_name(node) for node in original_nodes}
    return state, action
