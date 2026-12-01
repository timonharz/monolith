"""Explicit pre-decision input for the controlled full-VAE scaling experiment.

The graph below is an inference input, never a trusted training architecture.
It contains the requested computation, committed choices and declared limits.
Unselected choices, native outcomes and future compiler actions are unavailable.
"""
from collections import defaultdict
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

from .architecture_learning import (_condition, _device, _namespace_seed, _normalize,
                                    encode_architectures, load_architecture_model)

VERSION = "monolith-scaling-predecision-v1"
HEADS = ("node_logits", "parent_logits", "edge_presence_logits", "edge_kind_logits", "log_count_prediction")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def task_dag(n, trace):
    """Recover exact chosen operations only after every arithmetic choice exists."""
    chunks, orders, pairs = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in trace:
        name, ctx = row["decision"], row.get("context") or {}
        if name == "chunk_length": chunks[ctx["output"]].append(row["selected"])
        if name == "k_order": orders[ctx["output"]].append(row["selected"])
        if name == "reduction_pair": pairs[ctx["output"]].append(row["selected"])
    if any(sum(chunks[o]) != n or len(orders[o]) != n or len(pairs[o]) != len(chunks[o])-1 for o in range(n*n)):
        return None
    tasks, finals = [], {}
    def task(out, kind, inputs):
        ident = len(tasks)
        tasks.append({"id": ident, "out": out, "kind": kind, "inputs": inputs})
        return f"task/{ident}"
    for out in range(n*n):
        i, j = divmod(out, n); offset = 0; active = []
        for length in chunks[out]:
            value = None
            for k in orders[out][offset:offset+length]:
                refs = {"a": f"input/A/{i*n+k}", "b": f"input/B/{k*n+j}"}
                if value is not None: refs["c"] = value
                value = task(out, "mul" if length == 1 else "mac", refs)
            offset += length; active.append(value)
        # Sampler records combination order; compiler builds the final tree in
        # postorder. Reconstruct that tree, then emit its adds in postorder.
        for a, b in pairs[out]:
            branch = (active[a], active[b])
            active = [x for idx, x in enumerate(active) if idx not in (a, b)] + [branch]
        def emit(value):
            return value if isinstance(value, str) else task(out, "add", {"a": emit(value[0]), "b": emit(value[1])})
        final = emit(active[0]); finals[int(final.split("/")[1])] = out
    return tasks, finals


def context_graph(n, constraints, trace):
    """Name-free numerical semantics with stable bookkeeping identifiers."""
    nodes, edges = [], []
    groups = [{"id": "task", "kind": "module", "parent": None},
              {"id": "resources", "kind": "module", "parent": "task"}]
    def node(identifier, kind, parent="task", **attrs):
        nodes.append({"id": identifier, "kind": kind, "parent": parent, **attrs})
    def edge(src, dst, port, width):
        edges.append({"src": src, "dst": dst, "port": port, "width": width})
    units, banks, chunks, orders = {}, {}, defaultdict(list), defaultdict(list)
    assignments = defaultdict(list)
    for item in trace:
        name, selected, ctx = item["decision"], item["selected"], item.get("context") or {}
        if name == "unit_count": units[ctx["kind"]] = selected
        elif name == "bank_count": banks[ctx["tensor"]] = selected
        elif name == "chunk_length": chunks[ctx["output"]].append(selected)
        elif name == "k_order": orders[ctx["output"]].append(selected)
        elif name.startswith(("unit_assignment_", "bank_assignment_")):
            assignments[name].append(selected)
    for tensor in "AB":
        for index in range(n*n):
            node(f"input/{tensor}/{index}", "interface", width=8, signed=True, depth=1)
    # Logical output dependencies do not commit to an arithmetic grouping.
    product_ids = []
    for out in range(n*n):
        i, j = divmod(out, n)
        group = f"output/{out}"
        groups.append({"id": group, "kind": "module", "parent": "task"})
        node(group + "/sum", "routing", group, width=32, signed=True)
        for k in range(n):
            op = f"product/{out}/{k}"; product_ids.append(op)
            node(op, "mul", group, input_bits=8, payload_bits=8, output_bits=32, width=32, signed=True, latency=1)
            edge(f"input/A/{i*n+k}", op, "a", 8); edge(f"input/B/{k*n+j}", op, "b", 8)
            edge(op, group + "/sum", "data", 32)
        # Only already selected K terms create known feedback links.
        offset = 0
        for length in chunks[out]:
            known = orders[out][offset:offset+length]
            for a, b in zip(known, known[1:]):
                edge(f"product/{out}/{a}", f"product/{out}/{b}", "c", 32)
            offset += length
    exact = task_dag(n, trace)
    if exact is not None:
        # Replace the still-uncommitted mathematical input view with the exact
        # selected operation DAG. No list scheduling or physical reuse yet.
        nodes = [v for v in nodes if not v["id"].startswith("product/")]
        edges = [v for v in edges if not v["src"].startswith("product/") and not v["dst"].startswith("product/")]
        tasks, finals = exact
        for op in tasks:
            ident = f"task/{op['id']}"
            node(ident, "mul" if op["kind"] == "mac" else op["kind"], f"output/{op['out']}",
                 input_bits=32 if op["kind"] == "add" else 8, payload_bits=32 if op["kind"] == "add" else 8,
                 output_bits=32, width=32, signed=True, latency=1)
            for port, source in op["inputs"].items(): edge(source, ident, port, 8 if source.startswith("input/") else 32)
            if op["id"] in finals: edge(ident, f"output/{finals[op['id']]}/sum", "data", 32)
    # Before specialization these are unassigned capacity, not future units.
    for index in range(max(0, int(constraints["max_units"])-sum(units.values()))):
        node(f"available_unit/{index}", "interface", "resources", depth=1, latency=1, width=32)
    for kind, count in units.items():
        for index in range(count):
            node(f"unit/{kind}/{index}", "mul" if kind == "mac" else kind, "resources",
                 width=32, input_bits=8 if kind in {"mac", "mul"} else 32, output_bits=32,
                 payload_bits=8 if kind in {"mac", "mul"} else 32, signed=True, latency=1)
    for index in range(max(0, int(constraints["max_banks"])-sum(banks.values()))):
        node(f"available_bank/{index}", "bank", "resources", width=32, depth=1,
             read_ports=2, write_ports=1, latency=1)
    for tensor, count in banks.items():
        for index in range(count):
            node(f"bank/{tensor}/{index}", "bank", "resources", width=8 if tensor in "AB" else 32,
                 depth=n*n, read_ports=2, write_ports=1, latency=1)
    for name, selected in assignments.items():
        kind = name.rsplit("_", 1)[1]
        for index, value in enumerate(selected):
            if name.startswith("bank_assignment_"):
                target = f"bank/{kind}/{value}"
                if kind in "AB":
                    edge(target, f"input/{kind}/{index}", "data", 8)
                elif kind == "C":
                    edge(f"output/{index}/sum", target, "write", 32)
                else:
                    if exact is None: raise ValueError("Placement precedes complete operation DAG")
                    temporaries = [op["id"] for op in tasks if op["id"] not in finals]
                    edge(f"task/{temporaries[index]}", target, "write", 32)
            else:
                if exact is None: raise ValueError("Unit binding precedes complete operation DAG")
                selected_kind = [op["id"] for op in tasks if op["kind"] == kind]
                edge(f"task/{selected_kind[index]}", f"unit/{kind}/{value}", "data", 32)
    return {"nodes": nodes, "edges": edges, "hierarchy": groups, "labels": {},
            "workload": {"size": n}, "arithmetic": {"input_bits": 8, "accumulator_bits": 32, "signed": True},
            "provenance": {"authentic_source": False, "inference_only": True},
            "decision_information": {"selected_units": units, "selected_banks": banks,
              "max_units": constraints["max_units"], "max_banks": constraints["max_banks"],
              "read_ports_per_bank": 2, "write_ports_per_bank": 1,
              "known_dependency_links": sum(e["port"] == "c" for e in edges),
              "exact_chosen_operation_dag": exact is not None,
              "unknown": ["future choices", "physical addresses/reuse", "native measurements"]}}


class ContextSurface:
    def __init__(self, *, save_contexts=False):
        self.save_contexts = save_contexts
        self.contexts = {}
        self.cached_key = None
        self.forwards = 0

    def begin(self, checkpoint, workload, constraints, seed, method, device):
        self.path = str(checkpoint); self.n = workload["size"]; self.constraints = copy.deepcopy(constraints)
        self.method = method; self.seed = seed; self.slots = 96; self.groups = min(8, constraints["max_units"])
        if method == "untrained":
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            self.path = saved["initial_checkpoint"]
            if hashlib.sha256(Path(self.path).read_bytes()).hexdigest() != saved["initial_checkpoint_sha256"]:
                raise ValueError("Initial checkpoint hash changed")
            checkpoint = self.path
        if method in {"trained", "untrained"}:
            self.model, self.meta = load_architecture_model(checkpoint, device)
            self.device = next(self.model.parameters()).device
            self.model.eval()
            rng = torch.Generator().manual_seed(_namespace_seed(seed, "shared_context_noise"))
            self.gnoise = torch.randn(1, self.model.config.global_latent, generator=rng).to(self.device)
            self.lnoise = torch.randn(1, self.groups, self.model.config.local_latent, generator=rng).to(self.device)
        else:
            self.meta = torch.load(checkpoint, map_location="cpu", weights_only=False)
        return self.meta, None, self.slots, self.groups, self.path

    def describe(self, trace):
        graph = context_graph(self.n, self.constraints, trace)
        key = digest(graph)
        if self.save_contexts:
            self.contexts[key] = graph
        return {"version": VERSION, "graph_sha256": key, "committed_decisions": len(trace),
                "information": graph["decision_information"],
                "learned_input_scope": "Encoder receives task dependency graph, selected units/banks, fixed bank-port limits, and exact committed operation-to-unit/value-to-bank edges after arithmetic grouping is complete"}

    def differentiable(self, graph):
        batch = _device(encode_architectures([graph], self.meta), self.device)
        latent = self.model.encode(batch, sample=False)
        gz = latent["global_mean"] + self.gnoise * (0.5 * latent["global_logvar"]).exp()
        mean = latent["local_mean"].mean(1, keepdim=True)
        variance = latent["local_logvar"].mean(1, keepdim=True)
        lz = mean.expand(-1, self.groups, -1) + self.lnoise * (0.5 * variance).exp()
        return self.model.decode(gz, lz, batch["condition"], self.slots)

    @torch.no_grad()
    def refresh(self, trace):
        graph = context_graph(self.n, self.constraints, trace)
        key = digest(graph)
        if key != self.cached_key:
            decoded = self.differentiable(graph)
            self.output = {k: decoded[k].detach().cpu().numpy()[0] for k in HEADS}
            self.cached_key = key; self.forwards += 1
            if self.save_contexts:
                self.contexts[key] = graph
        return self.output
