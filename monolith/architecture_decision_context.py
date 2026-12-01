"""Execution facts available before choosing temporary-bank count.

These are inputs to an optional decision scorer, not new VAE weights or source
training labels. They describe dependency-ready work and port capacity without
asking a compiler for a cycle or using the eventual latency as an input feature.
"""
from __future__ import annotations

from collections import Counter
import copy
from itertools import combinations


def temporary_bank_input(matrix_size, chunk_sizes, k_orders, unit_counts,
                         bank_counts, options, base_scores, *, read_ports=2, write_ports=1):
    """Find a concrete independent product pair before placements are chosen.

The pair's reads fit even if each tensor is placed into a single bank. Different
temporary banks can therefore remove its write-capacity bottleneck, although a
bank-count choice alone does not guarantee suitable later placements.
    """
    if matrix_size < 2 or read_ports < 1 or write_ports < 1:
        raise ValueError("Expected matrix size >= 2 and positive bank ports")
    if len(chunk_sizes) != matrix_size ** 2 or len(k_orders) != len(chunk_sizes):
        raise ValueError("Expected one decomposition and K order per output")
    if len(options) != len(base_scores) or not options or any(value < 1 for value in options):
        raise ValueError("Bank-count options and scores must be aligned")
    ready = []
    for output, (chunks, order) in enumerate(zip(chunk_sizes, k_orders)):
        if (not chunks or any(length < 1 for length in chunks) or sum(chunks) != matrix_size
                or sorted(order) != list(range(matrix_size))):
            raise ValueError("Invalid decomposition or K order")
        row, column = divmod(output, matrix_size)
        offset = 0
        for chunk, length in enumerate(chunks):
            # Every standalone product is ready; a MAC chain's first product
            # has a constant seed. Subsequent products depend on earlier ones.
            ks = order[offset:offset + 1]
            for k in ks:
                ready.append({"output_index": output, "k": k, "chunk_index": chunk,
                              "kind": "mul" if length == 1 else "mac", "dependencies": [],
                              "reads": {"A": row * matrix_size + k, "B": k * matrix_size + column},
                              "destination_tensor": "temp"})
            offset += length
    witness = None
    for pair in combinations(ready, 2):
        needed = Counter(op["kind"] for op in pair)
        if any(unit_counts.get(kind, 0) < count for kind, count in needed.items()):
            continue
        requested = {tensor: sorted({op["reads"][tensor] for op in pair}) for tensor in ("A", "B")}
        if any(len(indices) > read_ports for indices in requested.values()):
            continue
        witness = {"operations": list(pair), "units_needed_by_kind": dict(needed),
                   "tensor_read_indices": requested, "read_ports_fit_for_any_placement": True,
                   "distinct_temporary_writes": 2}
        break
    demand = 2 if witness else 0
    return {
        "schema": "temporary-bank-choice-input-v1", "decision": "bank_count", "tensor": "temp",
        "matrix_size": matrix_size, "unit_counts": copy.deepcopy(unit_counts),
        "previous_bank_counts": copy.deepcopy(bank_counts),
        "bank_ports": {"read": read_ports, "write": write_ports},
        "dependency_ready_products": ready, "independent_pair": witness,
        "options": list(options), "base_scores": [float(score) for score in base_scores],
        "candidate_features": [{"bank_count": count, "total_write_ports": count * write_ports,
                                "independent_pair_write_demand": demand,
                                "unavoidable_serialized_writes": max(0, demand - count * write_ports)}
                               for count in options],
        "known_at_decision": ["K partitions", "K orders", "unit counts", "earlier bank counts", "fixed bank ports"],
        "not_yet_known": ["unit assignments", "bank assignments", "addresses", "compiler cycles"],
        "scope": "One feasible pair witnesses unavoidable capacity loss. Enough banks alone does not guarantee parallel placement.",
        "source": "Current proposal state; no post-compilation outcomes or fabricated source labels.",
    }


def capacity_witness_scores(decision_input):
    """Opt-in, parameter-free diagnostic consumer of the new scorer input.

This is an explicit engineering rule, not a trained policy. Preserve the base
scores unless one candidate can accommodate the witnessed pair. Suppressed
scores remain finite for the existing sampler. Its probability floor remains.
    """
    scores = list(decision_input["base_scores"])
    if not decision_input["independent_pair"]:
        return scores
    deficits = [row["unavoidable_serialized_writes"] for row in decision_input["candidate_features"]]
    if all(deficit > 0 for deficit in deficits):
        return scores
    floor = min(scores) - 100.0
    return [floor if deficit else score for score, deficit in zip(scores, deficits)]
