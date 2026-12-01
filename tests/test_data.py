import copy
import json
import random

import pytest

from monolith.data import (
    FAMILIES, MUTATIONS, _assign_splits, _seed_graph, _TopologyGroups,
    append_training_records, generate_dataset, load_records, mutate,
    random_architecture,
)
from monolith.graph import Architecture, Edge, GraphIndex, Node, isomorphic, validate_graph
from monolith.workload import ResourceBudget, Workload


def test_seed_families_are_valid_and_different():
    index = GraphIndex()
    for family in FAMILIES:
        graph = _seed_graph(random.Random(3), 24, family)
        assert not validate_graph(graph)
        assert graph.metadata["family"] == family
        index.add(graph)
    assert len(index) >= 4


def test_mutations_are_not_parameter_only_or_fixed_menu():
    seed = _seed_graph(random.Random(3), 24, "heterogeneous")
    different = set()
    for operation in MUTATIONS:
        proposals = [mutate(seed, random.Random(n), operation=operation) for n in range(15)]
        assert all(len(graph.nodes) <= 24 for graph in proposals)
        assert all(graph.metadata["lineage"][-1]["operation"] == operation for graph in proposals)
        if any(not isomorphic(seed, graph) for graph in proposals):
            different.add(operation)
    assert {"split_stage", "replicate_branch", "rewire_path", "relocate_storage", "compose"} <= different


def test_random_proposals_reproducible_and_bounded():
    left, right = random.Random(29), random.Random(29)
    a = [random_architecture(left, max_nodes=12).to_dict() for _ in range(30)]
    b = [random_architecture(right, max_nodes=12).to_dict() for _ in range(30)]
    assert a == b
    assert all(len(graph["nodes"]) <= 12 for graph in a)


def test_topology_variants_and_renumberings_stay_in_same_split():
    graph = _seed_graph(random.Random(4), 24, "vector_parallel")
    variant = copy.deepcopy(graph)
    storage = next(n for n in variant.nodes if n.kind == "scratchpad")
    storage.attrs["capacity"] = 1048576
    ids = {node.id: 100 - node.id for node in graph.nodes}
    renamed = Architecture([Node(ids[n.id], n.kind, n.attrs) for n in graph.nodes],
                           [Edge(ids[e.src], ids[e.dst], e.bandwidth, e.kind) for e in graph.edges])
    groups = _TopologyGroups()
    records = [{"topology_group": groups.group(g), "architecture": g.to_dict()} for g in (graph, variant, renamed)]
    _assign_splits(records, seed=42, holdout_family=None)
    assert len(groups) == 1
    assert len({record["split"] for record in records}) == 1


def test_generate_reproducible_evaluated_corpus_and_splits(tmp_path):
    first = generate_dataset(48, 42, tmp_path / "first", smoke=True)
    second = generate_dataset(48, 42, tmp_path / "second", smoke=True)
    assert first["complete"] and first["distinct_configurations"] == 48
    assert first["distinct_topologies"] > 15
    assert first["evaluator_calls"] >= 48
    assert (tmp_path / "first/data/dataset.jsonl").read_bytes() == (tmp_path / "second/data/dataset.jsonl").read_bytes()
    records = load_records(tmp_path / "first")
    assert {r["split"] for r in records} == {"train", "validation", "test"}
    grouped = {}
    for record in records:
        assert record["evaluation"]["feasible"]
        assert record["lineage"]
        assert record["evaluator_version"]
        assert record["condition"]["area_budget"] == record["budget"]["max_area"]
        grouped.setdefault(record["topology_group"], set()).add(record["split"])
    assert all(len(splits) == 1 for splits in grouped.values())
    assert len(load_records(tmp_path / "first", split="val")) == first["split_records"]["validation"]


def test_holdout_family_and_user_conditions(tmp_path):
    summary = generate_dataset(30, 8, tmp_path, holdout_family="matrix_oriented",
                               resource_budget=ResourceBudget(max_area=10000, offchip_bandwidth=64),
                               workloads=[Workload(kind="elementwise", size=777)])
    assert summary["complete"]
    records = load_records(tmp_path)
    heldout_records = [r for r in records if "matrix_oriented" in r["architecture"]["metadata"]["families"]]
    assert heldout_records and all(r["split"] == "test" for r in heldout_records)
    assert all(r["workload"]["size"] == 777 and r["budget"]["offchip_bandwidth"] == 64 for r in records)
    assert all(r["budget"]["max_area"] <= 10000 for r in records)
    assert len({r["budget"]["max_area"] for r in records}) > 1


def test_retry_cap_reports_shortfall(tmp_path):
    summary = generate_dataset(30, 42, tmp_path, max_attempts=1)
    assert summary["raw_proposals"] == 1
    assert summary["shortfall"] >= 29
    assert not summary["complete"]


def test_feedback_preserves_heldout_records_and_domains(tmp_path):
    generate_dataset(32, 42, tmp_path / "first")
    generate_dataset(24, 83, tmp_path / "second")
    existing = load_records(tmp_path / "first")
    frozen = [r for r in existing if r["split"] != "train"]
    heldout_variant = copy.deepcopy(frozen[0])
    for node in heldout_variant["architecture"]["nodes"]:
        if node["kind"] == "scratchpad":
            node["attrs"]["capacity"] = 1048576
    unseen = copy.deepcopy(load_records(tmp_path / "second")[0])
    unseen["workload"]["kind"] = "matmul"
    unseen["workload"]["m"] = 96
    candidate = next(r for r in load_records(tmp_path / "second")
                     if not any(isomorphic(Architecture.from_dict(r["architecture"]), Architecture.from_dict(h["architecture"]))
                                for h in frozen))
    result = append_training_records(tmp_path / "first", [heldout_variant, unseen, candidate])
    assert result["heldout_topology_rejected"] >= 1
    assert result["heldout_workload_rejected"] == 1
    assert result["appended"] == 1
    records = load_records(tmp_path / "first")
    assert frozen == [r for r in records if r["split"] != "train"]
    assert records[-1]["split"] == "train"


def test_invalid_generation_arguments(tmp_path):
    with pytest.raises(ValueError, match="positive"):
        generate_dataset(0, 42, tmp_path)
    with pytest.raises(ValueError, match="at least one"):
        generate_dataset(1, 42, tmp_path, workloads=[])
    with pytest.raises(ValueError, match="max_nodes"):
        random_architecture(random.Random(0), max_nodes=2)
