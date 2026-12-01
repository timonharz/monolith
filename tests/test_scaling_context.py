"""The experimental interface must expose real choices and preserve compilation."""
import copy
import json
from pathlib import Path
from collections import Counter

import pytest
import torch

from monolith.architecture_graph import build_architecture, execute_architecture
from monolith.architecture_learning import sample_architecture_decisions
from monolith.architecture_model import ArchitectureModelConfig, HierarchicalArchitectureVAE
from monolith.scaling_context import ContextSurface, context_graph, task_dag, digest


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    root = Path(__file__).resolve().parents[1]
    path = root / "runs/monolith-scaling-2x2/corpus/D0/metadata.json"
    if not path.exists(): pytest.skip("Run the authentic scaling corpus freeze")
    metadata = json.loads(path.read_text())
    metadata["model_config"]["hidden"] = 12
    torch.manual_seed(97)
    model = HierarchicalArchitectureVAE(ArchitectureModelConfig(**metadata["model_config"]))
    dest = tmp_path_factory.mktemp("scaling-context") / "initial.pt"
    torch.save({**metadata, "state_dict": model.state_dict()}, dest)
    return dest


@pytest.mark.parametrize("seed", [11, 23, 37, 41])
def test_exact_predecision_dag_and_binding_reach_unchanged_compiler(checkpoint, seed):
    provider = ContextSurface()
    raw = sample_architecture_decisions(2, seed, "random", checkpoint, {"max_units": 4, "max_banks": 8},
                                        device="cpu", surface_provider=provider)
    graph = build_architecture(2, raw["decisions"], constraints={"max_units": 4, "max_banks": 8})
    tasks, finals = task_dag(2, raw["decision_trace"])
    assert len(tasks) == len(graph["program"])
    assert Counter(t["kind"] for t in tasks) == Counter(o["op"] for o in graph["program"])
    nodes = {n["id"]: n for n in graph["nodes"]}
    inputs = {}
    outputs = {}
    for n in nodes.values():
        if n["kind"] == "bank" and n.get("tensor"):
            for addr, index in n["tensor_indices"].items():
                ref = {"bank": n["id"], "addr": int(addr)}
                if n["tensor"] == "C": outputs[index] = ref
                else: inputs[f"input/{n['tensor']}/{index}"] = ref
    dests = {}; temp_index = 0; addresses = Counter()
    for op in tasks:
        if op["id"] in finals: dst = outputs[finals[op["id"]]]
        else:
            bank = "temp" + str(raw["decisions"]["bank_assignments"]["temp"][temp_index]); temp_index += 1
            dst = {"bank": bank, "addr": addresses[bank]}; addresses[bank] += 1
        dests[f"task/{op['id']}"] = dst
    by_dest = {(o["dst"]["bank"], o["dst"]["addr"]): o for o in graph["program"]}
    for op in tasks:
        dst = dests[f"task/{op['id']}"]
        actual = by_dest[dst["bank"], dst["addr"]]
        assert actual["op"] == op["kind"]
        for port, source in op["inputs"].items():
            assert actual[port] == (inputs[source] if source.startswith("input/") else dests[source])
    final_input = context_graph(2, {"max_units": 4, "max_banks": 8}, raw["decision_trace"])
    assert final_input["decision_information"]["exact_chosen_operation_dag"]
    assert all(n["read_ports"] == 2 and n["write_ports"] == 1 for n in final_input["nodes"] if n["kind"] == "bank")
    a, b = [1, -2, 3, 4], [5, 6, -7, 8]
    result = execute_architecture(graph, a, b)
    assert result == [[19, -10], [-13, 50]]


def test_interface_extension_is_opt_in_and_original_choices_unchanged(checkpoint):
    kw = dict(matrix_size=2, seed=11, method="random", checkpoint=checkpoint,
              constraints={"max_units": 4, "max_banks": 8}, device="cpu")
    old = sample_architecture_decisions(**kw)
    contextual = sample_architecture_decisions(**kw, surface_provider=ContextSurface())
    assert old["decisions"] == contextual["decisions"]
    with pytest.raises(ValueError): sample_architecture_decisions(**{**kw, "matrix_size": 3})


def test_action_override_cannot_change_legal_option_count(checkpoint):
    with pytest.raises(ValueError, match="identical admissible"):
        sample_architecture_decisions(2, 11, "random", checkpoint, {"max_units": 4, "max_banks": 8},
                                      device="cpu", choice_policy=lambda *args: [])


def test_prefix_has_no_future_decisions_or_native_answers(checkpoint):
    provider = ContextSurface()
    raw = sample_architecture_decisions(2, 11, "random", checkpoint, {"max_units": 4, "max_banks": 8},
                                        device="cpu", surface_provider=provider)
    first = raw["decision_trace"][0]
    empty = context_graph(2, {"max_units": 4, "max_banks": 8}, [])
    assert first["predecision_context"]["graph_sha256"] == digest(empty)
    assert not empty["decision_information"]["exact_chosen_operation_dag"]
    assert empty["decision_information"]["selected_units"] == {}
    assert "native" not in json.dumps(empty["nodes"])


def test_predecision_dependencies_and_capacity_change_neural_scores(checkpoint):
    torch.set_num_threads(2)
    provider = ContextSurface()
    provider.begin(checkpoint, {"size": 2}, {"max_units": 4, "max_banks": 8}, 11, "trained", "cpu")
    graph = context_graph(2, {"max_units": 4, "max_banks": 8}, [])
    first = provider.differentiable(graph)
    modified = copy.deepcopy(graph); modified["edges"].pop(0)
    second = provider.differentiable(modified)
    assert not torch.equal(first["node_logits"], second["node_logits"])
    sum(first[k].square().mean() for k in ("node_logits", "parent_logits", "edge_presence_logits", "edge_kind_logits", "log_count_prediction")).backward()
    assert provider.model.local_layers[0].in_projection.weight.grad is not None
    assert provider.model.node_head.weight.grad is not None
    assert provider.model.feature_head.weight.grad is None
