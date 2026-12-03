"""Meaningful controls for full encoder training, sparse execution and target masking."""
import copy
import random
import sys
from pathlib import Path
from types import MethodType

import pytest
import torch

CAMPAIGN = Path(__file__).resolve().parents[1] / "runs/monolith-architecture-intelligence-v1/training/encoder_campaign"
if not (CAMPAIGN / "train_ppa.py").exists() or not (CAMPAIGN.parent / "source-architecture-conditioned-pilot/checkpoint.pt").exists():
    pytest.skip("Optional local research campaign and pinned hardware fixtures are unavailable", allow_module_level=True)
sys.path.insert(0, str(CAMPAIGN))
from common import RUN, TRAIN, read, checked
from graph_transformer import GraphTransformerBlock
from model_v3 import BASELINE, load_model, masked_example, encode
from efficient import forward as chunk_forward
from sparse_source import compress, install
from benchmark_dense import expand
from efficient import install as chunk_install
from train_ppa import target_loss
from decoder_adapter import actions, grammar, initialize, score


def test_query_chunking_preserves_forward_and_gradients():
    torch.manual_seed(7)
    a = GraphTransformerBlock(32, 4, 64, 0.)
    b = copy.deepcopy(a); b.forward = MethodType(chunk_forward, b)
    x = torch.randn(1, 139, 32); bias = torch.randn(1, 4, 139, 139)
    mask = torch.ones(1, 139, dtype=torch.bool); mask[0, -3:] = False
    ya, yb = a(x, bias, mask), b(x, bias, mask)
    ya.square().mean().backward(); yb.square().mean().backward()
    torch.testing.assert_close(ya, yb, rtol=0, atol=1e-6)
    for p, q in zip(a.parameters(), b.parameters()): torch.testing.assert_close(p.grad, q.grad, rtol=1e-5, atol=1e-6)


def test_hidden_dependencies_and_direct_operation_witnesses_removed():
    saved = torch.load(BASELINE, map_location="cpu", weights_only=False)
    view = read(RUN / "dataset/encoder-structural-training-v4/graphs/struct-000-old.json")
    batch, _, masked, links, labels = masked_example(view, saved["metadata"], "old", random.Random(8))
    assert labels.sum() > 0
    for a, b in links[labels.bool()]:
        assert batch["edge_relation"][0, a, b] == 0
        assert batch["edge_relation"][0, b, a] == 0
    assert (batch["features"][masked] == 0).all()
    assert (batch["feature_mask"][masked] == 0).all()
    assert (batch["node_role"][masked] == 0).all()


def test_missing_latency_and_throughput_have_zero_target_gradient():
    ex = {"target": [.1, -.02, None, None, None], "target_mask": [True, True, False, False, False],
          "timing_feasible": True, "pareto_class": 1}
    values = torch.randn(1, 9, requires_grad=True)
    loss, _ = target_loss(values, ex, torch.zeros(5), torch.ones(5), "cpu")
    loss.backward()
    assert torch.count_nonzero(values.grad[0, 2:5]) == 0
    assert torch.count_nonzero(values.grad[0, :2]) == 2


def test_source_sparse_attention_matches_existing_full_graph_backend():
    checkpoint = torch.load(TRAIN / "source-final-policies-mps-v1/all_development-encoder.pt", map_location="cpu", weights_only=False)
    index = read(RUN / "dataset/verified-circuit-inputs-v5/index.json")
    view = read(checked(index["graphs"]["edit-aes-1"]["graph"]))
    dense = encode([view], checkpoint["metadata"], "source")
    a = load_model(checkpoint).eval(); b = install(copy.deepcopy(a)).eval()
    c = chunk_install(copy.deepcopy(a)).eval()
    sparse = compress(dense)
    ya, yb = a(dense)["graph_embedding"], b(sparse)["graph_embedding"]
    yc = c(expand(sparse, "cpu"))["graph_embedding"]
    ya.square().mean().backward(); yb.square().mean().backward(); yc.square().mean().backward()
    torch.testing.assert_close(ya, yb, rtol=0, atol=2e-6)
    torch.testing.assert_close(ya, yc, rtol=0, atol=2e-6)
    for p, q in zip(a.parameters(), b.parameters()):
        if p.grad is not None: torch.testing.assert_close(p.grad, q.grad, rtol=1e-4, atol=2e-6)
    for p, q in zip(a.parameters(), c.parameters()):
        if p.grad is not None: torch.testing.assert_close(p.grad, q.grad, rtol=1e-4, atol=2e-6)


def test_typed_source_grammar_rejects_repeated_locations_and_incomplete_crc():
    assert grammar("aes", [(0, 2)])[0] == {0: [3]}
    assert grammar("crc", [(0, 3)])[1] == [1]
    assert grammar("crc", [(0, 3), (1, 0)])[0] == {1: [2, 3]}
    model, config = initialize(11)
    assert config["max_steps"] == 3 and config["machine_arguments"] == 24
    memory = torch.zeros(1, 2, 256); mask = torch.ones(1, 2, dtype=torch.bool)
    bad = [{"op": "share_column_parity", "column": 2}, {"op": "share_column_parity", "column": 2}, {"op": "STOP"}]
    with pytest.raises(ValueError, match="Illegal teacher-forced target"): score(model, memory, mask, 0, bad)
