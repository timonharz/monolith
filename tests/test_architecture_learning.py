"""Learner tests use actual admitted upstream observations, never fake sources."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from monolith.architecture_graph import build_architecture, execute_architecture, matmul_workload
from monolith.architecture_learning import (
    _condition, _fit, _normalize, _read_corpus, encode_architectures,
    load_architecture_model, propose_architectures, sample_architecture_decisions,
    train_architecture_model,
)


@pytest.fixture(scope="module")
def authentic_records():
    path = Path(__file__).resolve().parents[1]/"runs/monolith-v0.3/corpus/architectures.jsonl"
    if not path.exists():
        pytest.skip("Prepare the pinned authentic architecture corpus; synthetic source substitutes are forbidden")
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@pytest.fixture(scope="module")
def trained(tmp_path_factory, authentic_records):
    directory = tmp_path_factory.mktemp("authentic-architecture-learner-test")
    old_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        summary = train_architecture_model(authentic_records,directory,epochs=1,hidden=16,batch_size=1,device="cpu")
        yield directory,summary
    finally:
        torch.set_num_threads(old_threads)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_source_admission_and_train_only_vocabulary(authentic_records):
    records,excluded = _read_corpus(authentic_records)
    metadata = _fit(records,11,16)
    training = [record for record in records if record["split"]=="train"]
    assert not excluded
    assert {_ for _ in metadata["vocabulary"]["node_kinds"]} == {node["kind"] for record in training for node in record["nodes"]}
    assert "subtract" not in metadata["vocabulary"]["node_kinds"]
    assert metadata["condition_normalizer"]["observed_counts"][0] == 0
    assert metadata["label_targets"] == []
    assert all(motif["edges"] for motif in metadata["empirical_motifs"]["groups"] if motif["node_count"]>1)


@pytest.mark.parametrize("field",["kind","width","edge","hierarchy","workload"])
def test_physical_mutations_cannot_impersonate_authentic_sources(authentic_records,field):
    records = copy.deepcopy(authentic_records)
    if field=="kind": records[0]["nodes"][0]["kind"]="artificial_computational_primitive"
    elif field=="width": records[0]["nodes"][0]["width"]+=1
    elif field=="edge": records[0]["edges"][0]["width"]+=1
    elif field=="hierarchy": records[0]["hierarchy"][0]["kind"]="invented_hierarchy"
    else: records[0]["workload"]=matmul_workload(4)
    with pytest.raises(ValueError,match="content differs"):
        _read_corpus(records)


def test_generated_examples_are_rejected(authentic_records):
    records = copy.deepcopy(authentic_records)
    records[0]["mode"]="executable"
    with pytest.raises(ValueError,match="authentic observed"):
        _read_corpus(records)


def test_admission_is_explicit_and_family_split_cannot_leak(authentic_records):
    records = copy.deepcopy(authentic_records)
    records[0]["training_eligible"]=False
    accepted,excluded=_read_corpus(records)
    assert len(accepted)==len(records)-1 and len(excluded)==1
    records=copy.deepcopy(authentic_records)
    records[0]["split"]="test"
    with pytest.raises(ValueError,match="leaks"):
        _read_corpus(records)


def test_parallel_source_ports_and_widths_are_preserved(authentic_records):
    records,_=_read_corpus(authentic_records)
    metadata=_fit(records,11,16)
    nvdla=next(record for record in records if record["provenance"]["family"]=="nvdla_cmac")
    batch=encode_architectures([nvdla],metadata)
    assert int(batch["edge_multiplicity"].sum())==len(nvdla["edges"])==62
    assert int(batch["adjacency"].sum())==61
    where=(batch["edge_multiplicity"][0]==2).nonzero().tolist()
    assert len(where)==1
    source,destination=where[0]
    category=metadata["vocabulary"]["edge_kinds"][int(batch["edge_targets"][0,source,destination])]
    assert category=='parallel:[["a",18],["b",18]]'
    assert float(batch["edge_width"][0,source,destination])==pytest.approx(np.log1p(36))


def test_condition_aliases_and_unknown_objective_weights(authentic_records):
    records,_=_read_corpus(authentic_records)
    metadata=_fit(records,11,16)
    canonical=_condition(workload=matmul_workload(4),constraints={"max_compute_units":5,"max_register_bits":4096})
    legacy=_condition(workload=matmul_workload(4),constraints={"max_units":5,"max_storage_bits":4096})
    assert canonical==legacy
    objective=_condition(workload=matmul_workload(8),constraints={"objective":"area"})
    normalized,known=_normalize(objective,metadata["condition_normalizer"])
    assert not known[0] and not known[-1] and not known[-2]
    assert normalized[0]==normalized[-1]==normalized[-2]==0


def test_actual_gradients_reload_unknowns_and_completed_resume(trained,authentic_records):
    directory,summary=trained
    model,metadata=load_architecture_model(summary["checkpoint"],"cpu")
    assert summary["weights_changed"] and summary["weight_delta_l2"]>0
    assert summary["new_gradient_updates"]==4
    expected_unknown=sum(node["kind"] not in metadata["vocabulary"]["node_kinds"]
                         for record in authentic_records if record["split"]=="test" for node in record["nodes"])
    assert summary["controls"]["trained"]["by_split"]["test"]["unknown_nodes"]==expected_unknown
    assert metadata["label_targets"]==[] and model.label_head is None
    before=sha(summary["checkpoint"])
    resumed=train_architecture_model(authentic_records,directory,epochs=1,hidden=16,batch_size=1,device="cpu")
    assert resumed["new_gradient_updates"]==0
    assert sha(summary["checkpoint"])==before


def test_stale_summary_is_rebuilt_from_checkpoint(trained,authentic_records):
    directory,summary=trained
    path=directory/"architecture-training/summary.json"
    original=path.read_text()
    stale=json.loads(original);stale["epochs"]=0;stale["controls"]={}
    path.write_text(json.dumps(stale))
    try:
        repaired=train_architecture_model(authentic_records,directory,epochs=1,hidden=16,batch_size=1,device="cpu")
        assert repaired["epochs"]==1 and repaired["controls"]
        assert repaired["new_gradient_updates"]==0 and repaired["weights_changed"]
        assert repaired["checkpoint_sha256"]==sha(summary["checkpoint"])
    finally:
        path.write_text(original)


@pytest.mark.parametrize("method",["trained","untrained","random","empirical"])
def test_shared_grammar_obeys_canonical_cap_and_computes_result(trained,method):
    _,summary=trained
    sample=sample_architecture_decisions(2,71,method,summary["checkpoint"],{"max_compute_units":3,"max_units":8,"max_banks":6},device="cpu")
    assert sum(sample["decisions"]["unit_counts"].values())<=3
    graph=build_architecture(matmul_workload(2),sample["decisions"],constraints={"max_compute_units":3,"max_banks":6})
    assert execute_architecture(graph,[[1,-1],[2,-2]],[[2,3],[4,5]])==[[-2,-2],[-4,-4]]
    assert sample["decision_trace"]
    assert sample["provenance"]["authentic_source"] is False
    if method=="empirical":
        assert all(sample["provenance"]["sampled_empirical_motif_ids"])


def test_raw_rejections_are_counted_without_retry(trained):
    _,summary=trained
    rows=propose_architectures(summary["checkpoint"],matmul_workload(2),{"max_compute_units":3,"max_banks":3},3,11,device="cpu")
    assert len(rows)==3
    assert all(row["status"]=="rejected" and row["error"] and row["architecture"] is None for row in rows)


def test_supervised_decoder_logits_really_change_composition(trained,tmp_path):
    _,summary=trained
    saved=torch.load(summary["checkpoint"],map_location="cpu",weights_only=False)
    vocabulary=saved["vocabulary"]["node_kinds"]
    paths=[]
    for preferred in ("mul","add"):
        altered=copy.deepcopy(saved)
        bias=altered["state_dict"]["node_head.bias"]
        bias.fill_(-40)
        bias[vocabulary.index(preferred)]=40
        if preferred=="add": bias[vocabulary.index("bank")]=40
        path=tmp_path/(preferred+"-counterfactual.pt")
        torch.save(altered,path);paths.append(path)
    # Counterfactual weight intervention is a software test, not source data or
    # a research training result. Both sides use exactly the same grammar/seed.
    samples=[sample_architecture_decisions(2,19,"trained",path,{"max_compute_units":4,"max_banks":4},device="cpu") for path in paths]
    assert samples[0]["decisions"]["chunk_sizes"]==[[1,1]]*4
    assert samples[1]["decisions"]["chunk_sizes"]==[[2]]*4
    assert samples[0]["decisions"]["unit_counts"]!=samples[1]["decisions"]["unit_counts"]
    assert any("node_logits" in row["supervised_decoder_heads"] for row in samples[0]["decision_trace"])
