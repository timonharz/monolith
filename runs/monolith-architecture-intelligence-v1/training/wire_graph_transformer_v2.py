"""Encode both directions of a connection without depending on edge-list order."""
from collections import defaultdict

from train_graph_transformer import _fit_metadata
from wire_graph_transformer import WireGraphTransformer,transfer
from wire_graph_transformer import encode as previous_encode


def directional_relations(record):
    pairs=defaultdict(set)
    for edge in record["edges"]:
        pairs[edge["src"],edge["dst"]].add("fwd:"+edge["relation"])
        pairs[edge["dst"],edge["src"]].add("rev:"+edge["relation"])
    return {pair:"&".join(sorted(values)) for pair,values in pairs.items()}


def fit_metadata(records,seed):
    meta=_fit_metadata(records,seed)
    kinds={label for row in records if row["split"]=="train" for label in directional_relations(row).values()}
    meta["edge_relations"]={name:i+1 for i,name in enumerate(sorted(kinds))}
    meta["direction_policy"]="Both forward and reverse primitive relations, sorted independently of input order"
    return meta


def encode(records,metadata):
    batch=previous_encode(records,metadata)
    batch["edge_relation"].zero_()
    for i,record in enumerate(records):
        indexes={n["id"]:j for j,n in enumerate(record["nodes"])}
        for (src,dst),label in directional_relations(record).items():
            batch["edge_relation"][i,indexes[src],indexes[dst]]=metadata["edge_relations"].get(label,0)
    return batch
