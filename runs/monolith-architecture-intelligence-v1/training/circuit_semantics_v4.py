"""Keep bit positions tied to individual primitive operand pins in the numeric view."""
from circuit_semantics_v3 import *
from circuit_semantics_v3 import extract as previous_extract, SEMANTIC_FEATURES as BASE_FEATURES

SCHEMA = "yosys-source-semantic-view-v4"
SEMANTIC_FEATURES = BASE_FEATURES + tuple(f"input_{p}_{v}" for p in PINS for v in
    ("source_center","target_center","source_span","target_span","source_density","target_density","known")) + ("memory_port_index","memory_port_known")


def extract(raw,top,identity,provenance):
    view=previous_extract(raw,top,identity,provenance)
    incoming=defaultdict(list)
    for edge in view["edges"]:
        for w in edge["connections"]:
            if w.get("connection_kind") != "declared_memory_dependency":
                incoming[edge["dst"],w["target_port"]].append(w)
    for n in view["nodes"]:
        values=[]
        for pin in PINS:
            w=incoming[n["id"],pin] if n["source_reference"].get("cell_type") else []
            values.extend(geometry(w)+[1.] if w else [0.]*7)
        port=n["source_reference"].get("parameters",{}).get("PORTID")
        values += [math.log1p(int(binary(port),2)) if port else 0.,float(port is not None)]
        n["semantic_features"].extend(values)
    view["semantic_feature_names"]=list(SEMANTIC_FEATURES)
    view["source_schema_version"]=SCHEMA
    return view
