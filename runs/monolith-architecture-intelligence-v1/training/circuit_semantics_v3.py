"""Retain declared memory banks and their state dependencies alongside primitive wires."""
from circuit_semantics import *
from circuit_semantics import extract as previous_extract
from graph_ir import _feature_map

SCHEMA = "yosys-source-semantic-view-v3"


def extract(raw, top, identity, provenance):
    view = previous_extract(raw,top,identity,provenance)
    view["source_schema_version"] = SCHEMA
    by_scope = {"source/"+top:top}
    for n in view["nodes"]:
        by_scope[n["parent"]] = n["source_reference"]["module"]
    added, dependencies = [], []
    for scope,module in sorted(by_scope.items()):
        mod = raw["modules"][module]
        memories = mod.get("memories",{})
        for name,description in sorted(memories.items()):
            identifier = scope+"/memory/"+name
            width,depth = description["width"], description["size"]
            node = {"id":identifier,"kind":"rtl:memory_state","parent":scope,"role":"storage",
                    "features":_feature_map({"width":width,"depth":depth,"memory":True,"sequential":True}),
                    "source_reference":{"module":module,"memory":name,"declaration":description}}
            node["semantic_features"] = semantic_features(node)
            added.append(node)
            for primitive in view["nodes"]:
                s = primitive["source_reference"]
                if primitive["parent"] != scope or s.get("parameters",{}).get("MEMID","").lstrip("\\") != name:
                    continue
                typ = s["cell_type"]
                if typ not in {"$memrd_v2","$memwr_v2","$memrd","$memwr","$meminit","$meminit_v2"}:
                    raise ValueError("Unsupported source memory operation")
                reading = typ.startswith("$memrd")
                a,b = (identifier,primitive["id"]) if reading else (primitive["id"],identifier)
                relation = "memory_state_read" if reading else "memory_state_write"
                witnesses=[{"src":a,"dst":b,"module":module,"scope":scope,"bit":i,
                            "source_port":"memory","target_port":"memory","source_index":i,"target_index":i,
                            "source_width":width,"target_width":width,"source_role":relation,"target_role":relation,
                            "connection_kind":"declared_memory_dependency"} for i in range(width)]
                dependencies.append({"src":a,"dst":b,"relation":relation,"width":width,"connections":witnesses,
                                     "wire_geometry":geometry(witnesses),"memory_port":s["parameters"].get("PORTID")})
    view["nodes"].extend(added)
    view["edges"].extend(dependencies)
    view["coverage"].update(declared_memories=len(added),memory_state_dependencies=len(dependencies))
    bound={e["src"] for e in dependencies}|{e["dst"] for e in dependencies}
    for n in view["nodes"]:
        if "MEMID" in n["source_reference"].get("parameters",{}) and n["id"] not in bound:
            raise ValueError("A source memory operation lost its declared storage dependency")
    return view
