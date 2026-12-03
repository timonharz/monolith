"""Model views of every source primitive, retaining hierarchy and exact port-bit witnesses."""
import copy
import hashlib
import json
from collections import defaultdict
from statistics import mean

from graph_ir import _feature_map, _role
from monolith.rtl_graph import cell_semantics

WIRE_FEATURES = ("source_center","target_center","source_span","target_span","source_occupancy","target_occupancy")
SKIP = {"$scopeinfo","$assert","$assume","$cover","$check","$print"}


def geometry(witnesses,reverse=False):
    axes = []
    for tag in ("source","target"):
        groups = defaultdict(list)
        for w in witnesses:
            groups[w[tag+"_port"],w[tag+"_width"]].append(w[tag+"_index"])
        centers, spans, density = [], [], []
        for (_,width),indices in groups.items():
            if width<1 or min(indices)<0 or max(indices)>=width:
                raise ValueError("Port-bit witness is outside its source declaration")
            centers.append(mean((x+.5)/width for x in indices))
            spans.append((max(indices)-min(indices)+1)/width)
            density.append(len(set(indices))/width)
        axes.append([mean(centers),mean(spans),mean(density)])
    if reverse:
        axes.reverse()
    return [v for pair in zip(*axes,strict=True) for v in pair]


def extract(raw,top,identity,provenance):
    modules=raw["modules"]
    if top not in modules:
        raise ValueError("Missing selected RTL top")
    nodes,groups,hierarchy,connections=[],[],[],[]
    counts=defaultdict(int)
    def node(identifier,kind,parent,record,source):
        nodes.append({"id":identifier,"kind":kind,"parent":parent,"role":_role(kind,record.get("role"),
            sequential=record.get("sequential",False),semantic=record.get("semantic_class")),
            "features":_feature_map(record),"source_reference":source})
    def descend(name,scope,ancestors,parent=None):
        if name in ancestors:
            raise ValueError("Recursive RTL hierarchy")
        mod=modules[name]
        groups.append({"id":scope,"kind":"arch:module","parent":parent})
        if parent:
            hierarchy.append([parent,scope])
        ports={}
        drivers,loads=defaultdict(list),defaultdict(list)
        def endpoint(bits,identifier,port,direction,role):
            if direction not in ("input","output"):
                raise ValueError("Unknown or bidirectional port")
            target=drivers if direction=="output" else loads
            for index,bit in enumerate(bits):
                target[bit].append({"node":identifier,"port":port,"index":index,"width":len(bits),"role":role})
        for port,description in sorted(mod.get("ports",{}).items()):
            identifier=scope+"/port/"+port
            direction=description["direction"]
            bits=description["bits"]
            node(identifier,"arch:interface",scope,{"width":len(bits),"role":direction,"signed":bool(description.get("signed",0))},
                 {"module":name,"port":port,"bits":bits})
            ports[port]=identifier
            endpoint(bits,identifier,port,{"input":"output","output":"input"}.get(direction,direction),"interface")
        for cell,details in sorted(mod.get("cells",{}).items()):
            typ=details["type"]
            if typ in SKIP:
                counts["metadata_cells"]+=1
                continue
            if typ in modules:
                children=descend(typ,scope+"/instance/"+cell,(*ancestors,name),scope)
                counts["module_instances"]+=1
                for port,bits in details["connections"].items():
                    declaration=modules[typ]["ports"][port]
                    if len(bits)!=len(declaration["bits"]):
                        raise ValueError("Unbound parameterized child port")
                    endpoint(bits,children[port],port,declaration["direction"],"interface")
                continue
            counts["primitive_cells"]+=1
            identifier=scope+"/cell/"+cell
            semantics=cell_semantics(typ)
            spec={}
            for pin,bits in sorted(details["connections"].items()):
                direction=details.get("port_directions",{}).get(pin,"unknown")
                if direction not in ("input","output"):
                    raise ValueError("Primitive direction is unknown")
                control=pin.upper() in {"CLK","C","ARST","SRST","ALOAD","EN","CE","CLR","SET"}
                role="control" if control else ("write" if semantics["sequential"] and direction=="input" else "data")
                spec[pin]={"width":len(bits),"direction":direction}
                endpoint(bits,identifier,pin,direction,role)
            record={**semantics,"ports":spec,"parameters":details.get("parameters",{}),
                    "input_width":sum(p["width"] for p in spec.values() if p["direction"]=="input"),
                    "output_width":sum(p["width"] for p in spec.values() if p["direction"]=="output"),
                    "memory":semantics["semantic_class"]=="memory"}
            node(identifier,"rtl:"+typ,scope,record,{"module":name,"cell":cell,"cell_type":typ,
                 "parameters":details.get("parameters",{}),"connections":details["connections"],"directions":details["port_directions"]})
        for bit in sorted(loads,key=str):
            if isinstance(bit,str):
                if bit not in ("0","1","x","z"):
                    raise ValueError("Unknown constant symbol")
                identifier=scope+"/constant/"+bit
                node(identifier,"rtl:constant_"+bit,scope,{"width":1,"role":"logic","sequential":False},
                     {"module":name,"constant":bit})
                drivers[bit].append({"node":identifier,"port":"Y","index":0,"width":1,"role":"constant"})
                counts["constant_nodes"]+=1
            if bit not in drivers:
                identifier=scope+"/undriven/"+str(bit)
                node(identifier,"rtl:undriven",scope,{"width":1,"role":"interface"},
                     {"module":name,"bit":bit,"unconstrained_source":True})
                drivers[bit].append({"node":identifier,"port":"Y","index":0,"width":1,"role":"unconstrained"})
                counts["undriven_source_bits"]+=1
            for source in drivers[bit]:
                for target in loads[bit]:
                    connections.append({"src":source["node"],"dst":target["node"],"module":name,"scope":scope,"bit":bit,
                        **{"source_"+k:source[k] for k in ("port","index","width","role")},
                        **{"target_"+k:target[k] for k in ("port","index","width","role")}})
        return ports
    descend(top,"source/"+top,())
    paired=defaultdict(list)
    for witness in connections:
        paired[witness["src"],witness["dst"],witness["source_role"]+"->"+witness["target_role"]].append(witness)
    edges=[{"src":src,"dst":dst,"relation":rel,"width":len(w),"connections":w,"wire_geometry":geometry(w)}
           for (src,dst,rel),w in sorted(paired.items())]
    return {"schema_version":"monolith-universal-hw-graph-v1","source_schema_version":"yosys-full-primitive-view-v1",
        "record_id":identity,"split":"deferred_family_holdout","provenance":copy.deepcopy(provenance),
        "source_reference":{"hierarchy_sha256":hashlib.sha256(json.dumps(raw,sort_keys=True).encode()).hexdigest(),"top":top},
        "nodes":nodes,"edges":edges,"groups":groups,"hierarchy_edges":hierarchy,"condition":{"values":{}},
        "measurement_labels":{},"coverage":dict(counts),"wire_feature_names":list(WIRE_FEATURES)}
