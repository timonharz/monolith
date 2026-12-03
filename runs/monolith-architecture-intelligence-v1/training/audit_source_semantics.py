"""Independent endpoint and primitive checks against original Yosys hierarchy evidence."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
from build_n4_verified_v18 import checked,read,ref,save
from circuit_graph import SKIP


def signature(w):
    return tuple(w[k] for k in ("src","dst","module","scope","bit","source_port","source_index",
                                "source_width","target_port","target_index","target_width"))


def audit_one(view,raw):
    nodes={n["id"]:n for n in view["nodes"]}
    expected=Counter();primitive_count=0;memory_count=0;scopes=[]
    def descend(name,scope):
        nonlocal primitive_count,memory_count
        mod=raw["modules"][name];drivers,loads=defaultdict(list),defaultdict(list)
        scopes.append(scope);memory_count+=len(mod.get("memories",{}))
        def endpoint(bits,key,pin,driver):
            for i,bit in enumerate(bits):
                (drivers if driver else loads)[bit].append((key,pin,i,len(bits)))
        for port,d in mod.get("ports",{}).items():
            endpoint(d["bits"],scope+"/port/"+port,port,d["direction"]=="input")
        for cell,d in mod.get("cells",{}).items():
            typ=d["type"]
            if typ in SKIP:
                continue
            child=typ in raw["modules"]
            if child:
                descend(typ,scope+"/instance/"+cell)
            else:
                primitive_count+=1
                src=nodes[scope+"/cell/"+cell]["source_reference"]
                for k,expected_value in [("cell_type",typ),("parameters",d.get("parameters",{})),
                    ("connections",d["connections"]),("directions",d["port_directions"])]:
                    if src[k]!=expected_value:
                        raise ValueError("A primitive's semantics changed during extraction")
            for pin,bits in d["connections"].items():
                key=scope+"/instance/"+cell+"/port/"+pin if child else scope+"/cell/"+cell
                direction=raw["modules"][typ]["ports"][pin]["direction"] if child else d["port_directions"][pin]
                endpoint(bits,key,pin,direction=="output")
        for bit,targets in loads.items():
            if isinstance(bit,str):
                drivers[bit].append((scope+"/constant/"+bit,"Y",0,1))
            if not drivers[bit]:
                drivers[bit].append((scope+"/undriven/"+str(bit),"Y",0,1))
            for source in drivers[bit]:
                for target in targets:
                    a,ap,ai,aw=source;b,bp,bi,bw=target
                    expected[(a,b,name,scope,bit,ap,ai,aw,bp,bi,bw)]+=1
    descend(view["source_reference"]["top"],"source/"+view["source_reference"]["top"])
    actual=Counter(signature(w) for e in view["edges"] for w in e["connections"]
                   if w.get("connection_kind")!="declared_memory_dependency")
    if expected!=actual:
        raise ValueError("Model view lost or invented a primitive port-bit incidence")
    if primitive_count!=view["coverage"]["primitive_cells"] or memory_count!=view["coverage"]["declared_memories"]:
        raise ValueError("Primitive or declared-memory coverage differs")
    if set(scopes)!={g["id"] for g in view["groups"]}:
        raise ValueError("Hierarchy coverage differs")
    return {"primitive_cells":primitive_count,"declared_memories":memory_count,"physical_port_bit_connections":sum(actual.values()),
            "module_instances_including_top":len(scopes),"status":"passed"}


def main(index_path,out):
    out.mkdir(parents=True,exist_ok=False)
    index=read(index_path);records={}
    for key,entry in index["graphs"].items():
        records[key]=audit_one(read(checked(entry["graph"])),read(checked(entry["source_hierarchy"])))
    result={"status":"passed","driver":ref(Path(__file__)),"index":ref(index_path),"records":records,
            "graphs":len(records),"primitive_cells":sum(r["primitive_cells"] for r in records.values()),
            "port_bit_connections":sum(r["physical_port_bit_connections"] for r in records.values()),
            "declared_memories":sum(r["declared_memories"] for r in records.values()),
            "graph_to_rtl_reconstruction_supported":False,"method":"independent raw-hierarchy endpoint enumeration",
            "optimizer_updates":0,"new_performance_labels":0}
    save(out/"result.json",result)
    print(result["graphs"],"graphs;",result["port_bit_connections"],"connections; exact semantic audit passed",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--index",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();main(a.index.resolve(),a.out.resolve())
