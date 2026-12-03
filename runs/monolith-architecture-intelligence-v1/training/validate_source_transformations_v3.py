"""Re-elaborate harmless source changes and compare independent bit-incidence graphs."""
import argparse
import re
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
RUN=HERE.parent
sys.path.insert(0,str(RUN/"source-expansion/secworks-encipher-comparison"))
from aes_models import EDA,checked,execute,read,ref,save
from monolith.real_eda import elaborate_rtl
from monolith.rtl_graph import extract_yosys_graph,modules_isomorphic,module_fingerprint
from circuit_graph import extract

CASES={"aes":("aes-11",0),"uart":("uart-10",0),"crc":("crc-7-reduction-loop",1)}


def rename_identifiers(source,mapping):
    tokens=re.compile(r"//[^\n]*|/\*[\s\S]*?\*/|\"(?:\\.|[^\"\\])*\"|(?:\d+\s*)?'[sS]?[bBoOdDhH]\s*[0-9a-fA-F_xXzZ?]+|\\\S+|[A-Za-z_$][A-Za-z_0-9$]*")
    return tokens.sub(lambda match:mapping.get(match.group(0),match.group(0)),source)


def change(source,kind):
    if kind=="format":
        return "".join("    "+line for line in source.splitlines(keepends=True)),{}
    if kind=="comments":
        return "/* Representation invariant source comment. */\n"+source+"\n// End of diagnostic copy.\n",{}
    before=source
    declarations=list(re.finditer(r"(?m)^[ \t]*(?:reg|wire)[ \t]+(?:\[[^\]\n]+\][ \t]+)?([A-Za-z_][A-Za-z_0-9]*)[^;\n]*;",before))
    if len(declarations)<2:
        raise ValueError("No suitable independent declaration pair")
    pairs=[(a,b) for a,b in zip(declarations,declarations[1:])
           if not re.sub(r"/\*.*?\*/|//[^\n]*", "", source[a.end():b.start()], flags=re.S).strip()]
    if not pairs:
        raise ValueError("No adjacent declaration pair in the same scope")
    first,second=pairs[0]
    if kind=="rename":
        mapping={m.group(1):f"representation_internal_{i}" for i,m in enumerate((first,second))}
        result=source
        for old,new in mapping.items():
            if re.search(r"\b"+new+r"\b",source):
                raise ValueError("Rename collision")
            result=rename_identifiers(result,{old:new})
        return result,{"renamed_signals":mapping}
    if kind=="declarations":
        return source[:first.start()]+second.group(0)+source[first.end():second.start()]+first.group(0)+source[second.end():],{
            "reordered_declarations":[first.group(0),second.group(0)]}
    raise ValueError(kind)


def one(family,kind,out):
    rows=[__import__("json").loads(line) for line in (RUN/"dataset/verified-generated-search-outcomes-v2/outcomes.jsonl").read_text().splitlines()]
    row=next(r for r in rows if r["id"]==CASES[family][0])
    index=CASES[family][1]
    old_graph=read(checked(row["graph"]))
    top=old_graph["source_top"]
    original=read(checked(row["hierarchy"]))
    files=list(map(checked,row["sources"]))
    out.mkdir(parents=True,exist_ok=False)
    transformed,detail=change(files[index].read_text(),kind)
    if transformed==files[index].read_text():
        raise ValueError("No source change was applied")
    file=out/files[index].name
    file.write_text(transformed)
    files[index]=file
    result={"family":family,"kind":kind,"parent":row["physical_receipt"],"input_sources":row["sources"],
            "modified_source":ref(file),"transformation":detail,"driver":ref(Path(__file__)),
            "new_performance_labels":0,"training_eligible":False}
    el=elaborate_rtl(files,top,out/"elaboration",frontend="slang",tool_root=EDA.parent,timeout=60)
    result["elaboration"]=ref(out/"elaboration/result.json")
    if el["status"]!="complete":
        result["status"]="elaboration_failed"
        save(out/"result.json",result)
        return
    modified=read(Path(el["hierarchical_json"]))
    prov={**old_graph["provenance"],"source_id":family,"design_id":family+"-invariance"}
    left=extract_yosys_graph(original,prov,top)
    right=extract_yosys_graph(modified,prov,top)
    exact=modules_isomorphic(left,top,right,top)
    result.update(status="passed" if exact else "structural_mismatch",exact_bit_incidence_isomorphism=exact,
        original_fingerprint=module_fingerprint(left,top),modified_fingerprint=module_fingerprint(right,top),
        original_counts=left["counts"],modified_counts=right["counts"],original_hierarchy=row["hierarchy"],
        modified_hierarchy=ref(Path(el["hierarchical_json"])))
    view=extract(modified,top,family+"-"+kind,prov)
    save(out/"circuit-view.json",view)
    result["circuit_view"]=ref(out/"circuit-view.json")
    save(out/"result.json",result)
    print(family,kind,result["status"],flush=True)


def campaign(out):
    out.mkdir(parents=True,exist_ok=False)
    records={}
    for family in CASES:
        for kind in ("format","comments","rename","declarations"):
            key=family+"-"+kind
            work=out/key
            job=execute([sys.executable,Path(__file__),"--family",family,"--kind",kind,"--out",work],out,key+".log",120)
            output=work/"result.json"
            records[key]={"job":job,"receipt":ref(output) if output.is_file() else None,
                          "status":read(output)["status"] if output.is_file() else job["status"]}
            save(out/"progress.json",records)
    passed=all(v["status"]=="passed" for v in records.values())
    save(out/"result.json",{"status":"passed" if passed else "unresolved","driver":ref(Path(__file__)),
        "cases":records,"harmless_source_transformations":len(records),"optimizer_updates":0,"new_performance_labels":0})
    print("source invariance",sum(v["status"]=="passed" for v in records.values()),"/",len(records),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--family",choices=CASES)
    p.add_argument("--kind",choices=("format","comments","rename","declarations"))
    a=p.parse_args()
    if a.family:
        one(a.family,a.kind,a.out.resolve())
    else:
        campaign(a.out.resolve())
