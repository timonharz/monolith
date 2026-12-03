"""Check six source-level topology changes with independent algebra proofs and actual model inputs."""
import argparse
import sys
from pathlib import Path

import torch
HERE=Path(__file__).resolve().parent
RUN=HERE.parent
sys.path.insert(0,str(RUN/"source-expansion/secworks-mixcolumns-search"))
from prepare_menu import EDA,checked,emit,miter,read,ref,save
from monolith.real_eda import elaborate_rtl
from monolith.rtl_graph import extract_yosys_graph,module_fingerprint
from circuit_graph import extract
from audit_existing_representation import fingerprint
from graph_transformer import GraphTransformerConfig
from wire_graph_transformer_v6 import WireGraphTransformer,encode


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    menu_file=RUN/"search/secworks-mixcolumns-source-v1/result.json"
    menu=read(menu_file)
    source=checked(menu["programs"]["0"]["emitted_rtl"]).read_text()
    def replace_once(old,new):
        if source.count(old)!=1:
            raise ValueError(f"Unrecognized pinned source fragment {old}")
        return source.replace(old,new,1)
    cases={
        "baseline":(source,"proved"),
        "replace_logic_operation":(replace_once("{op[6 : 0], 1'b0} ^","{op[6 : 0], 1'b0} |"),"counterexample"),
        "change_bit_slice":(replace_once("op[6 : 0]","op[7 : 1]"),"counterexample"),
        "change_fanout":(replace_once("ws1 = mixw(w1);","ws1 = mixw(w0);"),"counterexample"),
        "change_operator_dependency":(replace_once("gm2(b0) ^ gm3(b1) ^ b2      ^ b3","gm2(b0) ^ gm3(b1) ^ b3      ^ b3"),"counterexample"),
        "share_one_column":(emit(source,[{"op":"share_column_parity","column":0},{"op":"STOP"}]),"proved"),
        "equivalent_four_column_structure":(emit(source,[{"op":"share_column_parity","column":i} for i in range(4)]+[{"op":"STOP"}]),"proved"),
    }
    initial_file=HERE/"circuit-mps-preflight-v6/initial.pt"
    checkpoint=torch.load(initial_file,map_location="cpu",weights_only=False)
    model=WireGraphTransformer(GraphTransformerConfig(**checkpoint["model_config"])).eval().requires_grad_(False)
    model.load_state_dict(checkpoint["state_dict"],strict=True)
    metadata=checkpoint["metadata"]
    records={}
    original_vector=None
    for name,(text,expected) in cases.items():
        work=out/name
        work.mkdir()
        original=work/"copied-rtl.v"
        original.write_text(text)
        proof=miter(work/"proof",source,text,expected=="counterexample")
        proof_object=read(checked(proof))
        if proof_object["status"]!=expected:
            raise ValueError(f"Semantic control failed {name}")
        # This source is the exact function compiled by the universal algebra miter.
        files=[checked(proof_object["miter"])]
        el=elaborate_rtl(files,"edited",work/"elaboration",frontend="slang",tool_root=EDA.parent,timeout=60)
        if el["status"]!="complete":
            raise ValueError("Source elaboration failed")
        raw=read(Path(el["hierarchical_json"]))
        provenance={"family":"secworks_aes","design_id":name,"source_id":"structural_control",
                    "authentic_source":False,"augmentation":True,"training_eligible":False}
        lossless=extract_yosys_graph(raw,provenance,"edited")
        view=extract(raw,"edited",name,provenance)
        inputs=encode([view],metadata)
        with torch.inference_mode():
            vector=model(inputs)["graph_embedding"][0]
        if original_vector is None:
            original_vector=vector.clone()
        save(work/"circuit-view.json",view)
        records[name]={"rtl":ref(original),"algebra":proof,"expected_semantic_result":expected,
            "elaboration":ref(work/"elaboration/result.json"),"graph":ref(work/"circuit-view.json"),
            "primitive_fingerprint":module_fingerprint(lossless,"edited"),"model_input_sha256":fingerprint(inputs),
            "embedding_change":(vector-original_vector).abs().max().item(),"nodes":len(view["nodes"]),
            "new_performance_label":False,"training_eligible":False}
    baseline=records["baseline"]
    for name,row in records.items():
        if name!="baseline" and (row["primitive_fingerprint"]==baseline["primitive_fingerprint"] or
                row["model_input_sha256"]==baseline["model_input_sha256"] or row["embedding_change"]<1e-5):
            raise ValueError(f"Unobservable structural change {name}")
    save(out/"result.json",{"status":"passed","driver":ref(Path(__file__)),"source_menu":ref(menu_file),
        "checkpoint":ref(initial_file),"cases":records,"structural_controls":6,"rejected_semantic_mutations":4,
        "equivalent_structural_controls":2,"optimizer_updates":0,"new_performance_labels":0})
    print("six structural changes observed; four semantic mutations rejected; two equivalent implementations proved",flush=True)
