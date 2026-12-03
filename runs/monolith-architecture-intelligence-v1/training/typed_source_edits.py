"""Bind every typed operation and its arguments to its actual affected source region."""
import copy
from circuit_semantics_v4 import EDIT_FEATURES,condition_edit,source_region


def bind_operations(view,raw,bindings,constraints=None):
    programs=[b["operation"] for b in bindings]+[{"op":"stop"}]
    selectors=[s for b in bindings for s in b["selectors"]]
    result=condition_edit(view,raw,programs,selectors,constraints=constraints)
    result["edit_condition"]["operation_bindings"]=[]
    for b in bindings:
        local=condition_edit(view,raw,[b["operation"]],b["selectors"],b.get("arguments"))
        e=local["edit_condition"]
        result["edit_condition"]["operation_bindings"].append({
            "operation":copy.deepcopy(b["operation"]),"selectors":copy.deepcopy(b["selectors"]),
            "affected_nodes":e["affected_nodes"],"feature_names":list(EDIT_FEATURES),"values":e["values"]})
    return result


def development_bindings(view,raw,program):
    """Resolve existing real edit grammars. No candidate ID or outcome is an input."""
    root="source/"+view["source_reference"]["top"]
    scope=root+"/instance/impl"
    module=next(n["source_reference"]["module"] for n in view["nodes"] if n["parent"]==scope)
    result=[]
    for op in program:
        if op["op"].lower()=="stop":
            continue
        if op["op"]=="share_column_parity":
            column=op["column"]
            sel={"kind":"signal_cone","scope":scope,"module":module,
                 "signal":"round_logic.mixcolumns_block","slice":[32*(3-column),32*(4-column)]}
            args={"location_center":(column+.5)/4,"location_span":.25}
        elif op["op"]=="set_parameter" and op["parameter"]=="TIMING_BITS":
            sel={"kind":"signal_cone","scope":scope,"module":module,"signal":"baud_counter"}
            args={"relative_width":op["unsigned_value"]/24}
        elif op["op"]=="split_byte_update":
            sel={"kind":"module","scope":scope}
            args={"split_fraction":op["after_lsb_bits"]/8}
        elif op["op"]=="set_xor_style":
            sel={"kind":"module","scope":scope+"/instance/update_"+str(op["stage"])}
            args={"style_loop":float(op["style"]=="LOOP"),"style_reduction":float(op["style"]=="REDUCTION"),
                  "location_center":(op["stage"]+.5)/2,"location_span":.5}
        else:
            raise ValueError("An edit has no audited source-region resolver")
        result.append({"operation":op,"selectors":[sel],"arguments":args})
    return result
