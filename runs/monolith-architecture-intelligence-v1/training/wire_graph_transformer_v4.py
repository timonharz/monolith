"""Initialize newly represented primitive types independently while retaining their pretrained semantic prior."""
import torch

from wire_graph_transformer_v3 import WireGraphTransformer,encode,fit_metadata
from wire_graph_transformer_v3 import transfer as previous_transfer


def transfer(frozen,metadata):
    model,receipt=previous_transfer(frozen,metadata)
    generator=torch.Generator(device="cpu").manual_seed(20261204)
    rows=[]
    with torch.no_grad():
        for label,index in metadata["node_kinds"].items():
            if label not in frozen["metadata"]["node_kinds"]:
                model.node_kind.weight[index].add_(.05*torch.randn(model.config.hidden,generator=generator))
                rows.append(label)
    receipt["new_primitive_initialization"]={"kind":"semantic prior plus independent normal residual","std":.05,
        "seed":20261204,"types":rows}
    return model,receipt
