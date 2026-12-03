"""Transfer feature normalization explicitly and initialize source-wire attention at an observable scale."""
import torch

from wire_graph_transformer_v2 import WireGraphTransformer,encode,fit_metadata
from wire_graph_transformer_v2 import transfer as previous_transfer


def transfer(frozen,metadata):
    model,receipt=previous_transfer(frozen,metadata)
    old=frozen["metadata"]["feature_normalizer"]
    new=metadata["feature_normalizer"]
    if metadata["features"]!=frozen["metadata"]["features"]:
        raise ValueError("Numeric feature semantics differ from the original encoder")
    weight=model.node_features[0].weight
    names=metadata["features"]
    source=frozen["model_state"]["node_features.0.weight"]
    with torch.no_grad():
        for i,_ in enumerate(names):
            ratio=new["std"][i]/old["std"][i]
            offset=(new["mean"][i]-old["mean"][i])/old["std"][i]
            weight[:,i]=source[:,i]*ratio
            weight[:,len(names)+i]=source[:,len(names)+i]+source[:,i]*offset
        model.wire_projection.weight.mul_(25)
    receipt["feature_normalization_transfer"]={
        "formula":"Wnew_value = Wold_value * std_new/std_old; Wnew_mask = Wold_mask + Wold_value * (mean_new-mean_old)/std_old",
        "features":names,"original":old,"current":new}
    receipt["wire_attention_initial_std"]=.5
    return model,receipt
