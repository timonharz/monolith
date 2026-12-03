"""Discarded, identical full-encoder training steps on CPU and native MPS."""
import argparse
import os
import platform
import statistics
import time
from pathlib import Path
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"]="0"
import torch
from build_n4_verified_v18 import checked,read,ref,save
from runtime_device import resolve_training_device
from wire_graph_transformer_v8 import encode,load_checkpoint


def main(checkpoint_path,out):
    resolve_training_device("mps")
    ck=torch.load(checkpoint_path,map_location="cpu",weights_only=False)
    index=read(checked(ck["index"]))
    row=index["graphs"]["secworks_aes__aes128_encipher_rom"]
    view=read(checked(row["graph"]));batch=encode([view],ck["metadata"])
    out.mkdir(parents=True,exist_ok=False)
    result={"status":"running","driver":ref(Path(__file__)),"checkpoint":ref(checkpoint_path),"graph":row["graph"],
            "devices":{},"training_updates_used_by_policy":0,"benchmark_only":True,"warmup_steps":1,"measured_steps":3,
            "torch_version":torch.__version__,"machine":platform.machine(),"cpu_threads":torch.get_num_threads(),
            "fallback":os.environ["PYTORCH_ENABLE_MPS_FALLBACK"]}
    for name in ["cpu","mps"]:
        dev=torch.device(name);times=[];losses=[]
        for repeat in range(2):
            model=load_checkpoint(ck).eval().to(dev)
            data={k:v.to(dev) for k,v in batch.items()}
            opt=torch.optim.AdamW(model.parameters(),lr=1e-5,weight_decay=.01)
            for step in range(4):
                if name=="mps":torch.mps.synchronize()
                start=time.perf_counter();opt.zero_grad(set_to_none=True)
                y=model(data)
                # Authentic observed node types supply the structural target.
                loss=torch.nn.functional.cross_entropy(y["node_kind_logits"][0],data["node_kind"][0])
                loss.backward()
                if not any(p.grad is not None for p in model.parameters()) or any(p.grad is not None and p.grad.device.type!=name for p in model.parameters()):
                    raise ValueError("Training benchmark used the wrong device")
                opt.step()
                if name=="mps":torch.mps.synchronize()
                elapsed=time.perf_counter()-start
                if step:
                    times.append(elapsed);losses.append(loss.detach().cpu().item())
            del data,opt,model,y,loss
            if name=="mps":torch.mps.empty_cache()
        result["devices"][name]={"optimizer_updates":8,"timed_updates":6,"step_seconds":times,
            "median_step_seconds":statistics.median(times),"finite_loss":all(__import__("math").isfinite(x) for x in losses),"losses":losses}
        print(name,"median full encoder training step",statistics.median(times),flush=True)
    result["status"]="passed" if all(d["finite_loss"] for d in result["devices"].values()) else "nonfinite"
    result["mps_speedup"]=result["devices"]["cpu"]["median_step_seconds"]/result["devices"]["mps"]["median_step_seconds"]
    save(out/"result.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();main(a.checkpoint.resolve(),a.out.resolve())
