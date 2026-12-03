"""Plot the measured AES menu and the exact matched-budget comparison from immutable receipts."""
import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR","/tmp/monolith-aes-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from prepare_menu import checked, read, ref, save


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    data=read(a.study)
    a.out.mkdir(parents=True,exist_ok=False)
    fig,axes=plt.subplots(1,2,figsize=(11,4.4),layout="constrained")
    ax=axes[0]
    points={int(k):v["metrics"] for k,v in data["candidates"].items() if v["status"]=="qualified"}
    for k,m in points.items():
        ax.scatter(m["area"],m["operating_period_ns"],color="#19788b",s=36)
        ax.annotate(str(k),(m["area"],m["operating_period_ns"]),xytext=(4,4),textcoords="offset points",fontsize=8)
    base=data["incumbent_metrics"]
    ax.scatter(base["area"],base["operating_period_ns"],color="#29323d",marker="*",s=135,label="Original RTL")
    frontier=[points[k] for k in data["pareto_including_incumbent"]]
    frontier.sort(key=lambda m:m["area"])
    ax.plot([m["area"] for m in frontier],[m["operating_period_ns"] for m in frontier],color="#19788b",alpha=.4)
    ax.axhline(data["primary_period_ns"],color="#8c7c69",linestyle="--",linewidth=1,label="Clock target")
    ax.set(xlabel="Final mapped area, Nangate45 library units",ylabel="Qualified clock period, ns",title="All 15 verified edits")
    ax.legend(loc="lower left",frameon=False,fontsize=8)
    ax=axes[1]
    labels=["Uniform expectation","Evolution expectation","Algebra rule","Operator-count rule","GNN","Transformer","Typed imitation"]
    values=[data["exact"]["uniform"]["expected_best_area"],data["exact"]["evolutionary"]["expected_best_area"]]
    values += [data["summaries"][k]["mean_best_area"] for k in ("algebra","operators","gnn","transformer","imitation")]
    colors=["#9da6ac","#9da6ac","#b59d7b","#b59d7b","#19788b","#19788b","#19788b"]
    ax.scatter(values,range(len(labels)),c=colors,s=55)
    ax.set_yticks(range(len(labels)),labels)
    for i,val in enumerate(values):
        ax.text(val+.6,i,f"{val:,.3f}",va="center",fontsize=8)
    ax.axvline(base["area"],color="#29323d",linestyle="--",linewidth=1)
    ax.set(xlabel="Best area after four charged proposals",title="Common incumbent and 0.997 ns constraint",xlim=(4790,4865))
    ax.invert_yaxis()
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(a.out/"aes-search.png",dpi=180)
    fig.savefig(a.out/"aes-search.pdf")
    plt.close(fig)
    save(a.out/"result.json",{"status":"rendered","driver":ref(Path(__file__)),"study":ref(a.study),
         "artifacts":[ref(a.out/"aes-search.png"),ref(a.out/"aes-search.pdf")]})
