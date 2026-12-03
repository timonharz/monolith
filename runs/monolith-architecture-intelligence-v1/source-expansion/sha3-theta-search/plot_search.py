"""Plot measured hardware and matched-budget outcomes, with descriptive seed ranges."""
import argparse
import os
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR", "/tmp/monolith-source-aware-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from prepare_sources import read, ref, save


def main(study_path, out):
    data = read(study_path)
    if data["status"] != "passed":
        raise ValueError("Only the audited physical search can be plotted")
    out.mkdir(parents=True, exist_ok=False)
    methods = ["uniform", "evolutionary", "old_transformer", "source_transformer", "source_edit_conditioned", "gnn_and_counts", "operators", "logic_cost"]
    labels = ["Uniform", "Evolution", "Old TF", "Source TF", "Edit-aware TF", "GNN + counts", "Operators", "Logic cost"]
    best_neural = max(methods[2:6], key=lambda k: data["summaries"][k]["mean_hypervolume"])
    selected = data["summaries"][best_neural]["by_seed"]["11"]["proposals"]
    metrics = {int(k): v for k, v in data["metrics"].items() if v}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, (left, right) = plt.subplots(1, 2, figsize=(13.5, 5.2), layout="constrained")
    left.scatter([v["area"] for k, v in metrics.items() if k], [v["operating_period_ns"] for k, v in metrics.items() if k],
                 color="#b7bec7", s=34, label="All measured edits", zorder=2)
    left.scatter([metrics[k]["area"] for k in selected], [metrics[k]["operating_period_ns"] for k in selected],
                 facecolors="none", edgecolors="#2563a6", linewidths=1.6, s=90, label="Best neural arm's proposals", zorder=4)
    front = sorted(data["prospectively_observed_pareto"], key=lambda k: metrics[k]["area"])
    left.plot([metrics[k]["area"] for k in front], [metrics[k]["operating_period_ns"] for k in front],
              "o-", color="#b66a13", markersize=6, linewidth=1.3, label="Observed Pareto frontier", zorder=3)
    for k in front:
        left.annotate(str(k), (metrics[k]["area"], metrics[k]["operating_period_ns"]), xytext=(5, 7), textcoords="offset points", color="#814a0b")
    left.scatter([metrics[0]["area"]], [metrics[0]["operating_period_ns"]], marker="D", color="#172b42", s=50, label="Unedited parent", zorder=5)
    left.set(xlabel="Area (Nangate45 library units) — lower is better", ylabel="Qualified operating period (ns) — lower is better", title="Verified registered Keccak round")
    left.grid(alpha=.15)
    left.legend(fontsize=8, loc="upper left")
    values = [data["summaries"][k]["mean_hypervolume"] for k in methods]
    ranges = [data["summaries"][k]["hypervolume_range"] for k in methods]
    errors = [[v - a for v, (a, b) in zip(values, ranges)], [b - v for v, (a, b) in zip(values, ranges)]]
    right.bar(range(8), values, color=["#8d98a5"] * 2 + ["#3979b5"] * 4 + ["#b66a13"] * 2,
              yerr=errors, capsize=3, error_kw={"elinewidth": 1})
    right.axhline(.25, color="#172b42", linestyle="--", linewidth=1, label="Parent alone")
    right.set_xticks(range(8), labels, rotation=35, ha="right")
    right.set(ylabel="Parent-normalized area–period hypervolume ↑", title="Four raw proposals per method and trial", ylim=(0, max(values) * 1.2))
    right.grid(axis="y", alpha=.15)
    right.set_axisbelow(True)
    right.legend(fontsize=8)
    fig.suptitle("Source-aware Monolith: observed structure, measured hardware outcomes", fontsize=14)
    fig.supxlabel("Five seeded trials of one independent family. Error bars show minimum–maximum, not confidence intervals. Fixed latency and initiation interval: one cycle.", fontsize=9)
    for suffix in ("png", "svg"):
        fig.savefig(out / ("sha3-search." + suffix), dpi=180)
    plt.close(fig)
    save(out / "result.json", {"status": "generated", "driver": ref(Path(__file__)), "study": ref(study_path),
        "best_neural_arm_shown": best_neural, "selected_programs": selected,
        "outputs": [ref(out / ("sha3-search." + s)) for s in ("png", "svg")],
        "uncertainty": "Descriptive seed range on one family; repeated static orders are not independent models."})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    main(a.study.resolve(), a.out.resolve())
