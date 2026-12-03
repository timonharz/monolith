"""Summarize every development arm, seed and provenance group without selection."""
import argparse
import math
import statistics
from pathlib import Path
from build_n4_verified_v18 import checked,read,ref,save
from run_source_aware_ranking_v2 import metrics


def mean_range(values):
    values=[v for v in values if v is not None]
    return {"mean":statistics.mean(values),"min":min(values),"max":max(values)} if values else None


def main(source,out):
    study=read(source);manifest=read(checked(study["manifest"]))
    out.mkdir(parents=True,exist_ok=False)
    comparisons={}
    for group,arms in study["results"].items():
        cases=[e for e in manifest["examples"] if e["component"]==group]
        comparisons[group]={arm:{key:mean_range([row["metrics"][key] for row in rs])
            for key in rs[0]["metrics"] if key!="calibration"} for arm,rs in arms.items()}
        for field in ["operators","logic_cost"]:
            predicts=[]
            for case in cases:
                a=study["heuristics"][case["candidate"]][field];b=study["heuristics"][case["parent"]][field]
                ratio=math.log(max(a,1)/max(b,1));predicts.append([ratio,ratio,.5])
            scores=metrics(cases,predicts)
            comparisons[group][field+"_heuristic"]={k:scores[k] for k in ["area_ranking_accuracy","period_ranking_accuracy","area_ranking_pairs","period_ranking_pairs"]}
    macro={}
    for arm in study["arms"]:
        macro[arm]={}
        for key in ["area_relative_absolute_error_mean","period_relative_absolute_error_mean","area_ranking_accuracy",
                    "period_ranking_accuracy","timing_brier","area_period_dominance_accuracy"]:
            values=[]
            for i,seed in enumerate(study["seeds"]):
                observations=[arms[arm][i]["metrics"][key] for arms in study["results"].values() if arms[arm][i]["metrics"][key] is not None]
                values.append(statistics.mean(observations))
            macro[arm][key]=mean_range(values)
    summary={"status":"complete_development_analysis","driver":ref(Path(__file__)),"study":ref(source),
        "by_component":comparisons,"equal_component_macro":macro,"seed_count":len(study["seeds"]),
        "independent_provenance_groups":len(study["results"]),"graphs":len(manifest["observations"]),"relative_outcomes":len(manifest["examples"]),
        "inference_only_frozen_encoders":True,"optimizer_updates_per_head":32,"matched_head_parameters":study["head_parameters"],
        "interpretation":"Source observability is repaired. AES development ranking improves, while prediction accuracy and transfer are mixed; no broad neural advantage is established.",
        "uncertainty":"Ranges span three initialization seeds; they are not confidence intervals over independent hardware families.",
        "remaining_success_requirement":"Frozen-policy physical search on the independent reserved family."}
    save(out/"result.json",summary)
    lines=["# Source-aware development comparison", "", "All numbers are means across seeds 11, 23 and 37. AES is development evidence. No encoder weights were optimized in this comparison.","",
           "| Component | Method | Area error | Period error | Area ranking | Period ranking | Timing Brier |", "|---|---|---:|---:|---:|---:|---:|"]
    for group,arms in comparisons.items():
        for arm in study["arms"]:
            m=arms[arm];values=[]
            for key in ["area_relative_absolute_error_mean","period_relative_absolute_error_mean","area_ranking_accuracy","period_ranking_accuracy"]:
                values.append("—" if m[key] is None else f"{100*m[key]['mean']:.2f}%")
            lines.append(f"| {group} | {arm} | "+" | ".join(values)+f" | {m['timing_brier']['mean']:.4f} |")
    lines += ["",summary["interpretation"],"",summary["uncertainty"],"",
        "Matrix has two relative examples from different reference parents; it has no within-parent ranking pairs. Full latency/throughput Pareto superiority is not inferred from area/period dominance.","",
        "The independent final-family hardware search remains to be measured. Historical AES search results are unchanged.",""]
    (out/"report.md").write_text("\n".join(lines))
    print(summary["interpretation"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--study",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();main(a.study.resolve(),a.out.resolve())
