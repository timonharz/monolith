"""Independently rebuild the strongest learned selection without changing search scores."""
import argparse
from pathlib import Path
from prepare_sources import read, checked, ref, save
from analyze_campaign import require
from measure_v4 import measure
from verify_outcome import verify_outcome


def main(out, study_path):
    study = read(study_path)
    require(study["status"] == "passed", "Search not complete")
    neural = ("old_transformer", "source_transformer", "source_edit_conditioned", "gnn_and_counts")
    arm = max(neural, key=lambda a: study["summaries"][a]["mean_hypervolume"])
    mask = study["summaries"][arm]["by_seed"]["11"]["best_adp_mask"]
    seal_path = checked(study["sealed_policies"])
    source = read(checked(read(seal_path)["source_menu"]))
    prior_ref = study["physical_receipts"][str(mask)]
    prior = read(checked(prior_ref))
    out.mkdir(parents=True, exist_ok=False)
    request = out / "request.json"
    save(request, {"mask": mask, "sealed_policies": ref(seal_path), "study": ref(study_path),
        "phase": "Post-search independent confirmation of best learned arm's selection; no proposal credit or model updates"})
    fresh = measure(mask, out / "physical", seal_path, request)
    verify_outcome(fresh, source, read(checked(prior["timing"]))["constraints"])
    identical = {"source": fresh["source"] == prior["source"], "metrics": fresh["metrics"] == prior["metrics"],
        "raw_netlist": fresh["raw_netlist"]["sha256"] == prior["raw_netlist"]["sha256"],
        "final_netlist": fresh["final_netlist"]["sha256"] == prior["final_netlist"]["sha256"]}
    require(all(identical.values()), "Independent learned-choice confirmation differs")
    save(out / "result.json", {"status": "passed", "driver": ref(Path(__file__)), "study": ref(study_path),
        "arm": arm, "mask": mask, "prior": prior_ref, "fresh": ref(out / "physical/result.json"),
        "identical": identical, "new_search_proposals": 0, "optimizer_updates": 0})
    print("Independently confirmed learned choice", arm, mask, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--study", type=Path, required=True)
    a = p.parse_args()
    main(a.out.resolve(), a.study.resolve())
