"""Fresh physical evaluation of the parent and every reported prospective Pareto point."""
import argparse
from pathlib import Path
from prepare_sources import checked, read, ref, save
from measure_v4 import measure
from analyze_campaign import require
from verify_outcome import verify_outcome


def main(out, study_path):
    study = read(study_path)
    require(study["status"] == "passed", "Search ledger not audited")
    seal_path = checked(study["sealed_policies"])
    seal = read(seal_path)
    source = read(checked(seal["source_menu"]))
    parent = read(checked(study["parent"]))
    constraints = read(checked(parent["timing"]))["constraints"]
    masks = sorted({0, *study["prospectively_observed_pareto"]})
    out.mkdir(parents=True, exist_ok=False)
    (out / "requests").mkdir()
    result = {"status": "running", "driver": ref(Path(__file__)), "study": ref(study_path),
              "phase": "independent confirmation after completed matched search; no policy updates or proposal credit",
              "masks": masks, "comparisons": {}, "new_search_proposals": 0}
    for mask in masks:
        request = out / "requests" / f"mask-{mask:02d}.json"
        save(request, {"mask": mask, "sealed_policies": ref(seal_path), "phase": result["phase"], "study": ref(study_path)})
        fresh = measure(mask, out / f"mask-{mask:02d}", seal_path, request)
        verify_outcome(fresh, source, constraints)
        prior_ref = study["physical_receipts"][str(mask)]
        prior = read(checked(prior_ref))
        compare = {"prior": prior_ref, "fresh": ref(out / f"mask-{mask:02d}" / "result.json"),
                   "metrics_identical": fresh["metrics"] == prior["metrics"],
                   "raw_netlist_identical": fresh["raw_netlist"]["sha256"] == prior["raw_netlist"]["sha256"],
                   "final_netlist_identical": fresh["final_netlist"]["sha256"] == prior["final_netlist"]["sha256"],
                   "source_identical": fresh["source"] == prior["source"]}
        require(all(compare[k] for k in ("metrics_identical", "raw_netlist_identical", "final_netlist_identical", "source_identical")), "Physical replay differs; inspect before claiming reproduction")
        result["comparisons"][str(mask)] = compare
        save(out / "progress.json", result)
        print("Independently confirmed", mask, flush=True)
    result["status"] = "passed"
    save(out / "result.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--study", type=Path, required=True)
    a = p.parse_args()
    main(a.out.resolve(), a.study.resolve())
