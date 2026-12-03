"""Compare independent matched campaigns after auditing their hardware receipts."""
import argparse
from pathlib import Path
from audit_search import read, require
from inputs import checked, ref, save


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("first", "second", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    roots = [r.resolve() for r in (a.first, a.second)]
    jobs = [read(r / "result.json") for r in roots]
    for path in roots:
        audit = read(path / "independent-audit.json")
        require(audit["status"] == "passed" and audit["campaign"] == ref(path / "result.json"), "Missing independent audit")
    require(jobs[0]["summaries"] == jobs[1]["summaries"] and jobs[0]["evaluated_widths"].keys() == jobs[1]["evaluated_widths"].keys(),
            "Search outcomes disagree")
    for w in jobs[0]["evaluated_widths"]:
        left, right = [read(checked(job["evaluated_widths"][w])) for job in jobs]
        require((left["status"], left["metrics"], left["netlist"]["sha256"]) ==
                (right["status"], right["metrics"], right["netlist"]["sha256"]), "Hardware results disagree")
    save(a.out, {"status": "passed", "driver": ref(Path(__file__)), "campaigns": [ref(r / "result.json") for r in roots],
                 "audits": [ref(r / "independent-audit.json") for r in roots],
                 "matched_netlists_and_complete_measurements": len(jobs[0]["evaluated_widths"]),
                 "matched_charged_decisions": jobs[0]["charged_hardware_slots"]})
